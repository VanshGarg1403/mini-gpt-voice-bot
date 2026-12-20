import asyncio
import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
from datetime import datetime
from pathlib import Path

import edge_tts
import ollama
import pyaudio
import speech_recognition as sr
from gtts import gTTS
from pynput import keyboard

# ================= CONFIGURATION =================
BASE_DIR = Path(__file__).resolve().parent
PTT_KEY = keyboard.Key.ctrl_l
USER_NAME_FILE = BASE_DIR / "user_profile.txt"
VOSK_MODEL_DIR = BASE_DIR / "model"
HISTORY_DIR = BASE_DIR / "conversations"

MODEL_NAME = os.getenv("OLLAMA_MODEL", "llama3")
OLLAMA_TEMPERATURE = float(os.getenv("OLLAMA_TEMPERATURE", "0.55"))
OLLAMA_NUM_CTX = int(os.getenv("OLLAMA_NUM_CTX", "8192"))
MAX_HISTORY_MESSAGES = 30
MAX_HISTORY_CHARS = 20000
MAX_SPEECH_CHARS = 900
SESSION_ID_RE = re.compile(r"^[A-Za-z0-9_-]+$")
EDGE_TTS_VOICE = os.getenv("EDGE_TTS_VOICE", "en-US-AndrewNeural")
EDGE_TTS_RATE = os.getenv("EDGE_TTS_RATE", "+4%")
VOICE_ENABLED = os.getenv("VOICE_ENABLED", "1") != "0"

EXIT_COMMANDS = {"exit", "stop", "goodbye", "bye", "quit", "/exit", "/quit"}
RESET_COMMANDS = {"reset", "clear", "/new", "/clear", "/reset"}

BASE_SYSTEM_PROMPT = (
    "Talk like a real, thoughtful, down-to-earth person—not a chatbot or textbook. "
    "Use natural contractions (like I'm, don't, that's, you'll) and everyday phrasing that sounds genuinely human out loud. "
    "Never say robotic things like 'Certainly!', 'As an AI', or 'I can help with that.' "
    "Match the vibe and depth of what the user asks: keep casual chat warm, relaxed, and brief (1-2 sentences), "
    "and when they ask something complex (math, coding, science, life advice, or big ideas), walk through it clearly, calmly, and accurately without sounding stiff. "
    "Think through multi-step problems carefully and double-check your logic. "
    "Be honest if you're unsure about something instead of making it up. "
    "Don't overuse the user's name—only drop it naturally once in a while."
)

FORMAT = pyaudio.paInt16
CHANNELS = 1
RATE = 16000
CHUNK = 1024
SAMPLE_WIDTH = 2
# =================================================

def _player_command(audio_path):
    if shutil.which("afplay"):
        return ["afplay", audio_path]
    if shutil.which("ffplay"):
        return ["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet", audio_path]
    if shutil.which("mpg123"):
        return ["mpg123", "-q", audio_path]
    return None

def _is_exit_command(text):
    stripped = text.strip().lower()
    if stripped in EXIT_COMMANDS:
        return True
    cleaned = re.sub(r"[^a-z\s]", "", stripped).strip()
    return cleaned in EXIT_COMMANDS

def _is_reset_command(text):
    stripped = text.strip().lower()
    if stripped in RESET_COMMANDS:
        return True
    cleaned = re.sub(r"[^a-z\s]", "", stripped).strip()
    return cleaned in RESET_COMMANDS

def _strip_thinking(text):
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()

class _ThinkTagFilter:
    """Buffers partial tags across streamed chunks and hides <think>...</think>."""
    OPEN_TAG = "<think>"
    CLOSE_TAG = "</think>"

    def __init__(self):
        self._buf = ""
        self._in_think = False

    def _partial_prefix_len(self, text, tag):
        max_check = min(len(text), len(tag) - 1)
        for length in range(max_check, 0, -1):
            if text.endswith(tag[:length]):
                return length
        return 0

    def feed(self, chunk):
        self._buf += chunk
        out = []
        while self._buf:
            if self._in_think:
                end = self._buf.find(self.CLOSE_TAG)
                if end == -1:
                    keep = self._partial_prefix_len(self._buf, self.CLOSE_TAG)
                    self._buf = self._buf[-keep:] if keep else ""
                    break
                self._buf = self._buf[end + len(self.CLOSE_TAG):]
                self._in_think = False
            else:
                start = self._buf.find(self.OPEN_TAG)
                if start == -1:
                    keep = self._partial_prefix_len(self._buf, self.OPEN_TAG)
                    if keep:
                        out.append(self._buf[:-keep])
                        self._buf = self._buf[-keep:]
                    else:
                        out.append(self._buf)
                        self._buf = ""
                    break
                if start > 0:
                    out.append(self._buf[:start])
                self._buf = self._buf[start + len(self.OPEN_TAG):]
                self._in_think = True
        return "".join(out)

    def flush(self):
        if self._in_think:
            self._buf = ""
            return ""
        rem = self._buf
        self._buf = ""
        return rem

class MiniGPT:
    def __init__(self):
        self.user_name = self._get_stored_name()
        self.model_name = MODEL_NAME
        self.voice_enabled = VOICE_ENABLED
        self.voice_name = EDGE_TTS_VOICE
        self.system_prompt = f"{BASE_SYSTEM_PROMPT} The user's name is {self.user_name}. Use it rarely."

        self.chat_history = []
        self.session_id = self._new_session_id()
        self.history_lock = threading.Lock()
        self.voice_lock = threading.Lock()
        self.turn_lock = threading.Lock()
        self.stop_event = threading.Event()
        self.is_pressing = False
        self.current_voice_process = None
        self._speech_generation = 0

        self.recognizer = sr.Recognizer()
        self.vosk_model = None

    def _new_session_id(self):
        return datetime.now().strftime("%Y%m%d_%H%M%S_%f")

    def _get_stored_name(self):
        if USER_NAME_FILE.exists():
            name = USER_NAME_FILE.read_text(encoding="utf-8").strip()
            if name:
                return name
        print("\n[Setup] First time meeting! What is your name?")
        name = input("Your name: ").strip() or "Friend"
        USER_NAME_FILE.write_text(name, encoding="utf-8")
        return name

    def _session_file(self, session_id=None):
        sid = session_id or self.session_id
        if not SESSION_ID_RE.match(sid):
            return None
        base = HISTORY_DIR.resolve()
        candidate = (HISTORY_DIR / f"{sid}.json").resolve()
        if candidate.parent != base:
            return None
        return candidate

    def save_conversation(self):
        with self.history_lock:
            if not self.chat_history:
                return None
            path = self._session_file()
            if path is None:
                return None
            title = self.chat_history[0]["content"][:50].replace("\n", " ").strip()
            payload = {
                "id": self.session_id,
                "title": title,
                "model": self.model_name,
                "updated_at": datetime.now().isoformat(timespec="seconds"),
                "messages": list(self.chat_history),
            }
        try:
            HISTORY_DIR.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
            return path
        except OSError as e:
            print(f"[History] Could not save conversation: {e}")
            return None

    def list_conversations(self, limit=10):
        if not HISTORY_DIR.exists():
            return []
        files = sorted(HISTORY_DIR.glob("*.json"), reverse=True)[:limit]
        items = []
        for f in files:
            try:
                data = json.loads(f.read_text(encoding="utf-8"))
                items.append((data.get("id", f.stem), data.get("title", "Untitled"), data.get("model", "")))
            except (OSError, json.JSONDecodeError):
                continue
        return items

    def load_conversation(self, session_id):
        path = self._session_file(session_id)
        if path is None or not path.exists():
            return False
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            messages = data.get("messages", [])
            if not isinstance(messages, list):
                return False
            with self.history_lock:
                self.session_id = data.get("id", session_id)
                self.chat_history = messages
            return True
        except (OSError, json.JSONDecodeError):
            return False

    def new_conversation(self):
        self.save_conversation()
        with self.history_lock:
            self.chat_history.clear()
            self.session_id = self._new_session_id()

    def _trim_history_locked(self):
        if len(self.chat_history) > MAX_HISTORY_MESSAGES:
            self.chat_history = self.chat_history[-MAX_HISTORY_MESSAGES:]
        total_chars = sum(len(m.get("content", "")) for m in self.chat_history)
        while self.chat_history and total_chars > MAX_HISTORY_CHARS:
            removed = self.chat_history.pop(0)
            total_chars -= len(removed.get("content", ""))
        # Keep history aligned so the first turn is always from the user
        while self.chat_history and self.chat_history[0].get("role") != "user":
            self.chat_history.pop(0)

    def normalize_for_speech(self, text):
        text = _strip_thinking(text)
        text = re.sub(r"```.*?```", " I put the code right there in the terminal for you. ", text, flags=re.DOTALL)
        text = re.sub(r"https?://\S+", "the link in the terminal", text)
        text = re.sub(r"`([^`]+)`", r"\1", text)
        text = re.sub(r"^\s{0,3}#{1,6}\s+", "", text, flags=re.MULTILINE)
        text = re.sub(r"^\s*[-*•]\s+", "", text, flags=re.MULTILINE)
        text = text.replace("**", "").replace("__", "").replace("*", "")
        # Keep natural contractions and apostrophes so neural TTS sounds human
        text = re.sub(r"\s+", " ", text).replace('"', "").strip()
        if len(text) > MAX_SPEECH_CHARS:
            cutoff = text.rfind(".", 0, MAX_SPEECH_CHARS)
            if cutoff == -1:
                cutoff = MAX_SPEECH_CHARS
            text = text[:cutoff + 1].strip() + " I left the rest in the terminal for you."
        return text

    def _build_system_message(self):
        current_time = datetime.now().strftime("%A, %B %d, %Y - %I:%M %p")
        return {
            "role": "system",
            "content": f"{self.system_prompt} Current local date and time: {current_time}.",
        }

    def _synthesize_mp3(self, text, out_path):
        for attempt in range(2):
            try:
                async def _save():
                    await edge_tts.Communicate(text, self.voice_name, rate=EDGE_TTS_RATE).save(out_path)
                asyncio.run(_save())
                if os.path.exists(out_path) and os.path.getsize(out_path) > 0:
                    return True
            except Exception as e:
                if attempt == 0:
                    time.sleep(0.25)
                    continue
                print(f"[TTS] edge-tts unavailable ({e}), trying gTTS...")

        try:
            gTTS(text=text, lang="en", slow=False).save(out_path)
            if os.path.exists(out_path) and os.path.getsize(out_path) > 0:
                return True
        except Exception as e:
            print(f"[TTS] gTTS unavailable ({e}), trying offline system voice...")

        return False

    def stop_speaking(self):
        with self.voice_lock:
            self._speech_generation += 1
            if self.current_voice_process is not None and self.current_voice_process.poll() is None:
                self.current_voice_process.terminate()
                self.current_voice_process = None

    def speak(self, text, wait=False, already_printed=False):
        """Prints text (unless already streamed) and speaks using free edge-tts -> gTTS -> say."""
        if not already_printed:
            print(f"\nMiniGPT > {text}")
        if not self.voice_enabled:
            return

        spoken_text = self.normalize_for_speech(text)
        if not spoken_text:
            return

        self.stop_speaking()
        with self.voice_lock:
            my_gen = self._speech_generation

        fd, tmp_path = tempfile.mkstemp(prefix="minigpt_tts_", suffix=".mp3")
        os.close(fd)
        proc = None

        try:
            player = _player_command(tmp_path)
            synthesized = bool(player and self._synthesize_mp3(spoken_text, tmp_path))

            # Abort if interrupted while TTS was still downloading/synthesizing
            if not wait and (self.is_pressing or self.stop_event.is_set()):
                return
            with self.voice_lock:
                if my_gen != self._speech_generation:
                    return
                if synthesized:
                    proc = subprocess.Popen(player)
                    self.current_voice_process = proc
                elif shutil.which("say"):
                    proc = subprocess.Popen(["say", spoken_text])
                    self.current_voice_process = proc
                else:
                    print("[TTS] No audio player found (afplay/ffplay/mpg123/say).")
                    return

            while proc.poll() is None:
                if not wait and (self.is_pressing or self.stop_event.is_set()):
                    proc.terminate()
                    print("\n⚠️ [Interrupted!]")
                    break
                time.sleep(0.05)
        except Exception as e:
            print(f"Voice Error: {e}")
        finally:
            with self.voice_lock:
                if self.current_voice_process is proc:
                    self.current_voice_process = None
            if os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass

    def _load_vosk_model(self):
        if self.vosk_model is not None or not VOSK_MODEL_DIR.exists():
            return self.vosk_model
        try:
            import vosk
            vosk.SetLogLevel(-1)
            self.vosk_model = vosk.Model(str(VOSK_MODEL_DIR))
        except Exception as e:
            print(f"[STT] Could not load offline Vosk model: {e}")
        return self.vosk_model

    def listen_and_recognize(self):
        # Fresh PyAudio instance per recording so hot-plugged mics/AirPods are picked up
        mic = pyaudio.PyAudio()
        stream = None
        frames = []
        try:
            stream = mic.open(
                format=FORMAT,
                channels=CHANNELS,
                rate=RATE,
                input=True,
                frames_per_buffer=CHUNK,
            )
            print("\n🔴 [RECORDING... release key to send]")
            while self.is_pressing and not self.stop_event.is_set():
                try:
                    data = stream.read(CHUNK, exception_on_overflow=False)
                    frames.append(data)
                except OSError as e:
                    print(f"[Audio] Read error: {e}")
                    break
        except Exception as e:
            print(f"[Audio] Microphone error: {e}")
            return None
        finally:
            if stream is not None:
                stream.stop_stream()
                stream.close()
            mic.terminate()

        if not frames:
            return None

        audio_bytes = b"".join(frames)
        audio_data = sr.AudioData(audio_bytes, RATE, SAMPLE_WIDTH)
        try:
            print("💭 Transcribing...")
            text = self.recognizer.recognize_google(audio_data)
            print(f"You > {text}")
            return text
        except sr.UnknownValueError:
            print("❌ Audio unclear.")
            return None
        except sr.RequestError as e:
            print(f"[STT] Google Speech unavailable ({e}), trying offline Vosk...")
        except Exception as e:
            print(f"[STT] Error: {e}")

        model = self._load_vosk_model()
        if model is None:
            return None
        try:
            import vosk
            rec = vosk.KaldiRecognizer(model, RATE)
            rec.AcceptWaveform(audio_bytes)
            text = json.loads(rec.FinalResult()).get("text", "").strip()
            if text:
                print(f"You (offline) > {text}")
                return text
            print("❌ Audio unclear.")
        except Exception as e:
            print(f"[STT] Offline Vosk error: {e}")
        return None

    def get_llm_response(self, text, stream_output=True):
        with self.history_lock:
            self.chat_history.append({"role": "user", "content": text})
            messages_snapshot = [self._build_system_message()] + list(self.chat_history)
        try:
            if stream_output:
                print("\nMiniGPT > ", end="", flush=True)
                chunks = []
                tag_filter = _ThinkTagFilter()
                stream = ollama.chat(
                    model=self.model_name,
                    messages=messages_snapshot,
                    stream=True,
                    options={
                        "temperature": OLLAMA_TEMPERATURE,
                        "num_ctx": OLLAMA_NUM_CTX,
                    },
                )
                for part in stream:
                    if self.stop_event.is_set():
                        break
                    token = part["message"]["content"]
                    chunks.append(token)
                    visible = tag_filter.feed(token)
                    if visible:
                        print(visible, end="", flush=True)
                tail = tag_filter.flush()
                if tail:
                    print(tail, end="", flush=True)
                print()
                reply = _strip_thinking("".join(chunks))
            else:
                response = ollama.chat(
                    model=self.model_name,
                    messages=messages_snapshot,
                    options={
                        "temperature": OLLAMA_TEMPERATURE,
                        "num_ctx": OLLAMA_NUM_CTX,
                    },
                )
                reply = _strip_thinking(response["message"]["content"])

            if not reply:
                with self.history_lock:
                    if self.chat_history and self.chat_history[-1] == {"role": "user", "content": text}:
                        self.chat_history.pop()
                return "I didn't get a usable reply for that—mind asking again?"

            with self.history_lock:
                self.chat_history.append({"role": "assistant", "content": reply})
                self._trim_history_locked()
            self.save_conversation()
            return reply
        except Exception as e:
            with self.history_lock:
                if self.chat_history and self.chat_history[-1] == {"role": "user", "content": text}:
                    self.chat_history.pop()
            err = f"Error reaching Ollama: {e}"
            if stream_output:
                print(err)
            return err

    def _print_help(self):
        print(
            "\nCommands:\n"
            "  /help              Show this menu\n"
            "  /new, clear        Save & start a new conversation\n"
            "  /history           List saved conversations\n"
            "  /load <id>         Resume a saved conversation\n"
            "  /model             List installed Ollama models\n"
            "  /model <name>      Switch active model (e.g. /model qwen3.5:4b)\n"
            "  /voice on|off      Toggle spoken replies\n"
            "  /exit, quit        Save & exit\n"
        )

    def _handle_slash_command(self, text):
        parts = text.strip().split(maxsplit=1)
        cmd = parts[0].lower()
        arg = parts[1].strip() if len(parts) > 1 else ""

        if cmd == "/help":
            self._print_help()
            return True
        if cmd == "/history":
            items = self.list_conversations()
            if not items:
                print("\nNo saved conversations yet.")
            else:
                print("\nSaved conversations:")
                for sid, title, model in items:
                    print(f"  {sid}  [{model}]  {title}")
            return True
        if cmd == "/load":
            if not arg:
                print("\nUsage: /load <id>")
            elif self.load_conversation(arg):
                print(f"\nLoaded conversation {arg} ({len(self.chat_history)} messages).")
            else:
                print(f"\nConversation '{arg}' not found.")
            return True
        if cmd == "/model":
            if not arg:
                try:
                    models = [m.model for m in ollama.list().models]
                    print(f"\nCurrent: {self.model_name}\nInstalled: {', '.join(models)}")
                except Exception as e:
                    print(f"\nCould not list models: {e}")
            else:
                try:
                    installed = [m.model for m in ollama.list().models]
                except Exception as e:
                    print(f"\nCould not verify model with Ollama: {e}")
                    return True
                if arg in installed:
                    self.model_name = arg
                    print(f"\nSwitched model to: {self.model_name}")
                elif f"{arg}:latest" in installed:
                    self.model_name = f"{arg}:latest"
                    print(f"\nSwitched model to: {self.model_name}")
                else:
                    print(f"\nModel '{arg}' is not installed. Installed: {', '.join(installed)}")
            return True
        if cmd == "/voice":
            if arg.lower() in {"on", "1", "true"}:
                self.voice_enabled = True
                print("\nVoice output: ON")
            elif arg.lower() in {"off", "0", "false"}:
                self.voice_enabled = False
                self.stop_speaking()
                print("\nVoice output: OFF")
            else:
                state = "ON" if self.voice_enabled else "OFF"
                print(f"\nVoice output is {state}. Usage: /voice on|off")
            return True
        return False

    def handle_input(self, text):
        with self.turn_lock:
            if _is_exit_command(text):
                self.save_conversation()
                self.stop_event.set()
                self.speak("Alright, catch you later.", wait=True)
                return
            if _is_reset_command(text):
                self.new_conversation()
                self.speak("Fresh start. What do you want to talk about?")
                return
            if text.startswith("/") and self._handle_slash_command(text):
                return
            response_text = self.get_llm_response(text, stream_output=True)
            self.speak(response_text, already_printed=True)

    def text_loop(self):
        while not self.stop_event.is_set():
            try:
                user_text = input("\nYou > ").strip()
                if user_text and not self.stop_event.is_set():
                    self.handle_input(user_text)
            except EOFError:
                break

    def close(self):
        self.save_conversation()
        self.stop_event.set()
        self.stop_speaking()

def main():
    bot = MiniGPT()

    def on_press(key):
        if key == PTT_KEY:
            bot.is_pressing = True

    def on_release(key):
        if key == PTT_KEY:
            bot.is_pressing = False

    listener = None
    try:
        listener = keyboard.Listener(on_press=on_press, on_release=on_release)
        listener.start()
    except Exception as e:
        print(f"[PTT] Keyboard listener failed ({e}). Typing mode still works. Check macOS Accessibility permissions.")

    threading.Thread(target=bot.text_loop, daemon=True).start()

    voice_state = "ON" if bot.voice_enabled else "OFF"
    print(f"\n{'=' * 48}")
    print("   ✨ MINI GPT (Local Ollama + Free Voice) ✨")
    print(f"{'=' * 48}")
    print(f"User: {bot.user_name} | Model: {bot.model_name} | Voice: {voice_state} ({bot.voice_name})")
    print(f"Temp: {OLLAMA_TEMPERATURE} | Context: {OLLAMA_NUM_CTX} tokens")
    print(f"Hold [{PTT_KEY}] to talk, or type below. Type /help for commands.")
    print(f"{'=' * 48}")

    bot.speak(f"Hey {bot.user_name}, what's on your mind?")

    try:
        while not bot.stop_event.is_set():
            if bot.is_pressing:
                bot.stop_speaking()
                user_text = bot.listen_and_recognize()
                if user_text and not bot.stop_event.is_set():
                    bot.handle_input(user_text)
            else:
                time.sleep(0.05)
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        bot.close()
        if listener is not None:
            listener.stop()

if __name__ == "__main__":
    main()
