# Mini GPT Voice Bot

A local, **100% free** voice + text AI assistant powered by [Ollama](https://ollama.com/), neural `edge-tts`, and push-to-talk speech recognition with offline Vosk fallback. No API keys required.

## Features

- **Local LLM with live streaming:** Token-by-token terminal output via Ollama (`llama3` by default, switchable on the fly).
- **Natural, free voice output:** `edge-tts` (`en-US-AndrewNeural`) → `gTTS` → macOS `say` fallback, with interruptible synthesis and playback.
- **Hybrid voice & text input:** Hold **Left Control (`ctrl_l`)** to talk, or type in the terminal. Uses free Google Speech Recognition with automatic offline Vosk fallback if a local `model/` folder is present.
- **Saved conversations:** Auto-saves chats as JSON under `conversations/` with path-traversal protection and collision-free session IDs.
- **Reasoning-model friendly:** Buffered `<think>...</think>` streaming filter and markdown/code cleanup for natural spoken replies.
- **Thread-safe:** Turn locking, generation-based TTS interruption, aligned token-budgeted history trimming, and graceful shutdown.

## Requirements

- Python 3.10+
- [Ollama](https://ollama.com/) with at least one model pulled (e.g. `ollama pull llama3`)
- Optional for offline speech-to-text: download a Vosk English model (such as `vosk-model-small-en-us-0.15`) and extract it to `./model`

## Setup

```bash
pip install -r requirements.txt
ollama serve
```

In a second terminal:

```bash
python3 free_voice_bot.py
```

### macOS Permissions

If push-to-talk or microphone recording does not respond, grant your terminal app permissions under:
- **System Settings → Privacy & Security → Microphone**
- **System Settings → Privacy & Security → Accessibility**

## Commands

| Command | Action |
| --- | --- |
| `/help` | Show available commands |
| `/new`, `clear`, `reset` | Save current chat and start a new one |
| `/history` | List saved conversations |
| `/load <id>` | Resume a saved conversation |
| `/model` | List installed Ollama models |
| `/model <name>` | Switch active model (validated against installed models) |
| `/voice on\|off` | Toggle spoken replies |
| `/exit`, `quit`, `stop`, `bye` | Save and exit |

## Environment Variables

| Variable | Default | Description |
| --- | --- | --- |
| `OLLAMA_MODEL` | `llama3` | Default Ollama model |
| `OLLAMA_TEMPERATURE` | `0.55` | Sampling temperature |
| `OLLAMA_NUM_CTX` | `8192` | Context window size |
| `EDGE_TTS_VOICE` | `en-US-AndrewNeural` | `edge-tts` voice (e.g. `en-US-AvaNeural`) |
| `EDGE_TTS_RATE` | `+4%` | Speech rate |
| `VOICE_ENABLED` | `1` | Set `0` to start muted |
