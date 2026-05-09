# Typhoon ASR — Telesales Coach

Real-time Thai speech recognition + live coaching for telesales calls.
Built with [SCB10X Typhoon ASR](https://huggingface.co/scb10x/typhoon-asr-realtime) and Qwen LLM.

## What it does

- Transcribes Thai speech from your microphone in real-time (~1s latency)
- Follows a structured sales script (material sales + delivery upsell)
- Automatically advances script stages when the rep covers each topic
- Shows the next suggested line to say
- Manual skip button to advance stages instantly
- **End Call** generates a call summary and coaching tips via LLM
- Logs total LLM token usage per call to the terminal

## Requirements

- Python 3.13+
- [uv](https://docs.astral.sh/uv/)
- WSL2 with WSLg (Windows 11) — for microphone access via PulseAudio
- DashScope API key (Qwen models)

### System dependencies

```bash
sudo apt install build-essential portaudio19-dev libasound2-plugins
```

## Setup

```bash
# Clone and enter the repo
cd typh-asr

# Copy and fill in environment variables
cp .env.example .env
# Edit .env with your DASHSCOPE_API_KEY

# Install Python dependencies
uv sync
```

## Running

```bash
export $(cat .env | xargs) && uv run python coach.py
```

Then open **http://localhost:8000** in your browser.

## Environment variables

| Variable | Description | Default |
|---|---|---|
| `DASHSCOPE_API_KEY` | DashScope API key (required) | — |
| `PULSE_SERVER` | PulseAudio socket for WSL2 mic | `unix:/mnt/wslg/PulseServer` |
| `ASR_MODEL` | HuggingFace model ID for ASR | `scb10x/typhoon-asr-realtime` |
| `LLM_MODEL` | Qwen model for stage matching & summary | `qwen3.6-flash` |

## Files

| File | Description |
|---|---|
| `coach.py` | Main app — ASR + coaching server (FastAPI + WebSocket) |
| `main.py` | Minimal CLI transcription (no coaching) |
| `app.py` | Simple live transcription web UI (no coaching) |
| `.env.example` | Environment variable template |

## How it works

```
Microphone (1s chunks)
  → Typhoon ASR (~0.3s, CPU)
  → Transcript broadcast via WebSocket
  → Qwen stage-check (~0.3s, async)
  → If stage complete → advance + new suggestion
```

**Latency budget:** ~1.3s for transcript display, ~1.6s for coaching updates.

The LLM stage-check runs asynchronously so it never blocks the transcript display.
On **End Call**, Qwen generates a Thai-language call summary and 3–5 coaching tips from the full transcript.

## WSL2 audio setup

WSLg forwards your Windows microphone via PulseAudio. First-time setup:

```bash
sudo apt install libasound2-plugins

cat > ~/.asoundrc << 'EOF'
pcm.default pulse
ctl.default pulse
EOF

echo 'export PULSE_SERVER=unix:/mnt/wslg/PulseServer' >> ~/.bashrc
```

Verify with:
```bash
pactl list sources short   # should show RDPSource
```
