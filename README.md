# Whisper STT

OpenAI-compatible Speech-to-Text API server using [faster-whisper](https://github.com/SYSTRAN/faster-whisper). Single-file, local inference -- no external API calls.

## Quick Start

```bash
# Create venv and install
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Run (defaults: base model, port 8881, CPU, int8)
python whisper_server.py
```

## API

### POST /v1/audio/transcriptions

OpenAI-compatible transcription endpoint.

```bash
curl http://localhost:8881/v1/audio/transcriptions \
  -F "file=@audio.wav" \
  -F "model=base" \
  -F "response_format=json"
```

**Parameters:**

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `file` | file | required | Audio file (wav, mp3, flac, ogg, etc.) |
| `model` | string | from env | Must match loaded model |
| `language` | string | auto-detect | ISO 639-1 code (e.g. "en", "ja") |
| `prompt` | string | — | Context text to guide transcription |
| `response_format` | string | `json` | `json`, `text`, `srt`, `verbose_json`, `vtt` |
| `temperature` | float | `0.0` | Sampling temperature |

### GET /v1/models

Returns the currently loaded model.

### GET /health

Health check with uptime, memory usage, and server config.

## Configuration

All via environment variables:

| Variable | Default | Description |
|----------|---------|-------------|
| `WHISPER_HOST` | `0.0.0.0` | Bind address |
| `WHISPER_PORT` | `8881` | Bind port |
| `WHISPER_MODEL` | `base` | Model size to load |
| `WHISPER_DEVICE` | `cpu` | `cpu` or `cuda` |
| `WHISPER_COMPUTE_TYPE` | `int8` | `int8`, `float16`, etc. |
| `WHISPER_MAX_CONCURRENT` | `2` | Max concurrent transcriptions |

## Systemd

```bash
cp whisper-stt.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now whisper-stt.service
```
