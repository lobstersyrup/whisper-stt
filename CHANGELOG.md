# Changelog

## 0.1.0 — 2026-05-02

Initial release. OpenAI-compatible `/v1/audio/transcriptions` endpoint using faster-whisper.

- Supports all Whisper model sizes (tiny through large-v3-turbo)
- Output formats: json, text, srt, verbose_json, vtt
- Single-worker + thread pool architecture for RAM efficiency
- Health check with uptime and memory stats
- Systemd service unit included
