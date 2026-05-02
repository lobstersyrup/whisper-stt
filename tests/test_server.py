"""Tests for Whisper STT server."""
import io
import json
import wave
import struct
import pytest
from fastapi.testclient import TestClient

from whisper_server import app, _format_timestamp, _format_vtt_timestamp, _format_response


# ---------------------------------------------------------------------------
# Test fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def client():
    """TestClient with lifespan disabled for unit tests (no model needed)."""
    with TestClient(app) as c:
        yield c


@pytest.fixture
def sample_wav():
    """Generate a minimal 1-second 16kHz mono WAV file in memory."""
    buf = io.BytesIO()
    sample_rate = 16000
    duration = 1.0
    n_samples = int(sample_rate * duration)

    with wave.open(buf, "w") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)  # 16-bit
        wf.setframerate(sample_rate)
        # Simple sine wave at 440 Hz
        for i in range(n_samples):
            value = int(16000 * __import__("math").sin(2 * 3.14159 * 440 * i / sample_rate))
            wf.writeframes(struct.pack("<h", value))

    return buf.getvalue()


@pytest.fixture
def sample_result():
    """Mock transcription result matching _transcribe output."""
    return {
        "text": "Hello world This is a test",
        "segments": [
            {
                "id": 0,
                "start": 0.0,
                "end": 1.5,
                "text": "Hello world",
                "tokens": [],
                "temperature": 0.0,
                "avg_logprob": -0.5234,
                "compression_ratio": 1.235,
                "no_speech_prob": 0.0234,
            },
            {
                "id": 1,
                "start": 2.0,
                "end": 3.8,
                "text": "This is a test",
                "tokens": [],
                "temperature": 0.0,
                "avg_logprob": -0.4123,
                "compression_ratio": 1.123,
                "no_speech_prob": 0.0156,
            },
        ],
        "language": "en",
        "duration": 5.3,
    }


# ---------------------------------------------------------------------------
# Timestamp formatting
# ---------------------------------------------------------------------------

class TestTimestampFormatting:
    def test_format_zero(self):
        assert _format_timestamp(0) == "00:00:00,000"

    def test_format_seconds_only(self):
        assert _format_timestamp(5.5) == "00:00:05,500"

    def test_format_minutes(self):
        assert _format_timestamp(125.75) == "00:02:05,750"

    def test_format_hours(self):
        assert _format_timestamp(3723.123) == "01:02:03,123"

    def test_format_vtt_zero(self):
        assert _format_vtt_timestamp(0) == "00:00:00.000"

    def test_format_vtt_hours(self):
        assert _format_vtt_timestamp(3723.123) == "01:02:03.123"


# ---------------------------------------------------------------------------
# Response formatting
# ---------------------------------------------------------------------------

class TestResponseFormatting:
    def test_format_json(self, sample_result):
        output = _format_response(sample_result, "json")
        data = json.loads(output)
        assert data == {"text": "Hello world This is a test"}

    def test_format_text(self, sample_result):
        output = _format_response(sample_result, "text")
        assert output == "Hello world This is a test"

    def test_format_verbose_json(self, sample_result):
        output = _format_response(sample_result, "verbose_json")
        data = json.loads(output)
        assert data["text"] == "Hello world This is a test"
        assert len(data["segments"]) == 2
        assert data["language"] == "en"
        assert data["duration"] == 5.3

    def test_format_srt(self, sample_result):
        output = _format_response(sample_result, "srt")
        lines = output.strip().split("\n")
        # Should have two subtitle blocks
        assert "1" in lines
        assert "00:00:00,000 --> 00:00:01,500" in output
        assert "Hello world" in output
        assert "00:00:02,000 --> 00:00:03,800" in output
        assert "This is a test" in output

    def test_format_vtt(self, sample_result):
        output = _format_response(sample_result, "vtt")
        assert output.startswith("WEBVTT")
        assert "00:00:00.000 --> 00:00:01.500" in output
        assert "Hello world" in output
        assert "00:00:02.000 --> 00:00:03.800" in output

    def test_format_srt_numbering(self, sample_result):
        output = _format_response(sample_result, "srt")
        lines = output.strip().split("\n")
        # Check block numbers
        numbers = [l for l in lines if l.isdigit()]
        assert numbers == ["1", "2"]


# ---------------------------------------------------------------------------
# API endpoints (unit)
# ---------------------------------------------------------------------------

class TestHealthEndpoint:
    def test_health_returns_200(self, client):
        # Without lifespan, app.state won't have started_at/ready
        # but the endpoint uses getattr with defaults
        resp = client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"
        assert "state" in data
        assert "model" in data

    def test_health_has_expected_keys(self, client):
        resp = client.get("/health")
        data = resp.json()
        for key in ["status", "state", "model", "device", "compute_type",
                     "max_concurrent", "uptime_seconds", "memory_rss_mb"]:
            assert key in data


class TestModelsEndpoint:
    def test_models_returns_list(self, client):
        resp = client.get("/v1/models")
        assert resp.status_code == 200
        data = resp.json()
        assert data["object"] == "list"
        assert len(data["data"]) == 1
        assert "id" in data["data"][0]


class TestTranscriptionEndpoint:
    def test_empty_file_rejected(self, client):
        resp = client.post(
            "/v1/audio/transcriptions",
            files={"file": ("empty.wav", b"", "audio/wav")},
            data={"model": "base"},
        )
        assert resp.status_code == 400
        assert "empty" in resp.json()["detail"].lower()

    def test_missing_file_rejected(self, client):
        resp = client.post(
            "/v1/audio/transcriptions",
            data={"model": "base"},
        )
        assert resp.status_code == 422

    def test_invalid_format_rejected(self, client, sample_wav):
        resp = client.post(
            "/v1/audio/transcriptions",
            files={"file": ("test.wav", sample_wav, "audio/wav")},
            data={"model": "base", "response_format": "pdf"},
        )
        assert resp.status_code == 400
        assert "unsupported" in resp.json()["detail"].lower()
