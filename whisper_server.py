#!/usr/bin/env python3
"""
Whisper STT FastAPI Server

OpenAI-compatible Speech-to-Text API server using faster-whisper.
All Whisper model sizes supported. Single-file, local inference -- no external API calls.
"""
import io
import os
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager

import psutil
import uvicorn
from fastapi import FastAPI, Form, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse, PlainTextResponse
from faster_whisper import WhisperModel
from pydantic import BaseModel

# ---------------------------------------------------------------------------
# Server Configuration (all overridable via environment variables)
# ---------------------------------------------------------------------------
_HOST = os.getenv("WHISPER_HOST", "0.0.0.0")
_PORT = int(os.getenv("WHISPER_PORT", "8881"))
_MAX_CONCURRENT = int(os.getenv("WHISPER_MAX_CONCURRENT", "2"))
_DEFAULT_MODEL_SIZE = os.getenv("WHISPER_MODEL", "base")
_DEVICE = os.getenv("WHISPER_DEVICE", "cpu")
_COMPUTE_TYPE = os.getenv("WHISPER_COMPUTE_TYPE", "int8")

# All supported Whisper model sizes
MODEL_SIZES = ["tiny", "tiny.en", "base", "base.en", "small", "small.en",
               "medium", "medium.en", "large-v1", "large-v2", "large-v3", "large-v3-turbo"]

OUTPUT_FORMATS = ["json", "text", "srt", "verbose_json", "vtt"]


def _format_timestamp(seconds: float) -> str:
    """Convert seconds to SRT/VTT timestamp format (HH:MM:SS,mmm)."""
    total_ms = int(round(seconds * 1000))
    h = total_ms // 3600000
    m = (total_ms % 3600000) // 60000
    s = (total_ms % 60000) // 1000
    ms = total_ms % 1000
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def _format_vtt_timestamp(seconds: float) -> str:
    """Convert seconds to VTT timestamp format (HH:MM:SS.mmm)."""
    total_ms = int(round(seconds * 1000))
    h = total_ms // 3600000
    m = (total_ms % 3600000) // 60000
    s = (total_ms % 60000) // 1000
    ms = total_ms % 1000
    return f"{h:02d}:{m:02d}:{s:02d}.{ms:03d}"


def _transcribe(model: WhisperModel, audio_bytes: bytes, language: str = None,
                prompt: str = None, temperature: float = 0.0) -> dict:
    """Run transcription synchronously (called in thread pool). Returns raw result dict."""
    audio_file = io.BytesIO(audio_bytes)
    segments, info = model.transcribe(
        audio_file,
        language=language or None,
        initial_prompt=prompt or None,
        temperature=temperature,
        beam_size=5,
        vad_filter=True,
    )

    segment_list = []
    full_text = []
    for segment in segments:
        segment_list.append({
            "id": segment.id,
            "start": round(segment.start, 2),
            "end": round(segment.end, 2),
            "text": segment.text.strip(),
            "tokens": [],
            "temperature": temperature,
            "avg_logprob": round(segment.avg_logprob, 4),
            "compression_ratio": round(segment.compression_ratio, 4),
            "no_speech_prob": round(segment.no_speech_prob, 4),
        })
        full_text.append(segment.text.strip())

    return {
        "text": " ".join(full_text),
        "segments": segment_list,
        "language": info.language,
        "duration": round(info.duration, 2),
    }


def _format_response(result: dict, response_format: str) -> str:
    """Format raw transcription result into the requested output format."""
    if response_format == "text":
        return result["text"]

    if response_format == "json":
        import json
        return json.dumps({"text": result["text"]})

    if response_format == "verbose_json":
        import json
        return json.dumps(result)

    if response_format == "srt":
        lines = []
        for i, seg in enumerate(result["segments"], 1):
            lines.append(str(i))
            lines.append(f"{_format_timestamp(seg['start'])} --> {_format_timestamp(seg['end'])}")
            lines.append(seg["text"])
            lines.append("")
        return "\n".join(lines)

    if response_format == "vtt":
        lines = ["WEBVTT", ""]
        for i, seg in enumerate(result["segments"], 1):
            lines.append(f"{_format_vtt_timestamp(seg['start'])} --> {_format_vtt_timestamp(seg['end'])}")
            lines.append(seg["text"])
            lines.append("")
        return "\n".join(lines)

    return result["text"]


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model once at startup."""
    app.state.started_at = time.time()
    print(f"Loading faster-whisper model '{_DEFAULT_MODEL_SIZE}' on {_DEVICE} ({_COMPUTE_TYPE})...")
    app.state.model = WhisperModel(_DEFAULT_MODEL_SIZE, device=_DEVICE, compute_type=_COMPUTE_TYPE)
    app.state.executor = ThreadPoolExecutor(max_workers=_MAX_CONCURRENT)
    app.state.ready = True
    print(f"Whisper ready! (max {_MAX_CONCURRENT} concurrent, model: {_DEFAULT_MODEL_SIZE})")
    yield
    app.state.ready = False
    app.state.executor.shutdown(wait=False)


app = FastAPI(
    title="Whisper STT",
    description="OpenAI-compatible Speech-to-Text API using faster-whisper",
    lifespan=lifespan,
)


class ModelEntry(BaseModel):
    id: str
    object: str = "model"
    created: int = 0
    owned_by: str = "whisper"


@app.get("/v1/models")
async def list_models():
    """OpenAI-compatible models endpoint. Returns the currently loaded model."""
    return {
        "object": "list",
        "data": [
            {
                "id": _DEFAULT_MODEL_SIZE,
                "object": "model",
                "created": 0,
                "owned_by": "whisper",
                "description": f"Whisper STT model: {_DEFAULT_MODEL_SIZE}",
            }
        ],
    }


@app.post("/v1/audio/transcriptions")
async def transcribe(
    request: Request,
    file: UploadFile,
    model: str = Form(default=_DEFAULT_MODEL_SIZE),
    language: str = Form(default=""),
    prompt: str = Form(default=""),
    response_format: str = Form(default="json"),
    temperature: float = Form(default=0.0),
):
    """
    OpenAI-compatible transcription endpoint.
    Transcribes audio to text using faster-whisper.
    Supports response_format: json, text, srt, verbose_json, vtt.
    """
    if model != _DEFAULT_MODEL_SIZE:
        raise HTTPException(
            400,
            f"Model '{model}' is not loaded. This server runs '{_DEFAULT_MODEL_SIZE}'. "
            f"Set WHISPER_MODEL env var to change the loaded model. "
            f"Supported sizes: {', '.join(MODEL_SIZES)}",
        )

    rf = (response_format or "json").lower()
    if rf not in OUTPUT_FORMATS:
        raise HTTPException(400, f"Unsupported format '{rf}'. Supported: {', '.join(OUTPUT_FORMATS)}")

    # Read file into memory
    audio_bytes = await file.read()
    if not audio_bytes:
        raise HTTPException(400, "Empty audio file")

    lang = language.strip() or None
    prompt_text = prompt.strip() or None

    state = request.app.state
    import asyncio
    loop = asyncio.get_running_loop()

    result = await loop.run_in_executor(
        state.executor,
        _transcribe,
        state.model,
        audio_bytes,
        lang,
        prompt_text,
        temperature,
    )

    output = _format_response(result, rf)

    if rf in ("json", "verbose_json"):
        import json
        return JSONResponse(content=json.loads(output))

    return PlainTextResponse(content=output)


@app.get("/health")
async def health(request: Request):
    """
    Health check endpoint. Always public -- no auth required.
    Returns model loading state, uptime, memory usage, and server config.
    """
    state = request.app.state
    started_at = getattr(state, "started_at", None)
    uptime = int(time.time() - started_at) if started_at else 0
    process = psutil.Process()
    mem_info = process.memory_info()
    return {
        "status": "ok",
        "state": "ready" if getattr(state, "ready", False) else "loading",
        "model": _DEFAULT_MODEL_SIZE,
        "device": _DEVICE,
        "compute_type": _COMPUTE_TYPE,
        "max_concurrent": _MAX_CONCURRENT,
        "uptime_seconds": uptime,
        "memory_rss_mb": mem_info.rss // (1024 * 1024),
    }


if __name__ == "__main__":
    uvicorn.run(app, host=_HOST, port=_PORT, workers=1)
