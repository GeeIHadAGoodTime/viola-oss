"""Hosted speech recognition for cloud phone calls (OpenAI transcription API).

Off unless ``VIOLA_PHONE_STT_HOSTED_MODEL`` names a priced model. While it is
off, nothing here runs and no call audio leaves the server.

Why it exists: ``small.en`` is too slow on a server without a GPU, and the GPU
worker (telephony/remote_voice.py) scales to zero, so it had to be woken for
24-35 s before each call. A hosted request answers in well under a second with
nothing to wake.

Any failure returns None and the caller runs the local model, so a call never
goes deaf because of this path. An empty transcript is a valid answer (silence,
ringing, line noise), not a failure. Audio and text are never logged.
"""

from __future__ import annotations

import io
import os
import sys
import threading
import time
import wave
from typing import TYPE_CHECKING, Any

from core.logging_config import get_logger

if TYPE_CHECKING:
    from collections.abc import Callable

logger = get_logger(__name__)

MODEL_ENV = "VIOLA_PHONE_STT_HOSTED_MODEL"
_API_URL = "https://api.openai.com/v1/audio/transcriptions"

# USD per minute of audio, developers.openai.com/api/docs/models/gpt-transcribe,
# read 2026-12-25. A model that is not listed is unpriced and is refused.
_USD_PER_MINUTE = {"gpt-transcribe": 0.0045}

_TIMEOUT_SECS = 3.0
# After this many failures in a row, turns go straight to the local model for a
# while instead of each paying the timeout first.
_FAILURE_BUDGET = 2
_BACKOFF_SECS = 30.0

_lock = threading.Lock()
_client: Any = None
_failures = 0
_skip_until = 0.0
_refused_model = ""


def hosted_stt_model() -> str:
    """The hosted model calls should use, or "" when the hosted path is off."""
    global _refused_model
    model = os.environ.get(MODEL_ENV, "").strip()
    # Cloud calls only: an installed desktop app never sends call audio out here.
    if not model or getattr(sys, "frozen", False):
        return ""
    if model not in _USD_PER_MINUTE:
        if _refused_model != model:
            _refused_model = model
            logger.error("Hosted phone STT model %s has no price; it is refused and calls use the local model", model)
        return ""
    return model


def hosted_stt_usd_per_minute() -> float:
    """Price of one minute of hosted transcription; 0.0 when the path is off."""
    return _USD_PER_MINUTE.get(hosted_stt_model(), 0.0)


def estimate_hosted_stt_cost_usd(audio_seconds: float) -> float:
    return max(0.0, float(audio_seconds or 0.0)) / 60.0 * hosted_stt_usd_per_minute()


def reset_hosted_stt_for_tests() -> None:
    global _client, _failures, _skip_until, _refused_model
    with _lock:
        if _client is not None:
            _client.close()
        _client = None
        _failures = 0
        _skip_until = 0.0
        _refused_model = ""


def _shared_client() -> Any:
    """One client per process, so turns reuse a warm connection."""
    global _client
    with _lock:
        if _client is None:
            import httpx

            _client = httpx.Client(timeout=_TIMEOUT_SECS)
        return _client


def _record(ok: bool, reason: str = "") -> None:
    global _failures, _skip_until
    with _lock:
        if ok:
            _failures = 0
            _skip_until = 0.0
            return
        _failures += 1
        tripped = _failures >= _FAILURE_BUDGET
        if tripped:
            _failures = 0
            _skip_until = time.monotonic() + _BACKOFF_SECS
    logger.warning(
        "Hosted phone STT failed (%s); the local model serves this turn%s",
        reason,
        " and the next %.0fs" % _BACKOFF_SECS if tripped else "",
    )


def _wav(audio: bytes, sample_rate: int) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(int(sample_rate))
        out.writeframes(audio)
    return buffer.getvalue()


def hosted_transcribe_pcm(
    audio: bytes,
    sample_rate: int,
    *,
    api_key: str,
    language: Any,
    prompt: str = "",
    on_billed_seconds: Callable[[float], None] | None = None,
) -> str | None:
    """Transcribe mono PCM16 audio; None -> use the local model. Blocking.

    With a hint, a short quiet "Hello" sometimes comes back empty (call 55459f42;
    10 of 48 test clips, 6 without it). So an empty answer is asked once more without it.
    """
    text = _request_transcript(
        audio, sample_rate, api_key=api_key, language=language, prompt=prompt, on_billed_seconds=on_billed_seconds
    )
    if text is None or text.strip() or not prompt.strip():
        return text
    again = _request_transcript(
        audio, sample_rate, api_key=api_key, language=language, prompt="", on_billed_seconds=on_billed_seconds
    )
    return again or text


def _request_transcript(
    audio: bytes,
    sample_rate: int,
    *,
    api_key: str,
    language: Any,
    prompt: str,
    on_billed_seconds: Callable[[float], None] | None,
) -> str | None:
    model = hosted_stt_model()
    if not model or not audio or not api_key or sample_rate <= 0:
        return None
    with _lock:
        if time.monotonic() < _skip_until:
            return None

    import httpx

    data = {"model": model, "response_format": "json"}
    language_code = str(getattr(language, "value", language) or "").split("-", 1)[0].strip().lower()
    if language_code:
        data["language"] = language_code
    if prompt.strip():
        data["prompt"] = prompt.strip()
    seconds = len(audio) / (2.0 * sample_rate)
    started = time.perf_counter()
    try:
        response = _shared_client().post(
            _API_URL,
            headers={"Authorization": "Bearer %s" % api_key},
            data=data,
            files={"file": ("turn.wav", _wav(audio, sample_rate), "audio/wav")},
        )
    except httpx.HTTPError as exc:
        # A request that timed out after it was sent may still be billed.
        if on_billed_seconds is not None and isinstance(exc, httpx.ReadTimeout):
            on_billed_seconds(seconds)
        _record(False, type(exc).__name__)
        return None
    if response.status_code != 200:
        _record(False, "HTTP %d" % response.status_code)
        return None
    if on_billed_seconds is not None:
        on_billed_seconds(seconds)
    try:
        body = response.json()
    except ValueError:
        body = None
    text = body.get("text") if isinstance(body, dict) else None
    if not isinstance(text, str):
        _record(False, "no text in the answer")
        return None
    _record(True)
    logger.debug("Hosted phone STT: %.0fms for %.1fs of audio", (time.perf_counter() - started) * 1000.0, seconds)
    return text
