"""Ask for the transcript when the person goes quiet, not when they are known to be done.

A turn is only over after 0.2 s without a voice, and the clip was sent for transcription
after that wait. Hosted transcription takes about another half second, so the two ran one
after the other on every reply. The clip is complete as soon as the voice stops. So it is
sent after the first two quiet frames (64 ms), and by the time the pause counts as the end
of the turn the answer is already on its way.

Nothing is decided on the early clip alone. If any voice follows it, it is thrown away and
the whole clip is transcribed as before. The end of the turn, and who may interrupt whom,
stay with VAD and Smart Turn.

Each thrown-away clip is a paid request, so one stretch of speech gets at most two.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import Any

from core.logging_config import get_logger

logger = get_logger(__name__)

# Frames of 32 ms. One quiet frame also happens inside words.
QUIET_FRAMES_BEFORE_ASKING = 2
MAX_EARLY_CLIPS_PER_STRETCH = 2


class EarlyTranscript:
    """The transcript of the current stretch of speech, asked for at its last pause."""

    def __init__(self, *, audio_so_far: Callable[[], bytes], transcribe: Callable[[bytes], Awaitable[str]]) -> None:
        self._audio_so_far = audio_so_far
        self._transcribe = transcribe
        # Set by the call: the VAD analyzer that decides when the person is quiet.
        self.vad: Any = None
        self._asked: asyncio.Task[str] | None = None
        self._voiced_when_asked = 0
        self._clips = 0

    def start(self) -> None:
        """A new stretch of speech began."""
        self.drop()
        self._clips = 0

    def drop(self) -> None:
        asked, self._asked = self._asked, None
        if asked is not None:
            asked.cancel()

    def listen(self) -> None:
        """Look at the line after another piece of audio arrived."""
        if self.vad is None:
            return
        if self._asked is not None and self.vad.voiced_frames != self._voiced_when_asked:
            self.drop()
        if (
            self._asked is None
            and self._clips < MAX_EARLY_CLIPS_PER_STRETCH
            and self.vad.quiet_frames >= QUIET_FRAMES_BEFORE_ASKING
        ):
            self._clips += 1
            self._voiced_when_asked = self.vad.voiced_frames
            self._asked = asyncio.create_task(self._ask(self._audio_so_far()), name="phone-early-transcript")

    def take(self) -> asyncio.Task[str] | None:
        """The request that covers everything said in this stretch, if there is one."""
        if self._asked is not None and self.vad.voiced_frames != self._voiced_when_asked:
            self.drop()
        asked, self._asked = self._asked, None
        return asked

    async def _ask(self, audio: bytes) -> str:
        try:
            return (await self._transcribe(audio) or "").strip()
        # The whole clip is still there and is transcribed instead.
        except Exception:  # noqa: BLE001, RUF100
            logger.warning("Early phone transcript failed; using the whole clip", exc_info=True)
            return ""


def watch_pauses(stt: Any, vad: Any) -> None:
    """Let *stt* ask early, going by *vad*. Hosted transcription only: the local model is too slow to run twice."""
    from telephony.hosted_stt import hosted_stt_model

    early = getattr(stt, "early_transcript", None)
    if early is not None and stt.uses_early_transcript and hosted_stt_model():
        early.vad = vad
