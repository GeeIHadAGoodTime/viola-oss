"""Do not talk over the person on the line.

Two gaps, both heard on call d9636538 ("you're interrupting me a little bit"):

1. Nothing looked at the line just before her audio started. A reply takes about three
   seconds to make; if the person began their next sentence meanwhile, it was played on
   top of them. ``ReplyHoldProcessor`` waits instead. If their words turn out to be a new
   turn, the normal interruption drops the waiting reply and she answers all of it.
2. Their words are only transcribed once they pause, so a person talking over her was
   not noticed until their whole sentence was done. ``EarlyWords`` transcribes what has
   been said so far, only while she holds the floor, and passes it on as an interim
   transcript. The existing turn rules (minimum words, echo check) decide what it means.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable
from typing import Any

from core.logging_config import get_logger

logger = get_logger(__name__)

try:
    from pipecat.frames.frames import InterruptionFrame, LLMFullResponseStartFrame, TTSAudioRawFrame
    from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

    PIPECAT_AVAILABLE = True
except ImportError:  # pragma: no cover - exercised only without pipecat installed
    PIPECAT_AVAILABLE = False
    FrameProcessor = object  # type: ignore[assignment,misc]

# A noisy line can look like speech forever. A real speaker is transcribed long before
# this, so after it the sound is treated as noise until it stops.
REPLY_HOLD_MAX_SECS = 4.0
# The transcript is still on its way through the pipeline when transcription ends.
REPLY_HOLD_SETTLE_SECS = 0.1
_POLL_SECS = 0.02
EARLY_WORDS_EVERY_SECS = 0.8
# Her voice comes back off the other person's phone within about a second.
ECHO_RETURN_SECS = 1.5


class FarEndSpeech:
    """Whether the other person is talking, or has words still being transcribed."""

    def __init__(self, *, transcribing: Callable[[], bool] | None = None) -> None:
        self._transcribing = transcribing
        self.talking = False
        # Counts stretches of speech, so one can be told apart from the next.
        self.stretch = 0
        # When the audio sent so far will have finished playing (an estimate).
        self._her_voice_until = float("-inf")
        self._started_at = float("-inf")
        self._may_be_echo = False

    def note_started(self) -> None:
        now = time.monotonic()
        audible = now <= self._her_voice_until + ECHO_RETURN_SECS
        # Words from the stretch just before may still be on their way.
        follows_echo = self._may_be_echo and now - self._started_at <= 2 * ECHO_RETURN_SECS
        self._may_be_echo = audible or follows_echo
        self._started_at = now
        self.talking = True
        self.stretch += 1

    def note_her_audio(self, seconds: float) -> None:
        self._her_voice_until = max(time.monotonic(), self._her_voice_until) + seconds

    def note_her_audio_dropped(self) -> None:
        self._her_voice_until = min(self._her_voice_until, time.monotonic())

    def may_be_her_echo(self) -> bool:
        """False when the speech began while nothing of hers was audible on the line.

        On call 26b0067c the person asked back the question she had asked 14 s earlier.
        Her next reply was being prepared, so the wording alone looked like her echo and
        the question was dropped.
        """
        return self._may_be_echo

    def note_stopped(self) -> None:
        self.talking = False

    @property
    def busy(self) -> bool:
        return self.talking or bool(self._transcribing is not None and self._transcribing())


class EarlyWords:
    """Transcribes speech that is still going on, while Viola holds the floor."""

    def __init__(
        self,
        *,
        audio_so_far: Callable[[], bytes],
        transcribe: Callable[[bytes], Awaitable[str]],
        push_words: Callable[[str], Awaitable[None]],
        every_secs: float = EARLY_WORDS_EVERY_SECS,
    ) -> None:
        self._audio_so_far = audio_so_far
        self._transcribe = transcribe
        self._push_words = push_words
        self._every_secs = every_secs
        # Set by the call once it knows when she is speaking or about to.
        self.bot_has_floor: Callable[[], bool] | None = None
        self._task: asyncio.Task[None] | None = None

    def start(self) -> None:
        self.stop()
        if self.bot_has_floor is not None:
            self._task = asyncio.create_task(self._run(), name="phone-early-words")

    def stop(self) -> None:
        task, self._task = self._task, None
        if task is not None and not task.done():
            task.cancel()

    async def _run(self) -> None:
        while True:
            await asyncio.sleep(self._every_secs)
            if self.bot_has_floor is None or not self.bot_has_floor():
                continue
            try:
                words = (await self._transcribe(self._audio_so_far()) or "").strip()
            except asyncio.CancelledError:
                raise
            # The full sentence is still transcribed normally when they pause.
            except Exception:  # noqa: BLE001, RUF100
                logger.warning("Early phone transcription failed; waiting for the full sentence", exc_info=True)
                return
            if words:
                await self._push_words(words)


class ReplyHoldProcessor(FrameProcessor if PIPECAT_AVAILABLE else object):  # type: ignore[misc]
    """Sits after TTS and holds a reply's first audio while the other person is talking.

    Holding means not returning from ``process_frame``: everything behind the audio stays
    queued in order, and an interruption cancels the wait and empties that queue, exactly
    as it does for audio already on its way out. A reply that has started is never held.
    """

    def __init__(
        self,
        far_end: FarEndSpeech,
        *,
        also_wait_for: Callable[[], bool] | None = None,
        on_held: Callable[[float, bool], None] | None = None,
        max_hold_secs: float = REPLY_HOLD_MAX_SECS,
        settle_secs: float = REPLY_HOLD_SETTLE_SECS,
    ) -> None:
        if PIPECAT_AVAILABLE:
            super().__init__(name="phone_reply_hold")
        self._far_end = far_end
        self._also_wait_for = also_wait_for
        self._on_held = on_held
        self._max_hold_secs = max_hold_secs
        self._settle_secs = settle_secs
        self._reply_not_started = False
        self._noise_stretch = -1

    async def process_frame(self, frame: Any, direction: Any) -> None:
        await super().process_frame(frame, direction)
        if direction == FrameDirection.DOWNSTREAM:
            if isinstance(frame, LLMFullResponseStartFrame):
                self._reply_not_started = True
            elif isinstance(frame, TTSAudioRawFrame) and self._reply_not_started:
                self._reply_not_started = False
                await self._wait_for_the_line()
            if isinstance(frame, TTSAudioRawFrame):
                self._far_end.note_her_audio(len(frame.audio) / (2.0 * frame.sample_rate * frame.num_channels))
        if isinstance(frame, InterruptionFrame):
            self._far_end.note_her_audio_dropped()
        await self.push_frame(frame, direction)

    def _line_taken(self) -> bool:
        if self._also_wait_for is not None and self._also_wait_for():
            return True
        return self._far_end.busy and self._far_end.stretch != self._noise_stretch

    async def _wait_for_the_line(self) -> None:
        if not self._line_taken():
            return
        started = time.monotonic()
        free_since: float | None = None
        gave_up = False
        while free_since is None or time.monotonic() - free_since < self._settle_secs:
            if time.monotonic() - started >= self._max_hold_secs:
                self._noise_stretch = self._far_end.stretch
                gave_up = True
                break
            await asyncio.sleep(_POLL_SECS)
            if self._line_taken():
                free_since = None
            elif free_since is None:
                free_since = time.monotonic()
        held = time.monotonic() - started
        logger.info("Phone reply waited %.1fs for the other person%s", held, " (gave up)" if gave_up else "")
        if self._on_held is not None:
            self._on_held(held, gave_up)
