"""Marks the recording notice as spoken once its audio has gone out on the line."""

from __future__ import annotations

import inspect
from collections.abc import Awaitable, Callable
from typing import Any

from core.logging_config import get_logger

logger = get_logger(__name__)

try:
    from pipecat.frames.frames import (
        LLMFullResponseEndFrame,
        LLMFullResponseStartFrame,
        TTSAudioRawFrame,
        TTSTextFrame,
    )
    from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

    PIPECAT_AVAILABLE = True
except ImportError:  # pragma: no cover - Pipecat is optional in some test envs
    PIPECAT_AVAILABLE = False
    FrameDirection = None  # type: ignore[assignment] # PHONE-01: Pipecat is optional in local test environments.
    FrameProcessor = object  # type: ignore[misc, assignment] # PHONE-01: Pipecat is optional in local test environments.
    LLMFullResponseEndFrame = None  # type: ignore[assignment] # PHONE-01: Pipecat is optional in local test environments.
    LLMFullResponseStartFrame = None  # type: ignore[assignment] # PHONE-01: Pipecat is optional in local test environments.
    TTSAudioRawFrame = None  # type: ignore[assignment] # PHONE-01: Pipecat is optional in local test environments.
    TTSTextFrame = None  # type: ignore[assignment] # PHONE-01: Pipecat is optional in local test environments.


DisclosureStateCallback = Callable[[], bool]
DisclosureCallback = Callable[[], None | Awaitable[None]]


def _letters(text: str) -> str:
    return "".join(character for character in text.casefold() if character.isalnum())


class DisclosurePlaybackMarker(FrameProcessor if PIPECAT_AVAILABLE else object):  # type: ignore[misc] # PHONE-01: Pipecat fallback base.
    """Marks the notice as spoken when its own words have been played.

    Sits after ``transport.output()``, where a sentence's text frame arrives once
    its audio was sent. Being cut off after "Hi, this is Viola" is not the notice:
    a practice call on 2026-12-29 counted it as given and nobody was told.
    A reply played to its end counts too, for a voice that sends no text frames.
    """

    def __init__(
        self,
        *,
        is_disclosure_confirmed: DisclosureStateCallback,
        on_disclosure_spoken: DisclosureCallback,
        notice: str = "",
    ) -> None:
        if PIPECAT_AVAILABLE:
            super().__init__(name="disclosure_playback_marker")
        self._is_disclosure_confirmed = is_disclosure_confirmed
        self._on_disclosure_spoken = on_disclosure_spoken
        self._notice = _letters(notice)
        self._played_text = ""
        self._played_audio = False
        self._notice_heard = False
        self._marked = False

    @property
    def notice_heard(self) -> bool:
        """True once the whole notice was played to whoever is on the line now."""
        return self._notice_heard

    def forget_notice(self) -> None:
        """Someone else is about to answer (a phone menu passed the call on)."""
        self._notice_heard = False

    @property
    def playback_marked(self) -> bool:
        return self._marked

    async def process_frame(self, frame: Any, direction: Any) -> None:
        if not PIPECAT_AVAILABLE:
            return

        await super().process_frame(frame, direction)

        if direction == FrameDirection.DOWNSTREAM and self._is_disclosure_confirmed():
            self._note_played(frame)

        await self.push_frame(frame, direction)

        if self._notice_heard and not self._marked:
            await self._mark_disclosure_spoken()

    def _note_played(self, frame: Any) -> None:
        if isinstance(frame, LLMFullResponseStartFrame):
            self._played_text, self._played_audio = "", False
        elif isinstance(frame, TTSAudioRawFrame):
            self._played_audio = True
        elif isinstance(frame, TTSTextFrame):
            self._played_text += _letters(frame.text)
            if self._notice and self._notice in self._played_text:
                self._notice_heard = True
        elif isinstance(frame, LLMFullResponseEndFrame) and self._played_audio:
            self._notice_heard = True

    async def _mark_disclosure_spoken(self) -> None:
        self._marked = True
        try:
            result = self._on_disclosure_spoken()
            if inspect.isawaitable(result):
                await result
        except Exception:
            logger.exception("Recording disclosure playback callback failed")
