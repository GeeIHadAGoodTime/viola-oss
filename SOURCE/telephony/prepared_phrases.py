"""Make the fixed first words of a call ready while the phone is still ringing.

The phone voice makes a whole piece of text before any of it can be heard. On the cloud
server that took 0.7 to 1.0 s for "Hi, this is Viola calling for Jay.", and 1.9 s with
other calls running, straight after the person said hello. Her introduction and the
recording notice are known before the call is dialled, so they are made during the ringing
and played at once when the model says them. Only the sound is prepared: the model still
decides what is said, and any other wording is made as before.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Iterable
from typing import Any

from core.logging_config import get_logger

logger = get_logger(__name__)


async def spoken_pieces(text: str) -> list[str]:
    """The pieces a reply that starts with *text* reaches the phone voice in."""
    from telephony.first_phrase_aggregator import FirstPhraseAggregator

    aggregator = FirstPhraseAggregator()
    pieces = [piece.text async for piece in aggregator.aggregate(text)]
    rest = await aggregator.flush()
    if rest is not None:
        pieces.append(rest.text)
    return [piece for piece in pieces if piece.strip()]


class PreparedPhraseVoice:
    """One call's view of the shared phone voice, with a few phrases already made.

    It has the ``create_stream`` surface Pipecat's Kokoro service uses and passes
    everything else through. It belongs to one call, so nothing one person's call
    prepared can be played on another's.
    """

    def __init__(self, voice: Any) -> None:
        self._voice = voice
        self._prepared: dict[tuple[str, str, str, float], asyncio.Future[list[Any]]] = {}

    def __getattr__(self, name: str) -> Any:
        return getattr(self._voice, name)

    @staticmethod
    def _key(text: str, voice: Any, lang: Any, speed: float) -> tuple[str, str, str, float]:
        return (str(text).replace("\u2019", "'").strip(), str(voice), str(lang), float(speed))

    async def prepare(self, phrases: Iterable[str], *, voice: Any, lang: Any, speed: float = 1.0) -> None:
        """Make each phrase in turn, the first one spoken first."""
        for phrase in phrases:
            key = self._key(phrase, voice, lang, speed)
            if key in self._prepared:
                continue
            made: asyncio.Future[list[Any]] = asyncio.get_running_loop().create_future()
            self._prepared[key] = made
            chunks: list[Any] = []
            try:
                async for chunk in self._voice.create_stream(phrase, voice=voice, lang=lang, speed=speed):
                    chunks.append(chunk)
            except BaseException:
                # Unfinished: whoever is waiting makes the phrase themselves.
                del self._prepared[key]
                chunks = []
                raise
            finally:
                made.set_result(chunks)

    async def create_stream(
        self, text: str, voice: Any, speed: float = 1.0, lang: Any = "en-us", **kwargs: Any
    ) -> AsyncIterator[Any]:
        made = None if kwargs else self._prepared.get(self._key(text, voice, lang, speed))
        # Shielded: a reply that is cut off must not lose the phrase for the next one.
        chunks = await asyncio.shield(made) if made is not None else []
        if chunks:
            for chunk in chunks:
                yield chunk
            return
        async for chunk in self._voice.create_stream(text, voice=voice, speed=speed, lang=lang, **kwargs):
            yield chunk


async def prepare_opening(tts: Any, opening: str) -> None:
    """Have *opening* ready on this call's voice. Does nothing for other phone voices."""
    voice = getattr(tts, "_kokoro", None)
    settings = getattr(tts, "_settings", None)
    if voice is None or settings is None or not opening.strip():
        return
    if not isinstance(voice, PreparedPhraseVoice):
        voice = PreparedPhraseVoice(voice)
        tts._kokoro = voice
    await voice.prepare(await spoken_pieces(opening), voice=settings.voice, lang=settings.language)
