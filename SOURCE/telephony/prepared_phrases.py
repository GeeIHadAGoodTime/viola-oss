"""Make her fixed and most usual words ready while the phone is still ringing.

The phone voice makes a whole piece of text before any of it can be heard. On the cloud
server that took 0.7 to 1.0 s for "Hi, this is Viola calling for Jay.", and 1.9 s with
other calls running, straight after the person said hello. Her introduction and the
recording notice are known before the call is dialled, so they are made during the ringing
and played at once when the model says them. Only the sound is prepared: the model still
decides what is said, and any other wording is made as before.

The same goes for a few short replies she gives on most calls ("I'll have to confirm that
and get back to you.", "Thanks, goodbye."). About a third of her replies in the practice
calls of 2026-12-29 began with one, and each waited 0.5 to 1.3 s for its sound. They hold
nothing about anyone, so they are made once and shared by every call on this server.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Iterable
from typing import Any

from core.logging_config import get_logger

logger = get_logger(__name__)

# Whole pieces, exactly as the model words them. Never add anything about a person or a
# call: these recordings are shared by all calls.
USUAL_REPLIES = (
    "I'll have to confirm that and get back to you.",
    "I'll need to confirm that and get back to you.",
    "Let me check that.",
    "One moment.",
    "One moment while I check that.",
    "Thanks, goodbye.",
    "Thank you, goodbye.",
    "Great, thanks.",
    "Great, thank you.",
    "Thanks.",
    "Thank you.",
    "Goodbye.",
)

_PhraseKey = tuple[str, str, str, float]
_usual_replies: dict[_PhraseKey, list[Any]] = {}
_making_usual_replies = False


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
        self._prepared: dict[_PhraseKey, asyncio.Future[list[Any]]] = {}

    def __getattr__(self, name: str) -> Any:
        return getattr(self._voice, name)

    @staticmethod
    def _key(text: str, voice: Any, lang: Any, speed: float) -> _PhraseKey:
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

    async def prepare_usual_replies(self, *, voice: Any, lang: Any, speed: float = 1.0) -> None:
        """Make each usual reply no call on this server has made yet, one at a time."""
        global _making_usual_replies
        if _making_usual_replies:
            return
        _making_usual_replies = True
        try:
            for phrase in USUAL_REPLIES:
                key = self._key(phrase, voice, lang, speed)
                if key in _usual_replies:
                    continue
                chunks = [
                    chunk async for chunk in self._voice.create_stream(phrase, voice=voice, lang=lang, speed=speed)
                ]
                if chunks:
                    _usual_replies[key] = chunks
        finally:
            _making_usual_replies = False

    async def create_stream(
        self, text: str, voice: Any, speed: float = 1.0, lang: Any = "en-us", **kwargs: Any
    ) -> AsyncIterator[Any]:
        key = self._key(text, voice, lang, speed)
        made = None if kwargs else self._prepared.get(key)
        # Shielded: a reply that is cut off must not lose the phrase for the next one.
        chunks = await asyncio.shield(made) if made is not None else []
        if not chunks and not kwargs:
            chunks = _usual_replies.get(key, [])
        if chunks:
            for chunk in chunks:
                yield chunk
            return
        async for chunk in self._voice.create_stream(text, voice=voice, speed=speed, lang=lang, **kwargs):
            yield chunk


def _phrase_voice(tts: Any) -> PreparedPhraseVoice | None:
    """This call's voice with room for prepared phrases; None for other phone voices."""
    voice = getattr(tts, "_kokoro", None)
    if voice is None or getattr(tts, "_settings", None) is None:
        return None
    if not isinstance(voice, PreparedPhraseVoice):
        voice = PreparedPhraseVoice(voice)
        tts._kokoro = voice
    return voice


async def prepare_opening(tts: Any, opening: str) -> None:
    """Have *opening* ready on this call's voice. Does nothing for other phone voices."""
    voice = _phrase_voice(tts) if opening.strip() else None
    if voice is not None:
        await voice.prepare(await spoken_pieces(opening), voice=tts._settings.voice, lang=tts._settings.language)


async def prepare_usual_replies(tts: Any) -> None:
    """Have her usual short replies ready, for this call and every later one."""
    voice = _phrase_voice(tts)
    # They are English. Any other language would be made but never said.
    if voice is not None and str(tts._settings.language or "").lower().startswith("en"):
        await voice.prepare_usual_replies(voice=tts._settings.voice, lang=tts._settings.language)
