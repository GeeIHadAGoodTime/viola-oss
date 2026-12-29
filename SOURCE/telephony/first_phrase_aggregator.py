"""Start speaking at the first natural pause of a reply.

The phone voice makes a whole piece of text before any of it can be heard, and the time
grows with the length: on the cloud server about 0.7 s for "Sorry about that" against
1.1 s for "Sorry about that, I'll stop interrupting you". Only the FIRST piece of a reply
is cut short, and only where a speaker would pause anyway (a comma, dash, semicolon or
colon). Everything after it is made a sentence at a time, as before, while the first
piece plays.

No piece starts with a space. The sentence splitter counts from the first letter, so with a
space in front every later sentence was cut one character early: "What time do you close"
lost its question mark, which was then voiced on its own.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

from pipecat.utils.text.base_text_aggregator import Aggregation, AggregationType
from pipecat.utils.text.simple_text_aggregator import SimpleTextAggregator

# About one second of speech. Anything shorter would finish playing before the rest of
# the sentence is ready and leave a gap.
FIRST_PHRASE_MIN_CHARS = 15
_PAUSES_BEFORE_SPACE = ",;:"
_DASHES = "\u2014\u2013"


class FirstPhraseAggregator(SimpleTextAggregator):
    """Whole sentences, except that a reply's first sentence may start early."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._at_reply_start = True

    async def aggregate(self, text: str) -> AsyncIterator[Aggregation]:
        for char in text:
            if not self._text and char.isspace():
                continue
            self._text += char
            result = await self._check_sentence_with_lookahead(char) or self._first_phrase(char)
            if result:
                self._text = self._text.lstrip()
                self._at_reply_start = False
                yield result

    def _first_phrase(self, char: str) -> Aggregation | None:
        if not self._at_reply_start:
            return None
        phrase = self._text.strip()
        pause = char in _DASHES or (char.isspace() and phrase[-1:] and phrase[-1] in _PAUSES_BEFORE_SPACE)
        if not pause or len(phrase) < FIRST_PHRASE_MIN_CHARS or " " not in phrase:
            return None
        self._text = ""
        self._needs_lookahead = False
        return Aggregation(text=phrase, type=AggregationType.SENTENCE)

    async def flush(self) -> Aggregation | None:
        remaining = await super().flush()
        self._at_reply_start = True
        return remaining

    async def handle_interruption(self) -> None:
        await super().handle_interruption()
        self._at_reply_start = True

    async def reset(self) -> None:
        await super().reset()
        self._at_reply_start = True
