"""The fixed opening words are made while the phone rings, for this call only."""

from __future__ import annotations

import asyncio
import unittest

from telephony.prepared_phrases import PreparedPhraseVoice

HELLO = "Hi, this is Viola calling for Sam."
NOTICE = "This call may be recorded and transcribed."


class _SlowVoice:
    """Stands in for the shared phone voice: two chunks per phrase, counted."""

    def __init__(self, *, seconds: float = 0.0, broken: bool = False) -> None:
        self.made: list[str] = []
        self.seconds = seconds
        self.broken = broken
        self.tokenizer = object()

    async def create_stream(self, text, voice, speed=1.0, lang="en-us"):
        self.made.append(text)
        await asyncio.sleep(self.seconds)
        if self.broken:
            raise RuntimeError("no voice")
        yield (text, voice, 1), 24000
        yield (text, voice, 2), 24000


async def _say(runtime, text, *, voice="af_heart", lang="en-us"):
    return [chunk async for chunk in runtime.create_stream(text, voice=voice, lang=lang, speed=1.0)]


class PreparedPhraseVoiceTests(unittest.IsolatedAsyncioTestCase):
    async def test_prepared_words_are_played_without_making_them_again(self):
        shared = _SlowVoice()
        voice = PreparedPhraseVoice(shared)
        await voice.prepare([HELLO, NOTICE], voice="af_heart", lang="en-us")

        self.assertEqual(await _say(voice, HELLO), await _say(_SlowVoice(), HELLO))
        self.assertEqual(await _say(voice, NOTICE), await _say(_SlowVoice(), NOTICE))
        # Said again to the next person after a phone menu.
        self.assertEqual(len(await _say(voice, NOTICE)), 2)
        self.assertEqual(shared.made, [HELLO, NOTICE])

    async def test_other_words_voice_or_language_are_made_as_before(self):
        shared = _SlowVoice()
        voice = PreparedPhraseVoice(shared)
        await voice.prepare([HELLO], voice="af_heart", lang="en-us")

        await _say(voice, "Hello there.")
        await _say(voice, HELLO, voice="bf_emma")
        await _say(voice, HELLO, lang="es")
        self.assertEqual(shared.made, [HELLO, "Hello there.", HELLO, HELLO])
        self.assertIs(voice.tokenizer, shared.tokenizer)

    async def test_a_phrase_still_being_made_is_waited_for_not_made_twice(self):
        shared = _SlowVoice(seconds=0.05)
        voice = PreparedPhraseVoice(shared)
        preparing = asyncio.create_task(voice.prepare([HELLO], voice="af_heart", lang="en-us"))
        await asyncio.sleep(0)

        cut_off = asyncio.create_task(_say(voice, HELLO))
        await asyncio.sleep(0.01)
        cut_off.cancel()
        self.assertEqual(len(await _say(voice, HELLO)), 2)
        await preparing
        self.assertEqual(shared.made, [HELLO])

    async def test_a_failed_or_cancelled_preparation_leaves_the_call_as_it_was(self):
        shared = _SlowVoice(broken=True)
        voice = PreparedPhraseVoice(shared)
        with self.assertRaises(RuntimeError):
            await voice.prepare([HELLO], voice="af_heart", lang="en-us")
        shared.broken = False
        self.assertEqual(len(await _say(voice, HELLO)), 2)

        shared = _SlowVoice(seconds=5)
        voice = PreparedPhraseVoice(shared)
        preparing = asyncio.create_task(voice.prepare([HELLO], voice="af_heart", lang="en-us"))
        await asyncio.sleep(0)
        waiting = asyncio.create_task(_say(voice, HELLO))
        await asyncio.sleep(0)
        shared.seconds = 0
        preparing.cancel()
        self.assertEqual(len(await asyncio.wait_for(waiting, timeout=2)), 2)


if __name__ == "__main__":
    unittest.main()
