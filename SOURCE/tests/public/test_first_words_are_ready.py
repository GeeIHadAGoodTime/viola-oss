"""The fixed opening words are made while the phone rings, for this call only."""

from __future__ import annotations

import asyncio
import unittest
from types import SimpleNamespace

from telephony import prepared_phrases
from telephony.prepared_phrases import USUAL_REPLIES, PreparedPhraseVoice, prepare_usual_replies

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


class UsualRepliesTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        prepared_phrases._usual_replies.clear()
        self.addCleanup(prepared_phrases._usual_replies.clear)

    @staticmethod
    def _call(shared, language="en-us"):
        return SimpleNamespace(_kokoro=shared, _settings=SimpleNamespace(voice="af_heart", language=language))

    async def test_they_are_made_once_and_every_later_call_has_them(self):
        first, second = _SlowVoice(), _SlowVoice()
        await prepare_usual_replies(self._call(first))
        self.assertEqual(first.made, list(USUAL_REPLIES))

        later_call = self._call(second)
        await prepare_usual_replies(later_call)
        # The model writes curly apostrophes.
        spoken = await _say(later_call._kokoro, "I\u2019ll have to confirm that and get back to you.")
        self.assertEqual(spoken, await _say(_SlowVoice(), "I'll have to confirm that and get back to you."))
        self.assertEqual(second.made, [])

    async def test_nothing_said_on_a_call_is_kept_for_other_calls(self):
        call = self._call(_SlowVoice())
        await prepared_phrases.prepare_opening(call, HELLO)
        await prepare_usual_replies(call)
        await _say(call._kokoro, "Sam's number is five five five.")
        kept = {key[0] for key in prepared_phrases._usual_replies}
        self.assertEqual(kept, set(USUAL_REPLIES))

    async def test_answering_the_phone_stops_the_work_and_a_later_call_finishes_it(self):
        shared = _SlowVoice(seconds=0.01)
        work = asyncio.create_task(prepare_usual_replies(self._call(shared)))
        await asyncio.sleep(0.035)
        work.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await work
        self.assertLess(len(prepared_phrases._usual_replies), len(USUAL_REPLIES))
        await prepare_usual_replies(self._call(shared))
        self.assertEqual(len(prepared_phrases._usual_replies), len(USUAL_REPLIES))

    async def test_a_voice_that_fails_leaves_nothing_behind(self):
        with self.assertRaises(RuntimeError):
            await prepare_usual_replies(self._call(_SlowVoice(broken=True)))
        self.assertEqual(prepared_phrases._usual_replies, {})
        await prepare_usual_replies(self._call(_SlowVoice()))
        self.assertEqual(len(prepared_phrases._usual_replies), len(USUAL_REPLIES))

    async def test_another_language_or_phone_voice_is_left_alone(self):
        shared = _SlowVoice()
        await prepare_usual_replies(self._call(shared, language="es"))
        await prepare_usual_replies(SimpleNamespace())
        self.assertEqual(shared.made, [])


if __name__ == "__main__":
    unittest.main()
