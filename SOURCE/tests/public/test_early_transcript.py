"""The transcript is asked for at the first pause, and only used if nothing was said after it."""

from __future__ import annotations

import asyncio
import unittest
from types import SimpleNamespace

from telephony.early_transcript import MAX_EARLY_CLIPS_PER_STRETCH, EarlyTranscript
from telephony.phone_stt_background import OffPathTranscriber


class _Line:
    """A phone line: what was said so far, and what VAD makes of it."""

    def __init__(self, *, answer_secs: float = 0.0, broken: bool = False) -> None:
        self.vad = SimpleNamespace(voiced_frames=0, quiet_frames=0)
        self.audio = b""
        self.asked: list[bytes] = []
        self.answer_secs = answer_secs
        self.broken = broken
        self.early = EarlyTranscript(audio_so_far=lambda: self.audio, transcribe=self.transcribe)
        self.early.vad = self.vad
        self.early.start()

    async def transcribe(self, audio: bytes) -> str:
        self.asked.append(audio)
        await asyncio.sleep(self.answer_secs)
        if self.broken:
            raise RuntimeError("no answer")
        return audio.decode()

    async def hear(self, sounds: str) -> None:
        """One character is one 32 ms frame; "." is a frame without a voice."""
        for sound in sounds:
            self.audio += sound.encode()
            if sound == ".":
                self.vad.quiet_frames += 1
            else:
                self.vad.voiced_frames += 1
                self.vad.quiet_frames = 0
            self.early.listen()
            await asyncio.sleep(0)


class EarlyTranscriptTests(unittest.IsolatedAsyncioTestCase):
    async def test_the_clip_is_sent_before_the_pause_counts_as_the_end(self):
        line = _Line()
        await line.hear("hi......")
        asked = line.early.take()
        self.assertIsNotNone(asked)
        self.assertEqual(await asked, "hi..")
        self.assertEqual(line.asked, [b"hi.."])

    async def test_words_after_the_pause_throw_the_early_clip_away(self):
        line = _Line(answer_secs=0.05)
        await line.hear("hi...there......")
        self.assertEqual(await line.early.take(), "hi...there..")

        # Heard between the last look at the line and the end of the turn.
        line = _Line(answer_secs=0.05)
        await line.hear("hi......")
        line.vad.voiced_frames += 1
        self.assertIsNone(line.early.take())

    async def test_a_halting_speaker_costs_a_bounded_number_of_requests(self):
        line = _Line()
        await line.hear("a..b..c..d..e......")
        self.assertEqual(len(line.asked), MAX_EARLY_CLIPS_PER_STRETCH)
        self.assertIsNone(line.early.take())
        line.early.start()
        await line.hear("f......")
        self.assertIsNotNone(line.early.take())

    async def test_one_quiet_frame_inside_a_word_asks_for_nothing(self):
        line = _Line()
        await line.hear("sto.p")
        self.assertEqual(line.asked, [])
        self.assertIsNone(line.early.take())

    async def test_nothing_is_asked_early_without_a_vad(self):
        line = _Line()
        line.early.vad = None
        await line.hear("hi......")
        self.assertEqual(line.asked, [])
        self.assertIsNone(line.early.take())


class UsingTheEarlyTranscriptTests(unittest.IsolatedAsyncioTestCase):
    async def _transcripts(self, line: _Line) -> list[str]:
        said: list[str] = []

        async def frames(text):
            yield text

        async def push(frame):
            said.append(frame)

        worker = OffPathTranscriber(line.transcribe, frames, push)
        worker.submit(line.audio, early=line.early.take())
        await worker.finish_pending()
        return said

    async def test_the_early_answer_is_the_turns_transcript(self):
        line = _Line()
        await line.hear("hi......")
        self.assertEqual(await self._transcripts(line), ["hi.."])
        self.assertEqual(len(line.asked), 1)

    async def test_the_whole_clip_is_used_when_the_early_one_fails(self):
        line = _Line(broken=True)
        await line.hear("hi......")
        asked = line.early.take()
        self.assertEqual(await asked, "")
        line = _Line()
        await line.hear("......")
        line.early.drop()
        self.assertEqual(await self._transcripts(line), ["......"])

    async def test_the_reply_starts_sooner_by_the_wait_it_overlaps(self):
        async def turn(early_on: bool) -> float:
            line = _Line(answer_secs=0.2)
            if not early_on:
                line.early.vad = None
            await line.hear("hi..")
            await asyncio.sleep(0.12)
            await line.hear("....")
            started = asyncio.get_running_loop().time()
            await self._transcripts(line)
            return asyncio.get_running_loop().time() - started

        self.assertGreater(await turn(False) - await turn(True), 0.08)


if __name__ == "__main__":
    unittest.main()
