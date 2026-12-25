"""A model call that takes long says so on the screen instead of showing nothing."""

from __future__ import annotations

import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import intent.agent_loop as agent_loop
from tests.public import test_requests_with_a_waiting_confirmation as harness

setUpModule = harness.setUpModule


class SlowModelCallTests(harness.ScriptedModelCase):
    async def statuses(self, *script):
        shown = []

        async def broadcast(event, payload, **_kwargs):
            if event == "agent_progress" and not payload.get("terminal"):
                shown.append((payload["tool_name"], payload["progress"]))

        hub = SimpleNamespace(broadcast=broadcast)
        with (
            patch.object(agent_loop, "_SHOW_WAITING_AFTER_S", 0.05),
            patch("ui.websocket.event_hub.get_event_hub", lambda: hub),
        ):
            result = await self.turn("Hello", *script)
        assert result.answer == "Hi."
        return shown

    async def test_a_slow_call_is_shown_and_then_cleared(self):
        async def slow():
            await asyncio.sleep(0.4)
            return harness.says("Hi.")

        # No tool name: the Chat tab must not list the wait as a tool step.
        assert await self.statuses(slow) == [("", "Waiting for AI service"), ("", "Working on it")]

    async def test_a_normal_call_shows_nothing(self):
        assert await self.statuses(harness.says("Hi.")) == []


if __name__ == "__main__":
    unittest.main()
