"""One message, several requests, and one of them waits for the user's yes.

A scripted fake model drives the real executor and approval store. Before 1.0.7
the question ended the turn at once: whatever else the message asked for was
dropped without a word, and on the next turn the runtime told the model that
"confirm" was its whole task.
"""

from __future__ import annotations

import copy
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from tests.public.test_deferred_confirmation_contract import _close_profile_handlers

agent_executor_module = None

FORGET = {"action": "delete", "path": "notes.md", "line_number": 3}
FORGET_OTHER = {"action": "delete", "path": "notes.md", "line_number": 9}
REQUEST = "Forget that one, tell me the weather in Paris and set a tea timer"


def setUpModule():
    global agent_executor_module
    profile = Path(unittest.enterModuleContext(tempfile.TemporaryDirectory(prefix="viola-waiting-confirmation-")))
    unittest.enterModuleContext(
        patch.dict(
            os.environ,
            {
                "VIOLA_DATA_DIR": str(profile / "data"),
                "VIOLA_CACHE_DIR": str(profile / "cache"),
                "VIOLA_LOG_DIR": str(profile / "logs"),
                "VIOLA_AI_SOURCE_OVERRIDE": "local",
            },
        )
    )
    unittest.enterModuleContext(patch.object(Path, "home", return_value=profile / "home"))
    unittest.addModuleCleanup(_close_profile_handlers, profile)
    import intent.agent_executor as executor_module

    agent_executor_module = executor_module


def calls(*items, text=""):
    """A model turn that asks for tools, in the provider's own shape."""
    tool_calls = [
        {"tool": name, "args": dict(args), "tool_use_id": "%s-%d" % (name, index)}
        for index, (name, args) in enumerate(items)
    ]
    return {
        "type": "tool_call",
        **tool_calls[0],
        "_all_tool_calls": tool_calls,
        "_raw_content": {
            "_openai_assistant": True,
            "content": text,
            "tool_calls": [
                {
                    "id": call["tool_use_id"],
                    "type": "function",
                    "function": {"name": call["tool"], "arguments": json.dumps(call["args"])},
                }
                for call in tool_calls
            ],
        },
    }


def says(text):
    return {"type": "answer", "answer": text}


class ScriptedModelCase(unittest.IsolatedAsyncioTestCase):
    """The real executor and approval store, with a model that follows a script."""

    def setUp(self):
        from config.settings import settings
        from intent.approval import ApprovalManager
        from services.idempotency import IdempotencyStore

        self.enterContext(patch.object(settings, "ai_source_override", "local"))
        self.enterContext(patch.object(agent_executor_module, "save_checkpoint", lambda *a, **k: None))
        self.enterContext(patch.object(agent_executor_module, "append_step", lambda *a, **k: None))
        self.enterContext(patch.object(agent_executor_module, "_dispatch_hook", lambda *a, **k: None))
        store = IdempotencyStore()
        self.enterContext(patch.object(agent_executor_module, "get_idempotency_store", lambda: store))

        async def read_reply(_self, text, _action, _risk):
            words = text.strip().lower()
            return "affirm" if words.startswith("confirm") else "deny" if words.startswith("cancel") else "unclear"

        self.enterContext(patch.object(ApprovalManager, "_classify_response", read_reply))
        self.approval = ApprovalManager()
        self.ran: list[tuple[str, dict]] = []
        self.sent: list[list[dict]] = []
        self.tool_data: dict[str, dict] = {}

    async def turn(self, user_text, *script):
        """One user message, answered by the scripted model turns."""
        replies = list(script)

        async def model(messages=None, **_kwargs):
            self.sent.append(copy.deepcopy(messages))
            assert replies, "the model was asked for one more turn than expected"
            reply = replies.pop(0)
            if isinstance(reply, Exception):
                raise reply
            if callable(reply):
                reply = await reply()
            return reply

        async def run_tool(name, args, *_a, **_k):
            self.ran.append((name, dict(args)))
            data = self.tool_data.get(args.get("action"), {"text": "%s ok" % name})
            return {"success": True, "data": data}

        names = ("memory", "weather", "timer")
        provider = MagicMock()
        provider.native_tools_supported = True
        provider.route_command_native = AsyncMock(side_effect=model)
        provider.config = SimpleNamespace(model="gpt-5.4-mini")
        provider.ensure_servers_ready = AsyncMock()
        provider.update_tool_filters = AsyncMock()
        provider.effective_model = "gpt-5.4-mini"
        provider.mcp_server_status = {"core": True}
        provider.sdk_requires_mcp_preconnect = True
        hub = MagicMock()
        hub._tool_routes = {name: object() for name in names}
        hub._tool_schemas = {name: {"name": name} for name in names}
        hub.call_tool = AsyncMock(side_effect=run_tool)
        hub.get_tool_schemas = MagicMock(return_value="")
        hub.list_tools = MagicMock(return_value=[{"name": name} for name in names])
        hub.find_required_tier = MagicMock(return_value=None)
        hub.shutdown = AsyncMock()
        hub.last_approval_path = None
        executor = agent_executor_module.AgentExecutor(
            llm_caller=provider,
            approval_manager=self.approval,
            mcp_hub=hub,
            native_tools=[{"name": name} for name in names],
            user_id="test-user",
        )
        executor._finalize_log = MagicMock()
        self.executor = executor
        result = await executor.run(user_text, None, post_turn_memory_extraction=False)
        executor._retire_unanswered_confirmations(self.approval_turn_start)
        assert not replies, "the turn ended with %d scripted model turns unused" % len(replies)
        return result

    async def asyncSetUp(self):
        import time

        self.approval_turn_start = time.monotonic()


class WaitingConfirmationTests(ScriptedModelCase):
    def last_text(self):
        return json.dumps(self.sent[-1])

    # -- the other request in the same message -----------------------------------------------

    async def test_answer_to_the_other_request_is_in_the_reply(self):
        for order in ("question first", "question last"):
            with self.subTest(order):
                self.ran.clear()
                self.approval = type(self.approval)()
                both = [("memory", FORGET), ("weather", {"location": "Paris"})]
                if order == "question last":
                    both.reverse()
                result = await self.turn(
                    "Forget that one and tell me the weather in Paris",
                    calls(*both),
                    says("It is 18 degrees in Paris."),
                )
                assert [name for name, _ in self.ran] == ["weather"]
                assert "18 degrees" in result.answer
                assert "confirm or cancel before I" in result.answer
                assert result.answer.index("18 degrees") < result.answer.index("confirm or cancel")
                assert result.error == "confirmation_required" and result.ok is False
                assert result.continue_listening is True
                assert result.params["tool_args"] == FORGET

    async def test_answer_found_on_an_earlier_step_is_in_the_reply(self):
        result = await self.turn(
            "Tell me the weather in Paris, then forget that one",
            calls(("weather", {"location": "Paris"})),
            calls(("memory", FORGET)),
            says("It is 18 degrees in Paris."),
        )
        assert "18 degrees" in result.answer and "confirm or cancel before I" in result.answer

    async def test_text_written_next_to_the_action_is_not_lost(self):
        result = await self.turn(
            "What is six times seven, and forget that one",
            calls(("memory", FORGET), text="Six times seven is 42."),
            says("Six times seven is 42."),
        )
        assert "42" in result.answer and "confirm or cancel before I" in result.answer

    async def test_only_the_question_needs_no_second_model_call(self):
        result = await self.turn("Forget that one", calls(("memory", FORGET)))
        assert result.answer.startswith("Please confirm or cancel before I")
        assert self.ran == []

    async def test_a_changing_action_beside_the_question_is_not_skipped_silently(self):
        result = await self.turn(
            REQUEST,
            calls(("memory", FORGET), ("timer", {"action": "set", "minutes": 4})),
            calls(("timer", {"action": "set", "minutes": 4})),
            says("Your tea timer is set."),
        )
        assert self.ran == [("timer", {"action": "set", "minutes": 4})]
        assert "tea timer is set" in result.answer and "confirm or cancel" in result.answer

    async def test_a_second_question_waits_its_turn(self):
        result = await self.turn(
            "Forget both of those",
            calls(("memory", FORGET), ("memory", FORGET_OTHER)),
            calls(("memory", FORGET_OTHER)),
            says("I will ask about the second one after this."),
        )
        assert self.ran == []
        waiting = self.approval.pending_confirmations_for_prompt()
        assert [item["tool_args"] for item in waiting] == [FORGET]
        assert result.answer.count("confirm or cancel before I") == 1

    async def test_model_failure_after_the_question_still_asks_it(self):
        result = await self.turn(
            REQUEST,
            calls(("memory", FORGET), ("weather", {"location": "Paris"})),
            {"type": "ai_no_result", "no_result": {"reason": "empty"}},
        )
        assert "confirm or cancel before I" in result.answer
        assert result.error == "confirmation_required"

    async def test_the_question_is_spoken_after_a_long_answer(self):
        from services.llm.answer_stream import LONG_ANSWER_LINES, FinalAnswerSpeechGate, spoken_reply

        facts = "Paris is mild today. " + "The wind stays light all afternoon. " * 20
        result = await self.turn(
            "Forget that one and tell me the weather in Paris",
            calls(("memory", FORGET), ("weather", {"location": "Paris"})),
            says(facts.strip()),
        )
        question = result.answer.rpartition("\n\n")[2]
        assert question.startswith("Please confirm or cancel before I")
        assert spoken_reply(result.answer).endswith("%s %s" % (LONG_ANSWER_LINES, question))
        for long_answer_lines in (LONG_ANSWER_LINES, None):
            for suffix_said in (False, True):
                gate = FinalAnswerSpeechGate(long_answer_lines=long_answer_lines)
                gate._spoken = ["Paris is mild today."]
                gate._suffix_said = suffix_said
                rest = gate.finish(result.answer)
                assert rest.endswith(question) and rest.count(question) == 1, rest

    async def test_a_missed_memory_search_does_not_disable_forgetting(self):
        self.tool_data = {"search": {"scope": "all_memory", "matched": False, "match_count": 0}}
        result = await self.turn(
            "Forget that one",
            calls(("memory", {"action": "search", "query": "tea"})),
            calls(("memory", {"action": "read", "path": "notes.md"})),
            calls(("memory", {"action": "read", "path": "notes.md"})),
            calls(("memory", FORGET)),
            says("I found the note."),
        )
        # The read finds the line the search missed; only its repeat is skipped.
        assert [args["action"] for _, args in self.ran] == ["search", "read"]
        assert "confirm or cancel before I" in result.answer

    # -- the rest of the request after the user's answer --------------------------------------

    async def ask_first(self):
        import time

        await self.turn(REQUEST, calls(("memory", FORGET)))
        self.ran.clear()
        self.sent.clear()
        self.approval_turn_start = time.monotonic()

    async def test_after_the_yes_the_model_is_told_what_is_still_open(self):
        await self.ask_first()
        result = await self.turn(
            "confirm",
            calls(("memory", FORGET)),
            calls(("weather", {"location": "Paris"})),
            says("Forgotten. It is 18 degrees in Paris."),
        )
        assert [name for name, _ in self.ran] == ["memory", "weather"]
        assert result.ok is True
        for sent in self.sent[1:]:
            text = json.dumps(sent)
            assert REQUEST in text
            assert "Do not go back to an older one" not in text
            assert "They are not your task" not in text

    async def test_open_work_survives_a_second_question(self):
        await self.ask_first()
        result = await self.turn(
            "confirm",
            calls(("memory", FORGET)),
            calls(("memory", FORGET_OTHER)),
            says("The first one is gone."),
        )
        assert "first one is gone" in result.answer and "confirm or cancel" in result.answer
        waiting = self.approval.pending_confirmations_for_prompt()
        assert REQUEST in json.dumps(waiting)

    async def test_prompt_frame_of_the_next_turn_carries_the_open_request(self):
        from intent.context_builder import ContextBuilder

        await self.ask_first()
        builder = ContextBuilder.__new__(ContextBuilder)
        builder._approval_manager = self.approval
        text = "\n".join(frame.blocks[0].text for frame in builder._build_pending_confirmation_frames())
        assert REQUEST in text

    async def test_other_runs_keep_the_plain_reminder(self):
        await self.turn(
            "Tell me the weather in Paris",
            calls(("weather", {"location": "Paris"})),
            says("It is 18 degrees in Paris."),
        )
        assert "Do not go back to an older one" in self.last_text()


if __name__ == "__main__":
    unittest.main()
