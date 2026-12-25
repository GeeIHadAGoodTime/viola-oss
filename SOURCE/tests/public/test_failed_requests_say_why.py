"""A failed request carries its real reason to the model and to the user.

A shopping helper that explained what went wrong ("out of stock") was reported
to Viola as "Subtask failed: Task incomplete", and a dead AI service as
"I couldn't complete that". Nothing here reaches a model or the network.
"""

from __future__ import annotations

import logging
import unittest
from unittest.mock import patch

from tests.public import test_requests_with_a_waiting_confirmation as harness

setUpModule = harness.setUpModule

WHY = "The store says the blue mug is out of stock at the Ostbrook shop. The red one is in stock."


class FailedRequestTests(harness.ScriptedModelCase):
    async def helper_result(self, **child):
        from intent.task_checkpoint import TaskCheckpoint
        from intent.tool_types import AgentResult

        await self.turn("Hello", harness.says("Hi."))  # an executor with a live provider
        finished = AgentResult(ok=False, iterations_used=4, tools_called=[], **child)

        async def run(_child, *_args, **_kwargs):
            return finished

        checkpoint = TaskCheckpoint(task_id="shop", task_description="Order a blue mug")
        with patch.object(harness.agent_executor_module.AgentExecutor, "run", run):
            return await self.executor._run_child_agent("Order a blue mug", 0, "summary", checkpoint)

    async def test_helper_explanation_reaches_the_model(self):
        with self.assertLogs(level=logging.DEBUG) as logs:
            result = await self.helper_result(
                answer=WHY,
                error="Task incomplete",
                params={"outcome_diagnostic": {"reason": "item_out_of_stock"}},
            )
        assert result.ok is False
        assert WHY in result.to_llm_text() and "item_out_of_stock" in result.to_llm_text()
        # The error field is logged; the helper's words can hold private details.
        assert "Ostbrook" not in result.error
        assert "Ostbrook" not in "\n".join(logs.output)
        # The background-helper path raises instead, and must keep the words too.
        with self.assertRaises(RuntimeError) as failed:
            harness.agent_executor_module._child_answer_text(result)
        assert WHY in failed.exception.report and "Ostbrook" not in str(failed.exception)

    async def test_helper_without_an_explanation_keeps_the_plain_error(self):
        sentinel = harness.agent_executor_module._AGENT_FINAL_ANSWER_FALLBACK_SENTINEL
        result = await self.helper_result(answer=sentinel, error="LLM call failed")
        assert "LLM call failed" in result.error
        assert sentinel not in result.to_llm_text()

    async def test_a_dead_ai_service_is_named(self):
        result = await self.turn("Order a blue mug", PermissionError("Error code: 401 - invalid api key"))
        assert result.ok is False
        assert "rejected the configured key" in result.answer


if __name__ == "__main__":
    unittest.main()
