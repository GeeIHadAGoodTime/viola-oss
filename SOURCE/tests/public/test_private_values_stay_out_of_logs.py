"""A saved address, a contact or a message never reaches the main log or a crash report.

1.0.5 build 12: "pizza near Ostbrook Vermo..." was in viola-qt.log because the
step line cut each argument before the log's mask ran. Each earlier fix tested
the one wording that had leaked, so these cases vary the wording.
"""

from __future__ import annotations

import ast
import asyncio
import io
import json
import logging
import re
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from diagnostics import diagnostic_dispatch
from intent import sensitive_values
from intent.agent_middleware import StepLoggerMiddleware
from intent.log_redaction import argument_names_for_log, redact_card_data, redact_pii

SOURCE = Path(__file__).resolve().parents[2]
STREET, CITY, ZIP = "4812 Quillmoor Drift", "Ostbrook", "05999"
PIECES = ("4812", "Quillm", "Ostbr", "05999")
STEPS = [
    ("web_search", {"query": "pizza restaurants near Ostbrook Vermont 05999", "category": "maps"}),
    ("web_search", {"query": "florist near Ostbrook VT"}),
    ("weather", {"location": "Ostbrook"}),
    ("browser_navigate", {"url": "https://maps.example/search?q=pizza+near+Ostbrook%2C%20VT"}),
    ("save_delivery_address", {"street": STREET, "city": CITY, "state": "VT", "zip_code": ZIP}),
    ("send_message", {"recipient": "Zebulon Quarrie", "message": "door code is 7741"}),
    ("remember", {"text": "my daughter Isolde is allergic to penicillin"}),
]
SAID = [
    "order a pizza to 4812 Quillmoor Drift, Ostbrook, Vermont 05999 please",
    "is there a florist in Ostbrook, Vermont that is open late tonight",
    "is there a florist in Ostbrook, VT that is open late tonight",
    "find https://maps.example/?q=4812+Quillmoor+Drift%2C%20Ostbrook%2C%20VT%2005999",
    "what is the forecast for Ostbrook 05999 this weekend",
]


class _Held(unittest.TestCase):
    states = ("Vermont", "VT")

    def hold(self, state: str) -> None:
        sensitive_values._reset_for_tests()
        self.addCleanup(sensitive_values._reset_for_tests)
        address = {"street": STREET, "city": CITY, "state": state, "zip": ZIP}
        sensitive_values.register_address("u-test", address, scrub=False)


class StepLineTests(_Held):
    def _line(self, tool: str, args: dict, result: str) -> str:
        executor = SimpleNamespace(_emit_step_jsonl=lambda *a, **k: None, _last_usage=None)
        checkpoint = SimpleNamespace(step_index=1, llm_messages=[], llm_continuity={})
        step_logger = StepLoggerMiddleware(executor, SimpleNamespace(add_step=lambda record: None), checkpoint)
        context = SimpleNamespace(
            iteration=1,
            llm_reasoning="",
            last_page_url="",
            tool_use_id="t",
            model_messages_snapshot=None,
            llm_continuity={},
            is_terminal=False,
        )
        outcome = SimpleNamespace(ok=True, unverified=False, data=None, error=None)

        async def run() -> None:
            await step_logger.process(context, tool, outcome, args, None, result, 12)
            await step_logger.drain_background_tasks()

        with (
            self.assertLogs("viola.intent.agent_middleware", "INFO") as captured,
            mock.patch("intent.task_checkpoint.append_step"),
        ):
            asyncio.run(run())
        lines = [record.getMessage() for record in captured.records if "Agent step 1" in record.getMessage()]
        self.assertEqual(len(lines), 1, captured.output)
        return lines[0]

    def test_no_argument_or_result_value_is_printed(self) -> None:
        for state in self.states:
            self.hold(state)
            for tool, args in STEPS:
                with self.subTest(state=state, tool=tool, args=args):
                    line = self._line(tool, args, "Found it: " + " ".join(map(str, args.values())))
                    for value in args.values():
                        for word in str(value).split():
                            self.assertNotIn(" %s" % word, line.replace(tool, ""))
                    for piece in (*PIECES, "Zebulon", "7741", "Isolde", "penic"):
                        self.assertNotIn(piece, line)
                    self.assertIn(tool, line)
                    self.assertIn("-> ok [12ms]", line)
                    for name in args:
                        self.assertIn("%s=" % name, line)

    def test_argument_names_never_show_a_value(self) -> None:
        self.assertEqual(argument_names_for_log({"to": "Zebulon", "body": "hi"}), "to=, body=")
        self.assertEqual(argument_names_for_log("Zebulon"), "...")
        self.assertEqual(argument_names_for_log(None), "")


class ShortenedTextTests(_Held):
    def test_text_cut_at_any_length_holds_no_piece_of_the_address(self) -> None:
        for state in self.states:
            self.hold(state)
            for text in SAID:
                for limit in range(1, len(text) + 1):
                    shown = sensitive_values.clip_for_log(text, limit)
                    for piece in PIECES:
                        self.assertNotIn(piece, shown, (state, limit, shown))

    def test_ordinary_text_is_only_shortened(self) -> None:
        self.hold("VT")
        self.assertEqual(sensitive_values.clip_for_log("weather in Ostbrook today", 19), "weather in Ostbrook")
        self.assertIn("IN or ME or vt", sensitive_values.mask("Ostbrook: IN or ME or vt"))

    def test_the_formatted_log_line_is_clean_end_to_end(self) -> None:
        self.hold("Vermont")
        stream = io.StringIO()
        handler = logging.StreamHandler(stream)
        sensitive_values.install_filter(handler)
        log = logging.getLogger("viola.test.private_values")
        log.addHandler(handler)
        log.propagate = False
        self.addCleanup(log.removeHandler, handler)
        for text in SAID:
            for limit in (30, 50, 80, 100):
                log.warning("Streaming LLM returned empty answer for: %s", sensitive_values.clip_for_log(text, limit))
        for piece in PIECES:
            self.assertNotIn(piece, stream.getvalue())

    def test_log_calls_do_not_cut_what_the_user_said_before_the_mask(self) -> None:
        """``logger.info("... %s", text[:50])`` is how this leak came back; ``clip_for_log(text, 50)`` is the fix."""
        spoken = {"text", "task", "message", "question", "query", "command", "transcript", "answer", "user_text"}
        levels = {"debug", "info", "warning", "error", "exception", "critical"}
        found = []
        for folder in ("intent", "core", "skills", "services", "ui", "voice", "mcp_servers"):
            for path in (SOURCE / folder).rglob("*.py"):
                for call in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                    if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)):
                        continue
                    if call.func.attr not in levels or "log" not in ast.unparse(call.func.value).lower():
                        continue
                    for node in (inner for arg in call.args for inner in ast.walk(arg)):
                        if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Slice):
                            name = ast.unparse(node.value).rsplit(".", 1)[-1]
                            if name in spoken:
                                found.append("%s:%d" % (path.relative_to(SOURCE).as_posix(), node.lineno))
        self.assertEqual(found, [])


class CrashReportTests(unittest.TestCase):
    MESSAGES = (
        "No contact named Zebulon Quarrie",
        "cannot parse 9 Varrowmere Wynd, Ostbrook",
        "https://x.example/s?q=pizza+near+Ostbrook",
    )

    def _sent(self, dispatch, *, armed: bool) -> list[dict]:
        sent: list[dict] = []
        # The real relay is not in the public source.
        relay = SimpleNamespace(can_relay=lambda: True, relay_diagnostic=lambda p: sent.append(p) or True)
        consent = "diagnostics.diagnostic_dispatch.diagnostic_consent."
        with (
            mock.patch(consent + "is_baseline_opted_out", return_value=False),
            mock.patch(consent + "is_crash_baseline_armed", return_value=armed),
            mock.patch(consent + "may_attach_identifiable_extra", return_value=False),
            mock.patch(
                "diagnostics.diagnostic_dispatch.diagnostic_spool.enqueue", side_effect=lambda p: sent.append(p)
            ),
            mock.patch("diagnostics.diagnostic_dispatch._flush_spool_locked", return_value=0),
            mock.patch.dict(sys.modules, {"diagnostics.diagnostic_relay": relay}),
        ):
            dispatch()
        return sent

    def test_no_message_text_is_queued_or_sent(self) -> None:
        for armed in (True, False):
            for message in self.MESSAGES:
                try:
                    raise ValueError(message)
                except ValueError as exc:
                    error = exc
                for dispatch in (
                    lambda error=error: diagnostic_dispatch.dispatch_crash_diagnostic(error),
                    lambda message=message: diagnostic_dispatch.dispatch_browser_crash_diagnostic(
                        error_type="ValueError", error_value=message
                    ),
                ):
                    (payload,) = self._sent(dispatch, armed=armed)
                    self.assertNotIn("error_value", payload)
                    self.assertEqual(payload["error_type"], "ValueError")
                    for piece in ("Zebulon", "Varrowmere", "Ostbrook"):
                        self.assertNotIn(piece, repr(payload))

    def test_a_report_queued_by_an_older_build_loses_its_message(self) -> None:
        old = {"report_kind": "crash", "error_type": "ValueError", "error_value": self.MESSAGES[0]}
        (payload,) = self._sent(
            lambda: diagnostic_dispatch._relay(old, allow_identifiable=False, app_state=None), armed=True
        )
        self.assertNotIn("Zebulon", repr(payload))

    def test_a_native_crash_keeps_its_fixed_label(self) -> None:
        label = "Windows fatal exception: access violation"
        (payload,) = self._sent(
            lambda: diagnostic_dispatch.dispatch_native_crash_diagnostic(error_type="NativeCrash", error_value=label),
            armed=True,
        )
        self.assertEqual(payload["error_value"], label)


# How text sits around a value, and how a log writes that text out. Final 1.0.5
# candidate: "\\u201cMarrowgate, Idaho" reached the step log because the "c" that
# ends the written-out quote was read as part of the town's name.
AROUND = ["see {} now", "ship to:\n{}\nthanks", "a\t{}", "in \u201c{}\u201d", "at\u00a0{}", "home\u2014{}", "?q=a%20{}"]
WRITTEN = {
    "plain": str,
    "json": lambda text: json.dumps({"said": text}),
    "json in json": lambda text: json.dumps({"result": json.dumps({"said": text})}),
    "repr": repr,
    "ascii": ascii,
}


class WrittenOutTextTests(_Held):
    def test_address_pieces_after_a_written_out_character(self) -> None:
        self.hold("Vermont")
        said = [STREET, "Quillmoor Drift", "4812", "05999", "Ostbrook, Vermont", "Ostbrook, VT"]
        said.append("4812 Quillmoor Drift\nOstbrook, Vermont 05999")
        for piece in said:
            for around in AROUND:
                for name, written in WRITTEN.items():
                    with self.subTest(piece=piece, around=around, written=name):
                        line = sensitive_values.mask_json_line(written(around.format(piece)))
                        self.assertEqual([p for p in PIECES if p in line], [], line)

    def test_a_town_alone_stays_readable(self) -> None:
        self.hold("Vermont")
        self.assertIn("Ostbrook", sensitive_values.mask(json.dumps("rain in \u201cOstbrook\u201d")))

    def test_numbers_that_identify_someone(self) -> None:
        values = ["4242 4242 4242 4242", "4242424242424242", "378282246310005", "123-45-6789", "208-555-0147"]
        values += ["(208) 555-0147", "+12085550147"]
        for value in values:
            digits = re.sub(r"\D", "", value)[-10:]
            for around in AROUND:
                for name, written in WRITTEN.items():
                    with self.subTest(value=value, around=around, written=name):
                        line = str(redact_pii(redact_card_data({"tool_result": written(around.format(value))})))
                        self.assertNotIn(digits, re.sub(r"[ ()+.-]", "", line), line)


class LateFileTests(unittest.TestCase):
    """An address learned while a task file is still on its way to disk."""

    def test_the_file_is_cleaned_after_it_lands(self) -> None:
        from intent import agent_executor

        sensitive_values._reset_for_tests()
        self.addCleanup(sensitive_values._reset_for_tests)
        with tempfile.TemporaryDirectory() as folder:
            log = Path(folder) / "agent_tasks" / "task.json"
            log.parent.mkdir()

            def write() -> None:
                text = sensitive_values.mask("deliver to 4812 Quillmoor Drift")
                # The address check ends here, and its own clean-up finds no file yet.
                address = {"street": STREET, "city": CITY, "state": "VT", "zip": ZIP}
                sensitive_values.register_address("u-test", address)
                self.assertTrue(sensitive_values.wait_for_scrub())
                log.write_text(json.dumps({"user_text": text}), encoding="utf-8")

            with mock.patch.object(sensitive_values, "_default_roots", return_value=[Path(folder)]):
                agent_executor._guarded_task_log_io(write)
                self.assertTrue(sensitive_values.wait_for_scrub())
            written = log.read_text(encoding="utf-8")
        for piece in ("4812", "Quillmoor"):
            self.assertNotIn(piece, written)
        self.assertIn("user_text", written)


if __name__ == "__main__":
    unittest.main()
