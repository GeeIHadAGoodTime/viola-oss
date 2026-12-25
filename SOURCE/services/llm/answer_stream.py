"""Final-answer streaming: what a provider reports while it generates, and what may be spoken.

A streaming provider describes each model call (an "attempt") on the command
stream (``services.llm.stream_bus``) with ``{"answer": {...}}`` events:

- ``{"op": "start", "attempt": id}``
- ``{"op": "item", "attempt": id, "item": item_id, "kind": "message" | "function_call", "phase": phase}``
- ``{"op": "text", "attempt": id, "item": item_id, "text": delta}``
- ``{"op": "end", "attempt": id, "status": "completed" | "incomplete" | "failed", "tool_calls": bool}``

The same events cross the managed cloud forward unchanged (the cloud route
relays them, the desktop republishes them), so every provider path feeds one
speech decision: :class:`FinalAnswerSpeechGate`.

What may be spoken while the model is still writing (design, 2026-10-31):

- Only text that belongs to the final answer. A model response can carry text
  AND a function call; the agent loop never shows or speaks that leading text
  (it is a preamble). On the Responses API a message item says which it is:
  ``phase == "final_answer"`` streams live, ``"commentary"`` is held. Text with
  no phase (other providers) is held too. Held text is spoken only when its
  model call ends with no function call (then it was the answer: the
  "commentary-only" and "no phase" shapes), and dropped otherwise.
- Sentence by sentence. A sentence is released only when it is complete and
  the answer so far still passes every check that could later change the
  answer: JSON/template clean-up, the sensitive-data block, the self-diagnosis
  override (any "error" wording). The first sentence that would trip one of
  them stops live speech for the rest of the turn; the final answer, after
  every guard ran, decides what is still said.
- Without a wait at the end of the budget. A reply over the spoken budget says
  the summary line straight after its last budgeted sentence and is finished;
  nothing still to come can make her pause mid-reply.
- Never twice. :meth:`FinalAnswerSpeechGate.finish` compares what was spoken
  with the final answer and returns only the part not yet said. When a model
  call is abandoned (stream failure, truncation retry) its spoken sentences are
  skipped if the next call repeats them; if it says something else, live speech
  stops and the final answer's unspoken part is used.
"""

from __future__ import annotations

import contextlib
import contextvars
import re
import uuid
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

from core.logging_config import get_logger
from services.llm.stream_bus import get_current_command_stream_id, publish_stream_event

logger = get_logger(__name__)

ANSWER_EVENT_KEY = "answer"
FINAL_ANSWER_PHASE = "final_answer"

# Mirrors voice/synthesis/text_normalizer.py: a spoken reply longer than ten
# sentences or 800 characters (about 45 seconds) stops there and ends with this
# suffix. A reply inside the budget is spoken whole. Live speech keeps the same
# budget and says the suffix the moment it reaches the limit, so a long answer
# never leaves her silent waiting for the model to finish.
MAX_LIVE_SENTENCES = 10
MAX_SPOKEN_CHARS = 800
SUMMARY_SUFFIX = "I'll send the full details in chat."

# Long answers (Jay's request, 1.0.5 build 11): a reply longer than this is shown
# whole on the big card (ui/react-app/src/SmartDisplay.jsx LONG_ANSWER_CARD_CHARS,
# the same number) and spoken as its first sentence, plus the second when the two
# stay within this length, then LONG_ANSWER_LINES. The user can ask to have it
# sent or read out loud (the read_aloud tool lifts the cap for that turn).
# English speech only; other speech languages keep the budget above.
LONG_ANSWER_CHARS = 400
LONG_ANSWER_LINES = (
    "I put the rest on the screen for you. If you want me to send this to you or read it out loud, just let me know."
)
# Tool that asks for this turn's answer to be spoken in full (mcp_servers/core_tools).
READ_ALOUD_TOOL = "read_aloud"
# Quick music actions answered with the soft done tone instead of words when they
# are everything the turn did and all of them succeeded (Jay's suggestion, build 11).
QUICK_MUSIC_TOOLS = frozenset({"playback"})
# The same actions when they come from an existing instant command (bare "pause",
# "next", ...): those never reach the model, so no tool event ever reaches the
# gate. The instant path marks a result that worked with QUICK_MUSIC_ACTION_FLAG
# (intent/pipeline_processors.py try_instant) and every speak site plays the tone
# for it. Only commands of intent/instant_commands_patterns.py whose action the
# playback tool also performs (intent/tools/music_tools.py playback_control_handler):
# pause, resume, skip (next), previous, volume up/down, mute, unmute. A result
# already marked "spoken" is never marked (skip's silent track change). Not
# smart_stop ("stop" ends whatever is running, not only music), not the
# full-screen commands (not a playback action).
QUICK_MUSIC_INSTANT_COMMANDS = frozenset(
    {"pause", "resume", "skip", "previous", "volume_up", "volume_down", "mute", "unmute"}
)
QUICK_MUSIC_ACTION_FLAG = "quick_music_action"


def is_quick_music_action(data: Any) -> bool:
    """A command result marked as a quick music action that worked (done tone, no words)."""
    return isinstance(data, dict) and data.get(QUICK_MUSIC_ACTION_FLAG) is True
_FINISHED_TOOL_STATUSES = frozenset({"ok", "error", "unknown"})


def is_long_answer(text: str | None) -> bool:
    return len((text or "").strip()) > LONG_ANSWER_CHARS


def long_answer_lead(text: str | None) -> list[str]:
    """The first sentence, plus the second when both fit in LONG_ANSWER_CHARS."""
    sentences = all_sentences(text or "")
    lead = sentences[:1]
    if len(sentences) > 1 and len(sentences[0]) + 1 + len(sentences[1]) <= LONG_ANSWER_CHARS:
        lead.append(sentences[1])
    return lead


def closing_confirm_question(text: str | None) -> str:
    """The runtime's confirm-or-cancel question after an answer, or ``""``.

    It needs a spoken reply, so shortening a long answer must not leave it out.
    """
    from intent.approval import confirm_or_cancel_question

    asked = "\n\n%s" % confirm_or_cancel_question("\0").partition("\0")[0]
    answer, lead, rest = (text or "").strip().rpartition(asked)
    return (lead + rest).strip() if answer else ""


def spoken_reply(text: str | None, *, english: bool = True, read_in_full: bool = False) -> str:
    """What Viola says for a finished reply spoken whole (not live)."""
    value = (text or "").strip()
    if read_in_full or not english or not is_long_answer(value):
        return value
    question = closing_confirm_question(value)
    lead = long_answer_lead(value.removesuffix(question))
    return " ".join([*lead, LONG_ANSWER_LINES, *([question] if question else [])])


# Set while a child agent runs inside a turn: its text is never the answer.
_answer_events_muted: contextvars.ContextVar[bool] = contextvars.ContextVar("answer_events_muted", default=False)

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])[\"')\]]*\s+|\n+")
_WORD_RE = re.compile(r"[a-z0-9']+")


# --------------------------------------------------------------------------- #
# Provider side                                                               #
# --------------------------------------------------------------------------- #


@contextlib.contextmanager
def answer_events_muted() -> Iterator[None]:
    """Model calls inside this block publish no answer events (child agents)."""
    token = _answer_events_muted.set(True)
    try:
        yield
    finally:
        _answer_events_muted.reset(token)


def answer_events_are_muted() -> bool:
    return _answer_events_muted.get()


class AnswerAttempt:
    """Publishes one model call's answer events to a command stream."""

    def __init__(self, stream_id: str) -> None:
        self.stream_id = stream_id
        self.attempt_id = uuid.uuid4().hex[:16]
        self.tool_calls = False
        self.ended = False

    @classmethod
    def begin(cls, stream_id: str | None = None) -> AnswerAttempt | None:
        """Start an attempt on ``stream_id`` (default: the current command stream)."""
        sid = stream_id or get_current_command_stream_id()
        if not sid or _answer_events_muted.get():
            return None
        attempt = cls(sid)
        attempt._publish({"op": "start"})
        return attempt

    def item(self, item_id: str | None, *, kind: str, phase: str | None = None) -> None:
        if kind == "function_call":
            self.tool_calls = True
        self._publish({"op": "item", "item": str(item_id or ""), "kind": kind, "phase": phase})

    def text(self, item_id: str | None, text: str) -> None:
        if text:
            self._publish({"op": "text", "item": str(item_id or ""), "text": text})

    def end(self, *, status: str = "completed", tool_calls: bool | None = None) -> None:
        if self.ended:
            return
        self.ended = True
        if tool_calls:
            self.tool_calls = True
        self._publish({"op": "end", "status": status, "tool_calls": self.tool_calls})

    def _publish(self, payload: dict[str, Any]) -> None:
        event = {ANSWER_EVENT_KEY: {**payload, "attempt": self.attempt_id}}
        try:
            publish_stream_event(self.stream_id, event)
        except Exception:  # noqa: BLE001, RUF100 - answer events are best effort
            logger.debug("Answer event publish failed", exc_info=True)


def _field(obj: Any, key: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def observe_openai_responses_event(attempt: AnswerAttempt | None, event: Any) -> None:
    """Map one OpenAI Responses stream event onto ``attempt``."""
    if attempt is None:
        return
    event_type = str(_field(event, "type", "") or "")
    if event_type == "response.output_item.added":
        item = _field(event, "item")
        item_type = str(_field(item, "type", "") or "")
        if item_type == "message":
            phase = _field(item, "phase")
            attempt.item(_field(item, "id"), kind="message", phase=str(phase) if phase else None)
        elif item_type in {"function_call", "custom_tool_call"}:
            attempt.item(_field(item, "id"), kind="function_call")
    elif event_type == "response.output_text.delta":
        attempt.text(_field(event, "item_id"), str(_field(event, "delta", "") or ""))


def observe_anthropic_stream_event(attempt: AnswerAttempt | None, event: Any) -> None:
    """Map one Anthropic Messages stream event onto ``attempt``.

    Anthropic text blocks carry no phase: like any phase-less text they are
    held by the speech gate until the call ends without a tool call.
    """
    if attempt is None:
        return
    event_type = str(_field(event, "type", "") or "")
    if event_type == "content_block_start":
        index = _field(event, "index", 0)
        block = _field(event, "content_block")
        block_type = str(_field(block, "type", "text") or "text")
        if block_type == "text":
            attempt.item("block-%s" % index, kind="message")
        elif block_type in {"tool_use", "server_tool_use"}:
            attempt.item("block-%s" % index, kind="function_call")
    elif event_type == "content_block_delta":
        delta = _field(event, "delta")
        if str(_field(delta, "type", "") or "") == "text_delta":
            text = str(_field(delta, "text", "") or "")
            attempt.text("block-%s" % _field(event, "index", 0), text)
            if text:
                try:
                    from services.llm.stream_bus import publish_text_delta

                    publish_text_delta(text, attempt.stream_id)
                except Exception:  # noqa: BLE001, RUF100 - on-screen tokens are best effort
                    logger.debug("Anthropic token publish failed", exc_info=True)


# --------------------------------------------------------------------------- #
# Speech side                                                                 #
# --------------------------------------------------------------------------- #


def split_sentences(text: str) -> tuple[list[str], str]:
    """Split ``text`` into complete sentences and the unfinished rest."""
    parts = _SENTENCE_SPLIT_RE.split(text or "")
    if len(parts) <= 1:
        return [], text or ""
    done = [p.strip() for p in parts[:-1] if p and p.strip()]
    return done, parts[-1]


def all_sentences(text: str) -> list[str]:
    done, rest = split_sentences(text)
    if rest.strip():
        done.append(rest.strip())
    return done


def _words(text: str) -> list[str]:
    return _WORD_RE.findall((text or "").lower().replace("’", "'"))


def same_sentence(a: str, b: str) -> bool:
    return _words(a) == _words(b)


def hold_reason(text_so_far: str, sentence: str) -> str | None:
    """Why ``sentence`` (the newest part of ``text_so_far``) must not be spoken yet.

    Each check mirrors a guard that can still change the final answer after
    the model finished. ``None`` means nothing would change it.
    """
    stripped = text_so_far.lstrip()
    if stripped[:1] in {"{", "[", "`"}:
        return "structured_text"
    try:
        from intent.response_cleanup import strip_json_template

        if strip_json_template(text_so_far).strip() != text_so_far.strip():
            return "template_cleanup"
    except Exception:  # noqa: BLE001, RUF100 - unknown cleanup result means hold
        return "template_cleanup"
    try:
        from intent import response_quality_gate

        pattern = getattr(response_quality_gate, "_SENSITIVE_SOLICITATION_RE", None)
        if pattern is not None and pattern.search(text_so_far):
            return "sensitive_data_block"
    except Exception:  # noqa: BLE001, RUF100 - unknown safety result means hold
        return "sensitive_data_block"
    # intent/ai_controller.py replaces a failed turn's answer that mentions an
    # "error" with the self-diagnosis explanation.
    if "error" in sentence.lower():
        return "error_wording"
    return None


@dataclass
class _Item:
    phase: str | None = None
    kind: str = "message"
    text: str = ""
    pending: str = ""


@dataclass
class _Attempt:
    items: dict[str, _Item] = field(default_factory=dict)
    order: list[str] = field(default_factory=list)
    tool_calls: bool = False
    spoke_final: bool = False
    ended: bool = False


# Text with no phase may be a preamble before a tool call. It is shown once it is
# longer than a preamble is, and taken back if a tool call follows after all.
_UNPHASED_SHOW_AFTER_CHARS = 120


class FinalAnswerText:
    """The answer text so far, for the screen, from the same answer events.

    Same rule as speech: a tool preamble ("commentary") is never the answer. The
    screen needs no sentence boundary and no guard hold, because the finished
    reply replaces this text when the command returns.
    """

    def __init__(self) -> None:
        self._attempts: dict[str, _Attempt] = {}
        self.text = ""

    def feed(self, event: dict[str, Any] | None) -> bool:
        """Consume one stream-bus event; True when :attr:`text` changed."""
        payload = event.get(ANSWER_EVENT_KEY) if isinstance(event, dict) else None
        if not isinstance(payload, dict):
            return False
        op = payload.get("op")
        attempt_id = str(payload.get("attempt") or "")
        if op == "start":
            self._attempts[attempt_id] = _Attempt()
            return False
        attempt = self._attempts.get(attempt_id)
        if attempt is None:
            return False
        before = self.text
        if op == "item":
            kind = str(payload.get("kind") or "message")
            if kind == "function_call":
                attempt.tool_calls = True
            attempt.items[str(payload.get("item") or "")] = _Item(phase=payload.get("phase"), kind=kind)
        elif op == "text":
            item = attempt.items.setdefault(str(payload.get("item") or ""), _Item(phase=None))
            item.text += str(payload.get("text") or "")
        elif op == "end":
            attempt.ended = True
            attempt.tool_calls = attempt.tool_calls or str(payload.get("tool_calls")).lower() == "true"
            if str(payload.get("status") or "completed") != "completed":
                return False
        self._refresh(attempt)
        return self.text != before

    def _refresh(self, attempt: _Attempt) -> None:
        if attempt.tool_calls:
            self.text = ""
            return
        final = "".join(item.text for item in attempt.items.values() if item.phase == FINAL_ANSWER_PHASE)
        held = "".join(
            item.text for item in attempt.items.values() if item.kind == "message" and item.phase != FINAL_ANSWER_PHASE
        )
        if final:
            text = final
        elif attempt.ended or len(held) > _UNPHASED_SHOW_AFTER_CHARS:
            text = held
        else:
            text = ""
        # A structured reply is cleaned up before it is shown.
        if text.lstrip()[:1] not in {"{", "[", "`"}:
            self.text = text


class FinalAnswerSpeechGate:
    """Turns answer events into sentences that are safe to speak now.

    Not thread-safe; feed it from one thread (the speech sink hops to its loop).
    """

    def __init__(
        self,
        *,
        live: bool = True,
        reason: str | None = None,
        summary_suffix: str | None = SUMMARY_SUFFIX,
        long_answer_lines: str | None = None,
    ) -> None:
        self._summary_suffix = summary_suffix
        # Set: the long-answer rule (LONG_ANSWER_CHARS) instead of the budget.
        self._long_answer_lines = long_answer_lines
        self._held: list[str] = []
        self._tools: list[tuple[str, str]] = []
        self._suffix_said = False
        self._attempts: dict[str, _Attempt] = {}
        self._spoken: list[str] = []
        self._replay: list[str] = []
        self._live = live
        self.stop_reason: str | None = None if live else (reason or "disabled")
        self._final_text_so_far = ""
        self._closed = False

    # -- state ------------------------------------------------------------
    @property
    def spoken(self) -> list[str]:
        return list(self._spoken)

    @property
    def spoken_text(self) -> str:
        return " ".join(self._spoken)

    @property
    def live(self) -> bool:
        return self._live and not self._closed

    @property
    def read_in_full(self) -> bool:
        """The model called read_aloud this turn: say the whole answer."""
        return any(name == READ_ALOUD_TOOL and status == "ok" for name, status in self._tools)

    @property
    def done_tone(self) -> bool:
        """Every tool this turn was a quick music action and every one succeeded."""
        return bool(self._tools) and all(
            name in QUICK_MUSIC_TOOLS and status == "ok" for name, status in self._tools
        )

    @property
    def heard_text(self) -> str:
        """Final-answer text received so far (spoken or about to be)."""
        return self._final_text_so_far

    def stop_live(self, reason: str) -> None:
        if self._live:
            self._live = False
            self.stop_reason = reason
            logger.info("Streamed speech stopped early (%s); the final answer decides the rest", reason)

    # -- events -----------------------------------------------------------
    def feed(self, event: dict[str, Any] | None) -> list[str]:
        """Consume one stream-bus event; return sentences to speak now."""
        if self._closed or not isinstance(event, dict):
            return []
        tool = event.get("tool")
        if isinstance(tool, dict):
            status = str(tool.get("status") or "")
            if status in _FINISHED_TOOL_STATUSES:
                # Bare names; an MCP-qualified one (mcp__core__playback) ends in it.
                name = str(tool.get("tool_name") or tool.get("name") or "").rsplit("__", 1)[-1]
                self._tools.append((name, status))
            return []
        payload = event.get(ANSWER_EVENT_KEY)
        if not isinstance(payload, dict):
            return []
        op = payload.get("op")
        attempt_id = str(payload.get("attempt") or "")
        if op == "start":
            for other_id, other in self._attempts.items():
                if not other.ended and other_id != attempt_id:
                    self._abandon(other)
            self._attempts[attempt_id] = _Attempt()
            return []
        attempt = self._attempts.get(attempt_id)
        if attempt is None or attempt.ended:
            return []
        if op == "item":
            item_id = str(payload.get("item") or "")
            kind = str(payload.get("kind") or "message")
            if kind == "function_call":
                attempt.tool_calls = True
                if attempt.spoke_final:
                    logger.info("A function call followed final-answer text in one model call")
            if item_id not in attempt.items:
                attempt.order.append(item_id)
            attempt.items[item_id] = _Item(phase=payload.get("phase"), kind=kind)
            return []
        if op == "text":
            item_id = str(payload.get("item") or "")
            item = attempt.items.get(item_id)
            if item is None:
                item = _Item(phase=None)
                attempt.items[item_id] = item
                attempt.order.append(item_id)
            text = str(payload.get("text") or "")
            item.text += text
            if item.phase == FINAL_ANSWER_PHASE and not attempt.tool_calls:
                attempt.spoke_final = True
                return self._take(item, text, final=False)
            return []
        if op == "end":
            attempt.ended = True
            if str(payload.get("tool_calls")).lower() == "true" or payload.get("tool_calls") is True:
                attempt.tool_calls = True
            status = str(payload.get("status") or "completed")
            if status != "completed":
                self._abandon(attempt)
                return []
            if attempt.tool_calls:
                return []
            out: list[str] = []
            if attempt.spoke_final:
                for item_id in attempt.order:
                    item = attempt.items[item_id]
                    if item.phase == FINAL_ANSWER_PHASE:
                        out.extend(self._take(item, "", final=True))
                return out + self._release_held()
            # No final-answer text: the held text (commentary-only or no
            # phase) was the answer.
            for item_id in attempt.order:
                item = attempt.items[item_id]
                if item.kind == "message" and item.text:
                    out.extend(self._take(item, item.text, final=True))
            return out + self._release_held()
        return []

    def _abandon(self, attempt: _Attempt) -> None:
        attempt.ended = True
        if attempt.spoke_final and self._spoken:
            # The next model call may say the same thing again: skip it then.
            self._replay = list(self._spoken)
            self._final_text_so_far = self.spoken_text

    def _take(self, item: _Item, text: str, *, final: bool) -> list[str]:
        item.pending += text
        sentences, rest = split_sentences(item.pending)
        if final and rest.strip():
            sentences.append(rest.strip())
            rest = ""
        item.pending = rest
        out: list[str] = []
        for sentence in sentences:
            if self._long_answer_lines is not None:
                out.extend(self._offer_long_rule(sentence))
                continue
            if self._offer(sentence):
                out.append(sentence)
            elif self.stop_reason == "long_answer" and not self._suffix_said:
                self._suffix_said = True
                if self._spoken and self._summary_suffix:
                    out.append(self._summary_suffix)
        return out

    def _offer_long_rule(self, sentence: str) -> list[str]:
        """The long-answer rule, live: what to say now for ``sentence``.

        The first sentence is said at once; the second too when both fit in
        LONG_ANSWER_CHARS. Later sentences wait: once the answer passes
        LONG_ANSWER_CHARS it is long, they are dropped and LONG_ANSWER_LINES is
        said; if the answer ends short they are said then (``_release_held``).
        """
        if not self._replay_allows(sentence) or not self._live:
            return []
        if self.done_tone:
            self.stop_live("done_tone")
            return []
        whole = " ".join([self._final_text_so_far, *self._held, sentence]).strip()
        reason = hold_reason(whole, sentence)
        if reason is not None:
            self.stop_live(reason)
            return []
        if self.read_in_full:
            self._accept(sentence)
            return [sentence]
        if is_long_answer(whole):
            out: list[str] = []
            if not self._spoken:
                self._accept(sentence)
                out.append(sentence)
            self._held = []
            self.stop_live("long_answer")
            self._suffix_said = True
            out.append(self._long_answer_lines or "")
            return [text for text in out if text]
        if not self._spoken or (len(self._spoken) == 1 and not self._held):
            self._accept(sentence)
            return [sentence]
        self._held.append(sentence)
        return []

    def _accept(self, sentence: str) -> None:
        self._final_text_so_far = (self._final_text_so_far + " " + sentence).strip()
        self._spoken.append(sentence)

    def _release_held(self) -> list[str]:
        """The answer ended short: say the sentences that were waiting."""
        held, self._held = self._held, []
        if not self._live:
            return []
        for sentence in held:
            self._accept(sentence)
        return held

    def _replay_allows(self, sentence: str) -> bool:
        if self._replay:
            expected = self._replay[0]
            if same_sentence(sentence, expected):
                self._replay.pop(0)
                return False
            self._replay = []
            self.stop_live("diverged_after_retry")
            return False
        return True

    def _offer(self, sentence: str) -> bool:
        if self._replay:
            expected = self._replay[0]
            if same_sentence(sentence, expected):
                self._replay.pop(0)
                return False
            self._replay = []
            self.stop_live("diverged_after_retry")
            return False
        if not self._live:
            return False
        if self.done_tone:
            self.stop_live("done_tone")
            return False
        candidate = (self._final_text_so_far + " " + sentence).strip()
        reason = hold_reason(candidate, sentence)
        if reason is not None:
            self.stop_live(reason)
            return False
        spoken_chars = sum(len(s) + 1 for s in self._spoken)
        if self.read_in_full:
            pass  # the user asked to hear all of it
        elif len(self._spoken) >= MAX_LIVE_SENTENCES or spoken_chars + len(sentence) > MAX_SPOKEN_CHARS:
            self.stop_live("long_answer")
            return False
        self._final_text_so_far = candidate
        self._spoken.append(sentence)
        return True

    # -- end of turn ------------------------------------------------------
    def finish(self, final_message: str | None, *, already_spoken: bool = False) -> str:
        """Close the gate; return the part of ``final_message`` still to be said.

        With nothing spoken live this is ``final_message`` itself (the caller
        speaks it as before). Otherwise it is what the final answer says after
        the sentences already spoken, under the same length cap a whole reply
        gets, and never a sentence twice.
        """
        self._closed = True
        final = (final_message or "").strip()
        if already_spoken:
            return ""
        if not self._spoken:
            return final
        final_sentences = all_sentences(final)
        matched = 0
        while (
            matched < len(self._spoken)
            and matched < len(final_sentences)
            and same_sentence(self._spoken[matched], final_sentences[matched])
        ):
            matched += 1
        if matched < len(self._spoken):
            logger.warning(
                "Streamed speech differs from the final answer after %d of %d spoken sentence(s); "
                "saying only the final answer's unspoken part",
                matched,
                len(self._spoken),
            )
        rest = final_sentences[matched:]
        question = closing_confirm_question(final)
        asked = [question] if question else []
        if self._long_answer_lines is not None:
            if self.read_in_full or not is_long_answer(final):
                return " ".join(rest)
            if self._suffix_said:
                return question
            lead = long_answer_lead(final.removesuffix(question))[matched:]
            return " ".join([*lead, self._long_answer_lines, *asked])
        oversized = not self.read_in_full and (
            len(final_sentences) > MAX_LIVE_SENTENCES or len(final) > MAX_SPOKEN_CHARS
        )
        if not oversized:
            return " ".join(rest)
        if self._suffix_said:
            return question
        budget = max(0, MAX_LIVE_SENTENCES - len(self._spoken))
        if question:
            rest = rest[: max(0, len(rest) - len(all_sentences(question)))]
        kept = rest[:budget]
        ending = [self._summary_suffix] if self._summary_suffix else []
        return " ".join([*(kept + ending if kept or rest else []), *asked])


__all__ = [
    "ANSWER_EVENT_KEY",
    "AnswerAttempt",
    "FinalAnswerSpeechGate",
    "FinalAnswerText",
    "LONG_ANSWER_CHARS",
    "LONG_ANSWER_LINES",
    "QUICK_MUSIC_ACTION_FLAG",
    "QUICK_MUSIC_INSTANT_COMMANDS",
    "QUICK_MUSIC_TOOLS",
    "READ_ALOUD_TOOL",
    "all_sentences",
    "answer_events_are_muted",
    "answer_events_muted",
    "closing_confirm_question",
    "hold_reason",
    "is_long_answer",
    "is_quick_music_action",
    "long_answer_lead",
    "observe_anthropic_stream_event",
    "observe_openai_responses_event",
    "same_sentence",
    "split_sentences",
    "spoken_reply",
]
