"""Scheduler service — persistent cron-based automation with sub-agent execution.

Runs an asyncio background loop that checks for due schedules every 30 seconds.
When a schedule fires, it spawns a sub-agent to execute the action through the
normal intent pipeline.

Circuit breaker logic prevents runaway API calls when the LLM is down:
- Schedules auto-disable after 3 consecutive failures
- Per-schedule error backoff (5 minutes after error/timeout)
- Global LLM health check skips LLM-dependent schedules when primary model is down

No Qt dependency — pure asyncio. Thread-safe singleton via :func:`get_scheduler_service`.
"""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import dataclasses
import inspect
import re
import threading
import time
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from croniter import croniter

from core.constants import TIMEOUT_5_MINUTES
from core.exceptions import ErrorContext, ServiceError
from core.logging_config import get_logger
from core.user_context import user_scope
from services.scheduler.actions import decode_tool_action
from services.scheduler.store import (
    MAX_ENABLED_SCHEDULES,
    Schedule,
    ScheduleStore,
    get_schedule_store,
)
from services.user_timezone import active_timezone_name

logger = get_logger(__name__)

_SERVICE_LOCK = threading.Lock()
_SERVICE_SINGLETON: SchedulerService | None = None

_CHECK_INTERVAL = 30  # seconds between due-schedule checks
# A sleep that ends at a due time is made this much longer. asyncio may run a
# timer up to one clock tick early (on Windows the tick is 15.6 ms), and a wake
# that lands just before the due instant finds nothing due (build 12: a
# schedule fired 30.0 s late on an idle PC).
_DUE_WAKE_MARGIN_S = 0.05
_MAX_CONCURRENT_SUBAGENTS = 3
_SUBAGENT_TIMEOUT = 60.0  # seconds per sub-agent execution
_SHUTDOWN_GRACE_PERIOD = 5.0  # seconds to wait for in-flight sub-agents
# A reminder (or a scheduled command's reply) is said only when the voice is
# free. The engine says one thing at a time, so during a long reading the call
# waits for the reading to end; waiting past _SUBAGENT_TIMEOUT cancelled the
# whole action and the notification was never shown (live: a reminder fired in
# the middle of a 214 s reading and was lost). 15 s rides out a normal spoken
# reply; with _DELIVERY_RESERVE_S kept for the notification (the toast runner's
# own limit is 10 s) about 30 s are still left for words that did start.
_SPEECH_WAIT_S = 15.0
_DELIVERY_RESERVE_S = 12.0
_ERROR_BACKOFF_SECONDS = TIMEOUT_5_MINUTES  # 300s backoff after error/timeout
# A one-shot action (a reminder, alarm or timer set for a moment) that could not
# run for more than a day is skipped and recorded instead of firing late: an
# alarm for 7 am going off the next afternoon, or a "remind me at 5" days later,
# is wrong, not helpful. 24 hours still covers a PC that was off overnight or a
# server restart, where firing a few hours late is better than never. Recurring
# actions keep their policy: fire once when due, no catch-up burst.
ONE_SHOT_STALE_AFTER_SECONDS = 24 * 60 * 60
ONE_SHOT_STALE_ERROR = "Skipped: it was more than 24 hours late when Viola could run it."
# A one-time reminder that has fired is deleted this many days after it fired
# (Jay, 2026-11-12). Never a recurring one, one still pending, one switched off
# before it fired, or one skipped because it was too late (it never fired).
FIRED_REMINDER_RETENTION_DAYS = 30
_FIRED_REMINDER_SWEEP_SECONDS = 60 * 60


def _parse_due_time(value: Any) -> datetime | None:
    """A schedule's ``next_run_at`` as an aware UTC datetime, or None."""
    if not value:
        return None
    try:
        due = datetime.fromisoformat(str(value))
    except (TypeError, ValueError):
        return None
    if due.tzinfo is None:
        due = due.replace(tzinfo=UTC)
    return due


MIN_SCHEDULE_INTERVAL_SECONDS = TIMEOUT_5_MINUTES
_CRON_FREQUENCY_SAMPLE_COUNT = 64
_DANGEROUS_FREQUENCY_PATTERNS = frozenset(
    {
        "* * * * *",
    }
)

# Actions that match these patterns are instant commands — they do NOT
# need LLM processing and can fire even when the LLM is unhealthy.
_INSTANT_COMMAND_PATTERNS = re.compile(
    r"^("
    r"stop|pause|resume|play|skip|next|previous|mute|unmute"
    r"|volume\s+(up|down|\d+)"
    r"|what('?s| is) playing"
    r"|show (queue|playlist)"
    r"|shuffle|repeat"
    r")\s*$",
    re.IGNORECASE,
)

# Tools that should NOT run unattended via scheduled sub-agents.
# These are destructive or interactive tools that require human presence.
_SUBAGENT_DENY_LIST = frozenset(
    {
        "file_write",
        "run_command",
        "send_email",
        "computer",
        "self_manage",
    }
)
_SCHEDULED_ACTION_SAFETY_PREFIX = "SAFETY: scheduled actions cannot run unattended tool"
_SCHEDULED_ACTION_DENIED_TOOLS: contextvars.ContextVar[frozenset[str] | None] = contextvars.ContextVar(
    "scheduled_action_denied_tools",
    default=None,
)


_SCHEDULED_RUN_ID: contextvars.ContextVar[int | None] = contextvars.ContextVar(
    "scheduled_run_id",
    default=None,
)
# A fired scheduled command runs in the user's own conversation, so the model
# sees the user's recent requests. In one live run it re-created five schedules
# and five timed reminders from them, which fired again two minutes later: a
# loop nobody was there to stop. A scheduled run may still list and delete
# schedules and send a notification now; it may not add or change future runs.
SCHEDULED_RUN_REFUSAL = (
    "Nothing new was scheduled: this command is already running from a schedule. "
    "Do what it asks now and give the answer."
)


def current_scheduled_action_denied_tools() -> frozenset[str]:
    """Return tools blocked for the currently running scheduled action."""

    return _SCHEDULED_ACTION_DENIED_TOOLS.get() or frozenset()


def scheduled_run_refusal(what: str) -> str | None:
    """Inside a fired scheduled command, refuse writing a schedule row for a later run.

    Called by the tool handlers at the point where they would write the row
    (``notify`` with a later time, ``schedule`` create/update), never on the shape
    of the request: a notification sent now writes no row and is not refused.
    ``what`` names the tool and its action for the log line. Returns the text the
    model is told, or ``None`` when the write may go ahead (outside a scheduled
    run). Rows written by code without the model (calendar reminders, timers,
    alarms) do not pass through here.
    """

    if _SCHEDULED_ACTION_DENIED_TOOLS.get() is None:
        return None
    logger.warning(
        "Scheduled run %s: refused %s (a scheduled command does not schedule more)", _SCHEDULED_RUN_ID.get(), what
    )
    return SCHEDULED_RUN_REFUSAL


# The in-process tool server runs each tool in a task created when the hub was
# built, so it never sees this module's ContextVars as the calling turn set them.
# The hub sends the caller's state along with the call under this key
# (mcp_hub/client_hub.py), and the server binds it for the call
# (mcp_servers/core_tools/server.py).
SCHEDULED_RUN_META_KEY = "viola_scheduled_run"


def scheduled_run_call_meta() -> dict[str, Any] | None:
    """The calling turn's scheduled-run marker for a tool call, or None outside a run."""

    if _SCHEDULED_ACTION_DENIED_TOOLS.get() is None:
        return None
    return {"schedule_id": _SCHEDULED_RUN_ID.get()}


@contextlib.contextmanager
def scheduled_run_from_call_meta(marker: Any):
    """Bind the caller's scheduled-run state (from ``scheduled_run_call_meta``) for one tool call.

    No marker means the caller is not a scheduled run, and that is bound too, so
    whatever the server's own task happened to capture never decides.
    """

    if isinstance(marker, dict):
        raw = marker.get("schedule_id")
        schedule_id = raw if isinstance(raw, int) and not isinstance(raw, bool) else None
        with _scheduled_action_tool_guard(schedule_id):
            yield
        return
    token = _SCHEDULED_ACTION_DENIED_TOOLS.set(None)
    run_token = _SCHEDULED_RUN_ID.set(None)
    try:
        yield
    finally:
        _SCHEDULED_RUN_ID.reset(run_token)
        _SCHEDULED_ACTION_DENIED_TOOLS.reset(token)


@contextlib.contextmanager
def _scheduled_action_tool_guard(schedule_id: int | None = None):
    token = _SCHEDULED_ACTION_DENIED_TOOLS.set(_SUBAGENT_DENY_LIST)
    run_token = _SCHEDULED_RUN_ID.set(schedule_id)
    try:
        yield
    finally:
        _SCHEDULED_RUN_ID.reset(run_token)
        _SCHEDULED_ACTION_DENIED_TOOLS.reset(token)


# How long a stopped run may take to unwind before the scheduler records the stop anyway.
_STOP_GRACE_S = 10.0


class _UserStop(Exception):
    """Raised inside a scheduled run the user stopped, before anything is said or shown."""


@dataclasses.dataclass
class _RunHandle:
    """One fired schedule's registry record, as ``_with_registered_agent`` yields it.

    ``stop_event`` is the record's cancel event: ``AgentRegistry.cancel`` (the
    task line's Stop, ``POST /v1/agents/{id}/cancel``) sets it. ``stopped`` is set
    when the run ended because of it.
    """

    agent_id: str | None = None
    stop_event: asyncio.Event | None = None
    stopped: bool = False


@dataclasses.dataclass
class _RunState:
    """What a stop needs to reach inside one running scheduled action.

    ``stream_id`` is the command stream the model run is tagged with, so the
    stop reaches exactly this run's executors (``cancel_stream_executors``, the
    Chat tab's Stop); ``speech`` holds this run's own speak calls.
    """

    stream_id: str
    stop_event: asyncio.Event
    speech: list[asyncio.Future[Any]] = dataclasses.field(default_factory=list)


_CURRENT_RUN: contextvars.ContextVar[_RunState | None] = contextvars.ContextVar("scheduler_current_run", default=None)


def _raise_if_stopped() -> None:
    """Called right before a scheduled run says or shows anything: a stopped run does neither."""
    run = _CURRENT_RUN.get()
    if run is not None and run.stop_event.is_set():
        raise _UserStop


def compute_next_run(cron_expr: str, after: datetime | None = None, timezone_name: str = "UTC") -> str:
    """Compute the next run time from a cron expression.

    Args:
        cron_expr: Standard 5-field cron expression.
        after: Base datetime (defaults to now UTC).

    Returns:
        ISO 8601 string of the next fire time.

    Raises:
        ValueError: If the cron expression is invalid.
    """
    normalized = _normalize_cron_expr(cron_expr)
    detail = validate_cron_expr_detail(normalized)
    if detail is not None:
        raise ValueError("Invalid cron expression %r: %s" % (cron_expr, detail))

    timezone = _resolve_scheduler_timezone(timezone_name)
    base = _coerce_cron_base(after or datetime.now(UTC), timezone)
    try:
        cron = croniter(normalized, base)
        next_dt = cron.get_next(datetime)
        if next_dt.tzinfo is None or next_dt.utcoffset() is None:
            next_dt = next_dt.replace(tzinfo=timezone)
        return next_dt.astimezone(UTC).isoformat()
    except (ValueError, KeyError, TypeError) as exc:
        raise ValueError("Invalid cron expression %r: %s" % (cron_expr, exc)) from exc


def _resolve_scheduler_timezone(timezone_name: str | None) -> datetime.tzinfo:
    name = (timezone_name or "UTC").strip()
    if not name or name.lower() == "auto":
        return datetime.now().astimezone().tzinfo or UTC
    try:
        return ZoneInfo(name)
    except ZoneInfoNotFoundError:
        logger.warning("Invalid scheduler timezone %r; falling back to UTC", timezone_name)
        return UTC


def _configured_scheduler_timezone_name() -> str:
    try:
        from config.settings import settings

        value = getattr(settings, "calendar_timezone", "UTC")
        return value if isinstance(value, str) else "UTC"
    except Exception as exc:
        logger.debug("Scheduler timezone lookup failed: %s", exc)
        return "UTC"


def _coerce_cron_base(value: datetime, timezone: datetime.tzinfo) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        return value.replace(tzinfo=timezone)
    return value.astimezone(timezone)


def _normalise_one_shot_at(value: str) -> str:
    """Return the instant in UTC.

    The store finds due rows by comparing ``next_run_at`` as text, so every row
    must use the same offset. A row kept as 16:51-05:00 sorts before 21:46+00:00
    and fires on the next poll: "4:51 PM" ran 13 s after it was created
    (laptop 16:46:28, schedule 18). A naive time is the user's wall clock.
    """
    dt = datetime.fromisoformat(value)
    if dt.tzinfo is None or dt.utcoffset() is None:
        zone_name = active_timezone_name() or _configured_scheduler_timezone_name()
        dt = dt.replace(tzinfo=_resolve_scheduler_timezone(zone_name))
    return dt.astimezone(UTC).isoformat()


def validate_cron_expr(cron_expr: str) -> bool:
    """Check if a string is a valid cron expression with a safe cadence."""
    return validate_cron_expr_detail(cron_expr) is None


def validate_cron_expr_detail(cron_expr: str) -> str | None:
    """Validate a cron expression and return the error message if invalid or unsafe.

    Returns:
        ``None`` if the expression is valid, otherwise a human-readable
        error string from croniter or the scheduler cadence floor.
    """
    normalized = _normalize_cron_expr(cron_expr)
    if normalized in _DANGEROUS_FREQUENCY_PATTERNS:
        return _format_min_interval_error(60.0)

    try:
        croniter(normalized)
        return _validate_cron_frequency(normalized)
    except (ValueError, KeyError, TypeError) as exc:
        return str(exc)


def _normalize_cron_expr(cron_expr: str) -> str:
    """Collapse whitespace so dangerous-pattern checks are deterministic."""
    return " ".join(str(cron_expr).strip().split())


def _validate_cron_frequency(cron_expr: str) -> str | None:
    """Reject cron expressions that can fire faster than the configured floor."""
    base = datetime.now(UTC).replace(second=0, microsecond=0)
    cron = croniter(cron_expr, base)
    previous = cron.get_next(datetime)

    for _ in range(_CRON_FREQUENCY_SAMPLE_COUNT):
        current = cron.get_next(datetime)
        gap_seconds = (current - previous).total_seconds()
        if gap_seconds < MIN_SCHEDULE_INTERVAL_SECONDS:
            return _format_min_interval_error(gap_seconds)
        previous = current

    return None


def _format_min_interval_error(actual_seconds: float) -> str:
    actual_minutes = actual_seconds / 60
    min_minutes = MIN_SCHEDULE_INTERVAL_SECONDS // 60
    return "runs every %.0f seconds (%.1f minutes); minimum interval is %d seconds (%d minutes)" % (
        actual_seconds,
        actual_minutes,
        MIN_SCHEDULE_INTERVAL_SECONDS,
        min_minutes,
    )


class SchedulerService:
    """Manages persistent scheduled actions with sub-agent execution.

    Lifecycle:
        start()  -> begins the check loop (called during bootstrap)
        stop()   -> cancels the loop and waits for in-flight sub-agents

    CRUD is delegated to :class:`ScheduleStore` for persistence.
    """

    def __init__(self, store: ScheduleStore | None = None) -> None:
        self._store = store or get_schedule_store()
        self._running = False
        self._check_task: asyncio.Task[None] | None = None
        self._poll_admission_factory: Any = None
        # Lazy init (b2/HEAD pattern): supports constructing the service without
        # an active event loop (e.g. during early bootstrap or unit-test fixture
        # creation). start() and stop() handle the lifecycle. b1's eager init
        # would tie SchedulerService construction to an existing loop, breaking
        # the cloud-lifespan ordering where the loop is established after
        # service registration.
        self._stop_event: asyncio.Event | None = None
        # Set when a schedule is added or changed, so the check loop re-plans
        # its next wake-up instead of finishing a 30 s sleep (1.0.5 build 10:
        # a reminder fired about 30 s late). ``_loop`` is the loop that owns
        # it; ``add``/``update`` can be called from worker threads.
        self._wake_event: asyncio.Event | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._semaphore = asyncio.Semaphore(_MAX_CONCURRENT_SUBAGENTS)
        self._inflight_tasks: set[asyncio.Task[None]] = set()
        # F-015: per-schedule in-flight guard so a slow subagent does not
        # cause the next poll tick to re-fire the same due row before
        # ``record_execution`` advances ``next_run_at``.
        self._inflight_ids: set[int] = set()
        # Runs that ended but could not be saved: id -> the due time that ran
        # and what to save. The row still looks due; it is saved, not run again.
        self._unsaved_runs: dict[int, tuple[str, dict[str, Any]]] = {}
        # The instant the last check's due query used, and the last query
        # instant that already earned an immediate re-check (see
        # ``_seconds_until_next_due``).
        self._last_due_query_at: datetime | None = None
        self._rechecked_after_query_at: datetime | None = None
        self._lock = asyncio.Lock()

        # Intent pipeline reference (set externally after bootstrap)
        self._intent_pipeline: Any = None
        # MCP hub reference (set externally after bootstrap)
        self._mcp_hub: Any = None
        self._sweep_task: asyncio.Task[None] | None = None

    # ------------------------------------------------------------------ CRUD

    @staticmethod
    def _compute_create_next_run(cron_expr: str | None, one_shot_at: str | None) -> str:
        if cron_expr:
            detail = validate_cron_expr_detail(cron_expr)
            if detail is not None:
                raise ValueError(
                    "Invalid cron expression %r: %s. "
                    "Expected 5-field cron (minute hour day month weekday), "
                    "e.g. '0 7 * * 1-5' for 7:00 AM on weekdays." % (cron_expr, detail)
                )
            return compute_next_run(cron_expr, timezone_name=_configured_scheduler_timezone_name())
        if one_shot_at:
            try:
                return _normalise_one_shot_at(one_shot_at)
            except (ValueError, TypeError) as exc:
                raise ValueError("Invalid one_shot_at datetime: %s" % exc) from exc
        raise ValueError("Either cron_expr or one_shot_at must be provided")

    @staticmethod
    def _record_timer_feature() -> None:
        try:
            from admin.instrumentation import record_feature_used

            record_feature_used("timer")
        except (AttributeError, ImportError, OSError, RuntimeError, TypeError, ValueError):
            logger.debug("Telemetry record_feature_used (timer) failed, continuing")

    def add(
        self,
        user_id: str,
        label: str,
        action: str,
        cron_expr: str | None = None,
        one_shot_at: str | None = None,
    ) -> int:
        """Create a new schedule. Returns the schedule ID.

        Args:
            label: Human-readable name.
            action: Natural language command (e.g. "play jazz playlist").
            cron_expr: Standard 5-field cron expression.
            one_shot_at: ISO 8601 datetime for one-shot execution.

        Raises:
            ValueError: If inputs are invalid, cron_expr is malformed,
                or the maximum number of enabled schedules has been reached.
        """
        # Max schedule limit is enforced in store.add() via MAX_ENABLED_SCHEDULES
        if cron_expr:
            detail = validate_cron_expr_detail(cron_expr)
            if detail is not None:
                raise ValueError(
                    "Invalid cron expression %r: %s. "
                    "Expected 5-field cron (minute hour day month weekday), "
                    "e.g. '0 7 * * 1-5' for 7:00 AM on weekdays." % (cron_expr, detail)
                )
            next_run = compute_next_run(cron_expr, timezone_name=_configured_scheduler_timezone_name())
        elif one_shot_at:
            # Validate the datetime is parseable and in the future
            try:
                next_run = _normalise_one_shot_at(one_shot_at)
                one_shot_at = next_run
            except (ValueError, TypeError) as exc:
                raise ValueError("Invalid one_shot_at datetime: %s" % exc) from exc
        else:
            raise ValueError("Either cron_expr or one_shot_at must be provided")

        schedule_id = self._store.add(
            user_id=user_id,
            label=label,
            action=action,
            next_run_at=next_run,
            cron_expr=cron_expr,
            one_shot_at=one_shot_at,
        )

        self._record_timer_feature()
        self._wake_check_loop()
        return schedule_id

    async def add_async(
        self,
        user_id: str,
        label: str,
        action: str,
        cron_expr: str | None = None,
        one_shot_at: str | None = None,
    ) -> int:
        """Create a new schedule from an async runtime path."""
        next_run = self._compute_create_next_run(cron_expr, one_shot_at)
        schedule_id = await self._store.add_async(
            user_id=user_id,
            label=label,
            action=action,
            next_run_at=next_run,
            cron_expr=cron_expr,
            one_shot_at=next_run if one_shot_at else None,
        )
        self._record_timer_feature()
        self._wake_check_loop()
        return schedule_id

    def list_schedules(self, user_id: str, enabled_only: bool = True) -> list[Schedule]:
        """List all schedules."""
        return self._store.list_schedules(user_id, enabled_only=enabled_only)

    async def list_schedules_async(self, user_id: str, enabled_only: bool = True) -> list[Schedule]:
        """List all schedules from an async runtime path."""
        return await self._store.list_schedules_async(user_id, enabled_only=enabled_only)

    def get(self, user_id: str, schedule_id: int) -> Schedule | None:
        """Get a schedule by ID."""
        return self._store.get(user_id, schedule_id)

    async def get_async(self, user_id: str, schedule_id: int) -> Schedule | None:
        """Get a schedule by ID from an async runtime path."""
        return await self._store.get_async(user_id, schedule_id)

    async def get_by_label_async(self, user_id: str, label: str) -> Schedule | None:
        """Look up an enabled schedule by its exact label (case-insensitive).

        Used by callers that need an idempotent "find-or-create" schedule
        keyed off a deterministic label (e.g. calendar-event reminders keyed
        as ``calendar-reminder:<event_id>``) instead of tracking a numeric
        schedule id separately.
        """
        return await self._store.get_by_label_async(user_id, label)

    def update(
        self,
        user_id: str,
        schedule_id: int,
        *,
        label: str | None = None,
        action: str | None = None,
        cron_expr: str | None = None,
        enabled: bool | None = None,
    ) -> bool:
        """Update fields of an existing schedule.

        If cron_expr is changed, next_run_at is recomputed.
        """
        next_run_at: str | None = None
        if cron_expr is not None:
            detail = validate_cron_expr_detail(cron_expr)
            if detail is not None:
                raise ValueError("Invalid cron expression %r: %s" % (cron_expr, detail))
            next_run_at = compute_next_run(cron_expr, timezone_name=_configured_scheduler_timezone_name())

        updated = self._store.update(
            user_id,
            schedule_id,
            label=label,
            action=action,
            cron_expr=cron_expr,
            enabled=enabled,
            next_run_at=next_run_at,
        )
        self._wake_check_loop()
        return updated

    async def update_async(
        self,
        user_id: str,
        schedule_id: int,
        *,
        label: str | None = None,
        action: str | None = None,
        cron_expr: str | None = None,
        enabled: bool | None = None,
    ) -> bool:
        """Update fields of an existing schedule from an async runtime path."""
        next_run_at: str | None = None
        if cron_expr is not None:
            detail = validate_cron_expr_detail(cron_expr)
            if detail is not None:
                raise ValueError("Invalid cron expression %r: %s" % (cron_expr, detail))
            next_run_at = compute_next_run(cron_expr, timezone_name=_configured_scheduler_timezone_name())

        updated = await self._store.update_async(
            user_id,
            schedule_id,
            label=label,
            action=action,
            cron_expr=cron_expr,
            enabled=enabled,
            next_run_at=next_run_at,
        )
        self._wake_check_loop()
        return updated

    def delete(self, user_id: str, schedule_id: int) -> bool:
        """Delete a schedule permanently."""
        return self._store.delete(user_id, schedule_id)

    async def delete_async(self, user_id: str, schedule_id: int) -> bool:
        """Delete a schedule permanently from an async runtime path."""
        return await self._store.delete_async(user_id, schedule_id)

    def enable(self, user_id: str, schedule_id: int) -> bool:
        """Enable a disabled schedule, recompute next_run_at, and reset failure counter.

        When a user manually re-enables a schedule (especially one that was
        auto-disabled by the circuit breaker), the consecutive failure counter
        is reset so it gets a fresh start.
        """
        schedule = self._store.get(user_id, schedule_id)
        if schedule is None:
            return False
        next_run_at: str | None = None
        if schedule.cron_expr:
            detail = validate_cron_expr_detail(schedule.cron_expr)
            if detail is not None:
                raise ValueError("Invalid cron expression %r: %s" % (schedule.cron_expr, detail))
            next_run_at = compute_next_run(schedule.cron_expr, timezone_name=_configured_scheduler_timezone_name())
        # Reset consecutive failures when re-enabling (circuit breaker reset)
        self._store.reset_consecutive_failures(user_id, schedule_id)
        return self._store.update(
            user_id,
            schedule_id,
            enabled=True,
            next_run_at=next_run_at,
        )

    def disable(self, user_id: str, schedule_id: int) -> bool:
        """Disable a schedule (it won't fire until re-enabled)."""
        return self._store.update(user_id, schedule_id, enabled=False)

    # ------------------------------------------------------------------ lifecycle

    def set_poll_admission_factory(self, factory: Any) -> None:
        """Configure trusted poll admission before this service starts."""
        if self._running or self._check_task is not None:
            raise RuntimeError("Poll admission must be configured before scheduler start")
        if factory is not None and not callable(factory):
            raise TypeError("Poll admission factory must be callable")
        self._poll_admission_factory = factory

    async def start(self) -> None:
        """Begin the background check loop."""
        if self._running:
            logger.debug("Scheduler already running")
            return

        count = await self._store.count_enabled_all_async()
        self._running = True
        # Lazy-init pattern (b2/HEAD): create a fresh Event each start so the
        # service can be restarted across event-loop boundaries (e.g. in tests
        # that tear down and recreate the loop between cases).
        self._stop_event = asyncio.Event()
        self._wake_event = asyncio.Event()
        self._loop = asyncio.get_running_loop()
        self._check_task = asyncio.create_task(self._check_loop())
        self._sweep_task = asyncio.create_task(self._fired_reminder_sweep_loop())
        logger.info("Scheduler started with %d enabled schedule(s)", count)

    async def stop(self) -> None:
        """Cancel the check loop and wait for in-flight sub-agents."""
        self._running = False
        # Defensive: stop() may run before start() in error paths, so guard
        # against None stop_event (matches the lazy-init __init__ choice).
        if self._stop_event is not None:
            self._stop_event.set()
        if self._wake_event is not None:
            self._wake_event.set()

        if self._check_task is not None:
            self._check_task.cancel()
            try:
                await self._check_task
            except asyncio.CancelledError:
                pass
            self._check_task = None
        if self._sweep_task is not None:
            self._sweep_task.cancel()
            try:
                await self._sweep_task
            except asyncio.CancelledError:
                pass
            self._sweep_task = None
        self._stop_event = None
        self._wake_event = None
        self._loop = None

        # Wait for in-flight sub-agents with grace period
        if self._inflight_tasks:
            logger.info(
                "Waiting for %d in-flight sub-agent(s) (grace=%ss)...",
                len(self._inflight_tasks),
                _SHUTDOWN_GRACE_PERIOD,
            )
            _done, pending = await asyncio.wait(
                self._inflight_tasks,
                timeout=_SHUTDOWN_GRACE_PERIOD,
            )
            for task in pending:
                task.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)
            self._inflight_tasks.clear()

        logger.info("Scheduler stopped")

    # ------------------------------------------------------------------ check loop

    async def _check_loop(self) -> None:
        """Background loop that checks for due schedules every 30 seconds."""
        while self._running:
            try:
                if self._poll_admission_factory is None:
                    await self._check_and_fire()
                else:
                    async with self._poll_admission_factory():
                        await self._check_and_fire()
            except asyncio.CancelledError:
                break
            except Exception as exc:
                logger.exception("Scheduler check loop error: %s", exc)

            await self._wait_for_next_tick(await self._seconds_until_next_due())

    async def _fired_reminder_sweep_loop(self) -> None:
        """Hourly, separate from the due-schedule poll so a cleanup can never delay a reminder."""
        while self._running:
            try:
                await self.prune_fired_reminders()
            except asyncio.CancelledError:
                break
            except Exception:  # noqa: BLE001, RUF100 - cleanup must never stop the scheduler
                logger.warning("Fired-reminder cleanup failed", exc_info=True)
            stop_event = self._stop_event
            if stop_event is None:
                break
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=_FIRED_REMINDER_SWEEP_SECONDS)
            except TimeoutError:
                continue
            break

    @staticmethod
    def _is_expired_fired_reminder(schedule: Schedule, cutoff: datetime) -> bool:
        """A one-time notify reminder that fired, will never fire again, and fired before ``cutoff``."""
        if schedule.cron_expr or not schedule.one_shot_at or schedule.enabled:
            return False
        if int(schedule.run_count or 0) <= 0 or str(schedule.last_status or "") == "skipped":
            return False
        decoded = decode_tool_action(str(schedule.action or ""))
        if not decoded or decoded.get("tool") != "notify":
            return False
        try:
            fired_at = datetime.fromisoformat(str(schedule.last_run_at))
        except (TypeError, ValueError):
            return False
        if fired_at.tzinfo is None:
            fired_at = fired_at.replace(tzinfo=UTC)
        return fired_at <= cutoff

    async def prune_fired_reminders(self, now: datetime | None = None) -> int:
        """Delete each user's one-time reminders that fired over FIRED_REMINDER_RETENTION_DAYS ago."""
        cutoff = (now or datetime.now(UTC)) - timedelta(days=FIRED_REMINDER_RETENTION_DAYS)
        user_ids = await self._store.user_ids_with_finished_one_shots_async()
        deleted = 0
        for user_id in user_ids:
            for schedule in await self._store.list_schedules_async(user_id, enabled_only=False):
                if self._is_expired_fired_reminder(schedule, cutoff):
                    if await self._store.delete_async(user_id, schedule.id):
                        deleted += 1
        if deleted:
            logger.info("Deleted %d fired one-time reminder(s) older than %d days", deleted, FIRED_REMINDER_RETENTION_DAYS)
        return deleted

    def _wake_check_loop(self) -> None:
        """Make the check loop re-plan now (a schedule was added or changed)."""
        loop = self._loop
        event = self._wake_event
        if loop is None or event is None or loop.is_closed():
            return
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        try:
            if running is loop:
                event.set()
            else:
                loop.call_soon_threadsafe(event.set)
        except RuntimeError:
            logger.debug("Scheduler wake-up skipped: loop is closing")

    async def _seconds_until_next_due(self) -> float:
        """Seconds until the next schedule is due, at most ``_CHECK_INTERVAL``.

        1.0.5 build 10: a reminder fired about 30 s late because the loop always
        slept the full 30 s between checks. Rows that are already due but were
        held back (in flight, error backoff, model down) keep the normal
        cadence, so they never turn this into a busy loop.

        1.0.5 build 12: a schedule fired exactly 30.0 s late on an idle PC. The
        loop woke for the due time a few milliseconds early, the check's due
        query used a ``now`` just before the due instant, and this method's
        ``now`` was just after it, so the row looked "already due, held back"
        and the loop slept the full interval. A row whose due time is later
        than the last check's query instant was never seen by any check, so it
        is checked again at once (0 s). Held-back rows were due at that query,
        so they still keep the normal cadence. Each check's query instant can
        earn at most one immediate re-check, and that re-check queries at a
        later instant, so a row can cause at most one.
        """
        now = datetime.now(UTC)
        horizon = (now + timedelta(seconds=_CHECK_INTERVAL)).isoformat()
        try:
            upcoming = await self._store.get_due_schedules_for_all_users_async(horizon)
        except Exception as exc:
            logger.debug("Scheduler next-due lookup failed: %s", exc)
            return float(_CHECK_INTERVAL)
        last_query_at = getattr(self, "_last_due_query_at", None)
        unseen_due = False
        soonest = float(_CHECK_INTERVAL)
        for schedule in upcoming or []:
            due = _parse_due_time(schedule.next_run_at)
            if due is None:
                continue
            seconds = (due - now).total_seconds()
            if seconds > 0:
                soonest = min(soonest, seconds)
            elif last_query_at is not None and due > last_query_at:
                unseen_due = True
        if unseen_due and getattr(self, "_rechecked_after_query_at", None) != last_query_at:
            self._rechecked_after_query_at = last_query_at
            logger.debug("Scheduler re-checking at once: a schedule became due after the last check")
            return 0.0
        return soonest

    async def _wait_for_next_tick(self, timeout: float = _CHECK_INTERVAL) -> None:
        """Stop-aware sleep between check loops.

        Returns when ``_stop_event`` is set (allowing immediate shutdown), when
        a schedule was added or changed (``_wake_event``), or after ``timeout``
        seconds. Defensive None-check supports the lazy-init pattern in
        __init__.
        """
        timeout = max(0.0, min(float(_CHECK_INTERVAL), float(timeout)))
        if timeout < _CHECK_INTERVAL:
            # A wake for a due time must not land before it.
            timeout = min(float(_CHECK_INTERVAL), timeout + _DUE_WAKE_MARGIN_S)
        stop_event = self._stop_event
        if stop_event is None:
            await asyncio.sleep(timeout)
            return
        wake_event = self._wake_event
        if wake_event is None:
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=timeout)
            except TimeoutError:
                return
            return
        try:
            await asyncio.wait_for(wake_event.wait(), timeout=timeout)
        except TimeoutError:
            return
        finally:
            wake_event.clear()

    async def _check_and_fire(self) -> None:
        """Check for due schedules and spawn sub-agents.

        Circuit breaker checks applied before execution:
        1. Global LLM health — skip LLM-dependent schedules when primary model is down.
        2. Per-schedule error backoff — skip schedules that failed recently (5-min cooldown).
        """
        now = datetime.now(UTC)
        now_iso = now.isoformat()
        self._last_due_query_at = now

        # A run can end while this query is in progress: the rows were read
        # before it was recorded, so it looks due again, and its in-flight mark
        # is gone by the time the rows are looked at. Such a row is left to the
        # next check, which reads its new state.
        running_before_query = frozenset(self._inflight_ids)
        due = await self._store.get_due_schedules_for_all_users_async(now_iso)
        if not due:
            return

        logger.info("Found %d due schedule(s)", len(due))

        # Check global LLM health
        llm_healthy = self._is_llm_healthy()

        for schedule in due:
            # --- F-015: in-flight guard ---
            # If a previous tick already spawned this schedule and the
            # sub-agent is still running, do NOT spawn another. The store
            # only advances ``next_run_at`` after ``record_execution``, so
            # without this guard a 60s sub-agent on a 30s poll cadence
            # would fire twice for the same due row.
            if schedule.id in self._inflight_ids or schedule.id in running_before_query:
                logger.debug(
                    "Schedule id=%d skipped (already in-flight)",
                    schedule.id,
                )
                continue

            # --- Already ran for this due time, but saving that failed ---
            unsaved = getattr(self, "_unsaved_runs", {}).get(schedule.id)
            if unsaved is not None and unsaved[0] == schedule.next_run_at:
                await self._record_run(schedule, **unsaved[1])
                continue

            # --- One-shot staleness: skip and record, never fire a day late ---
            if self._is_stale_one_shot(schedule, now):
                await self._skip_stale_one_shot(schedule, now)
                continue

            # --- Circuit breaker: per-schedule error backoff ---
            if self._should_backoff(schedule):
                logger.info(
                    "Schedule id=%d skipped (error backoff, last_status=%s)",
                    schedule.id,
                    schedule.last_status,
                )
                continue

            # --- Circuit breaker: global LLM health check ---
            if not llm_healthy and not self._is_instant_command(schedule.action):
                logger.warning(
                    "Schedule id=%d skipped (LLM unhealthy, action=%r requires LLM)",
                    schedule.id,
                    schedule.action,
                )
                continue

            due_at = _parse_due_time(schedule.next_run_at)
            if due_at is not None:
                logger.info(
                    "Schedule id=%d firing %.1fs after its due time",
                    schedule.id,
                    max(0.0, (now - due_at).total_seconds()),
                )
            self._inflight_ids.add(schedule.id)
            task = asyncio.create_task(
                self._guarded_execute(schedule),
                name="scheduler-%d" % schedule.id,
            )
            self._inflight_tasks.add(task)
            task.add_done_callback(self._inflight_tasks.discard)

    @staticmethod
    def _is_stale_one_shot(schedule: Schedule, now: datetime) -> bool:
        """A one-shot whose due time passed more than ONE_SHOT_STALE_AFTER_SECONDS ago."""
        if schedule.cron_expr:
            return False
        try:
            due = datetime.fromisoformat(str(schedule.next_run_at))
        except (TypeError, ValueError):
            return False
        if due.tzinfo is None:
            due = due.replace(tzinfo=UTC)
        return (now - due).total_seconds() > ONE_SHOT_STALE_AFTER_SECONDS

    async def _skip_stale_one_shot(self, schedule: Schedule, now: datetime) -> None:
        logger.warning(
            "Schedule id=%d skipped: one-shot was due at %s, more than %d hours ago",
            schedule.id,
            schedule.next_run_at,
            ONE_SHOT_STALE_AFTER_SECONDS // 3600,
        )
        try:
            # next_run_at=None retires the one-shot exactly like a completed run.
            await self._store.record_execution_async(
                schedule.user_id,
                schedule.id,
                status="skipped",
                next_run_at=None,
                error=ONE_SHOT_STALE_ERROR,
            )
        except Exception:
            logger.exception("Could not record skipped stale schedule id=%d", schedule.id)

    async def _guarded_execute(self, schedule: Schedule) -> None:
        """Acquire semaphore, execute schedule, release.

        F-049: best-effort registration into ``AgentRegistry`` so a
        scheduled sub-agent shows up alongside foreground agents and is
        inspectable / cancellable through the normal TaskOutput / stop
        APIs. Registration failures (e.g. per-user active limit) MUST
        NOT abort the schedule — the scheduler is the system-level
        cron, not a user-initiated agent dispatch, and silent demotion
        to "ran without a record" is preferable to skipping a critical
        scheduled action.
        """
        try:
            async with self._semaphore:
                async with self._with_registered_agent(schedule) as handle:
                    handle.stopped = await self._execute_schedule(schedule, stop_event=handle.stop_event)
        finally:
            # F-015: clear in-flight marker so the next tick can fire
            # the schedule's next due time (cron) or skip it (one-shot).
            self._inflight_ids.discard(schedule.id)

    @contextlib.asynccontextmanager
    async def _with_registered_agent(self, schedule: Schedule):
        """F-049: register the scheduled run as a background agent record.

        Yields a ``_RunHandle``: the registered ``agent_id`` (``None`` if
        registration failed) and the record's cancel event, which the run obeys
        (the task line's Stop). The record is marked completed/errored on exit
        so the registry's TaskOutput / cancel surfaces see the lifecycle; a run
        the user stopped ends as killed, never completed or failed.
        """
        agent_id: str | None = None
        stop_event: asyncio.Event | None = None
        registry = None
        try:
            from services.agent_runtime.registry import agent_registry as _registry

            registry = _registry
        except ImportError:
            logger.debug("AgentRegistry unavailable; scheduled run will not be registered")

        if registry is not None:
            try:
                from services.agent_runtime.registry import AgentRegistryError
                from services.scheduler.actions import describe_tool_action

                agent_id, stop_event, _background_signal = await registry.register_foreground(
                    user_id=schedule.user_id,
                    # The card shows this: a readable title, never the encoded action.
                    task=describe_tool_action(schedule.action, schedule.label),
                    reason="scheduler:%d" % schedule.id,
                    subagent_type="scheduler",
                    # The task line shows this short name when there is one. A
                    # reminder, alarm or timer is already named by its title
                    # ("Reminder: Stretch"); its label is a generic word.
                    name=(schedule.label or None) if decode_tool_action(schedule.action) is None else None,
                )
            except (AgentRegistryError, ValueError, RuntimeError):
                logger.debug(
                    "Could not register scheduled run for schedule id=%d in agent registry; "
                    "execution will proceed unregistered.",
                    schedule.id,
                    exc_info=True,
                )
                agent_id = None
                stop_event = None

        handle = _RunHandle(agent_id=agent_id, stop_event=stop_event if agent_id is not None else None)
        success = False
        error_msg: str | None = None
        try:
            yield handle
        except Exception as exc:
            error_msg = str(exc) or exc.__class__.__name__
            raise
        else:
            success = True
        finally:
            if registry is not None and agent_id is not None:
                from services.agent_runtime.registry import AgentRegistryError

                try:
                    if handle.stopped:
                        # The user's Stop already marked it killed; it stays killed.
                        await registry.mark_failed_explicit(
                            schedule.user_id, agent_id, "stopped by the user", killed=True
                        )
                    elif success:
                        await registry.mark_complete_explicit(schedule.user_id, agent_id, "schedule completed")
                    else:
                        await registry.mark_failed_explicit(
                            schedule.user_id,
                            agent_id,
                            error_msg or "schedule failed",
                        )
                except (AgentRegistryError, ValueError, RuntimeError):
                    logger.debug(
                        "Could not finalize scheduled-run agent %s in registry",
                        agent_id,
                        exc_info=True,
                    )

    # ------------------------------------------------------------------ circuit breaker

    @staticmethod
    def _is_llm_healthy() -> bool:
        """Check if the primary LLM model is available.

        Returns True if the primary model is operational (no fallback active).
        Returns True if the fallback tracker cannot be imported (fail-open).
        """
        try:
            from services.llm.model_fallback import get_fallback_tracker

            tracker = get_fallback_tracker()
            if tracker.is_fallback_active:
                logger.warning(
                    "LLM primary model is down (fallback active, %d consecutive failures). "
                    "LLM-dependent schedules will be skipped.",
                    tracker.consecutive_failures,
                )
                return False
            return True
        except Exception:
            # Fail-open: if we can't check, assume healthy
            logger.debug("Could not check LLM fallback tracker, assuming healthy")
            return True

    @staticmethod
    def _is_instant_command(action: str) -> bool:
        """Check if an action is an instant command that doesn't need LLM processing.

        Instant commands (stop, pause, resume, volume, etc.) can fire even
        when the LLM is unhealthy because they don't make API calls.

        Args:
            action: The schedule's action string.

        Returns:
            True if the action matches an instant command pattern.
        """
        if decode_tool_action(action) is not None:
            return True
        return bool(_INSTANT_COMMAND_PATTERNS.match(action.strip()))

    @staticmethod
    def _should_backoff(schedule: Schedule) -> bool:
        """Check if a schedule should be skipped due to recent errors.

        If the last execution resulted in error or timeout, enforce a
        5-minute backoff before retrying. This prevents rapid-fire retries
        of schedules that are likely to fail again.

        Args:
            schedule: The schedule to check.

        Returns:
            True if the schedule should be skipped (still in backoff period).
        """
        if schedule.last_status not in ("error", "timeout"):
            return False

        if not schedule.last_run_at:
            return False

        try:
            last_run = datetime.fromisoformat(schedule.last_run_at)
            if last_run.tzinfo is None:
                last_run = last_run.replace(tzinfo=UTC)
            now = datetime.now(UTC)
            elapsed = (now - last_run).total_seconds()
            if elapsed < _ERROR_BACKOFF_SECONDS:
                return True
        except (ValueError, TypeError):
            # If we can't parse the last_run_at, don't backoff
            logger.debug(
                "Could not parse last_run_at for schedule %d: %s",
                schedule.id,
                schedule.last_run_at,
            )
        return False

    # ------------------------------------------------------------------ execution

    async def _record_run(self, schedule: Schedule, **result: Any) -> None:
        """Save how a run ended. If that fails, remember it, so the run is not repeated."""
        try:
            await self._store.record_execution_async(schedule.user_id, schedule.id, **result)
        except Exception:
            self._unsaved_runs[schedule.id] = (schedule.next_run_at, result)
            logger.warning(
                "Schedule %d ran, but that could not be saved; saving again at the next check",
                schedule.id,
                exc_info=True,
            )
        else:
            self._unsaved_runs.pop(schedule.id, None)

    async def _execute_schedule(self, schedule: Schedule, *, stop_event: asyncio.Event | None = None) -> bool:
        """Execute a single schedule by spawning a sub-agent.

        Updates the schedule with execution results regardless of outcome.
        ``stop_event`` is the run's registry cancel event (the task line's Stop).
        Returns True when the user stopped the run: nothing more was said or
        shown, and it is recorded as fired, not failed.
        """
        start = time.monotonic()
        logger.info(
            "Executing schedule id=%d label=%r action=%r",
            schedule.id,
            schedule.label,
            schedule.action,
        )

        # Pre-compute next_run_at for recurring schedules
        next_run_at: str | None = None
        if schedule.cron_expr:
            try:
                next_run_at = compute_next_run(
                    schedule.cron_expr,
                    timezone_name=_configured_scheduler_timezone_name(),
                )
            except ValueError as exc:
                logger.error(
                    "Failed to compute next run for schedule %d: %s",
                    schedule.id,
                    exc,
                )
                await self._record_run(
                    schedule,
                    status="error",
                    next_run_at=None,
                    error="Schedule could not run: the recurrence pattern is invalid.",
                )
                return False

        try:
            stopped = await asyncio.wait_for(
                self._run_until_stopped(schedule, stop_event),
                timeout=_SUBAGENT_TIMEOUT,
            )
            if stopped:
                # A stop by the user is not a failure: no error, no backoff, no
                # failure count, no retry. A one-shot has fired; a recurring
                # schedule keeps its next occurrence.
                logger.info("Schedule %d stopped by the user", schedule.id)
                await self._record_run(
                    schedule,
                    status="stopped",
                    next_run_at=next_run_at,
                )
                return True
            elapsed = time.monotonic() - start
            logger.info(
                "Schedule %d completed successfully in %.1fs",
                schedule.id,
                elapsed,
            )
            await self._record_run(
                schedule,
                status="ok",
                next_run_at=next_run_at,
            )
        except TimeoutError:
            elapsed = time.monotonic() - start
            logger.warning(
                "Schedule %d timed out after %.1fs",
                schedule.id,
                elapsed,
            )
            await self._record_run(
                schedule,
                status="timeout",
                next_run_at=next_run_at,
                error="Sub-agent execution timed out after %.0fs" % _SUBAGENT_TIMEOUT,
            )
        except Exception as exc:
            elapsed = time.monotonic() - start
            logger.exception(
                "Schedule %d failed after %.1fs: %s",
                schedule.id,
                elapsed,
                exc,
            )
            await self._record_run(
                schedule,
                status="error",
                next_run_at=next_run_at,
                # Store generic user-facing message; technical details are in logs
                error=str(exc) if str(exc).startswith("Scheduled action") else "Scheduled action failed unexpectedly",
            )
        return False

    async def _run_until_stopped(self, schedule: Schedule, stop_event: asyncio.Event | None) -> bool:
        """Run the schedule's action; end it promptly when the user stops it. True when stopped.

        The action runs as its own task, raced against the registry cancel event.
        Without an event (registration failed) it runs exactly as before. The
        scheduler's own limit cancels this coroutine, and with it the action, as
        it always did.
        """
        if stop_event is None:
            await self._run_subagent(schedule)
            return False
        if stop_event.is_set():
            return True
        run = _RunState(stream_id="schedule-%d-%s" % (schedule.id, uuid.uuid4().hex[:12]), stop_event=stop_event)

        async def _action() -> None:
            token = _CURRENT_RUN.set(run)
            try:
                await self._run_subagent(schedule)
            finally:
                _CURRENT_RUN.reset(token)

        action = asyncio.create_task(_action(), name="scheduler-run-%d" % schedule.id)
        stop_wait = asyncio.create_task(stop_event.wait(), name="scheduler-stop-%d" % schedule.id)
        try:
            try:
                done, _pending = await asyncio.wait({action, stop_wait}, return_when=asyncio.FIRST_COMPLETED)
            except asyncio.CancelledError:
                # The scheduler's limit (or shutdown): the action is cancelled as before.
                action.cancel()
                await asyncio.gather(action, return_exceptions=True)
                raise
            finally:
                stop_wait.cancel()
            if action in done:
                try:
                    action.result()
                except _UserStop:
                    # Stopped in the moment before it would have spoken or shown its result.
                    await self._stop_run(schedule, action, run)
                    return True
                return False
            await self._stop_run(schedule, action, run)
            return True
        finally:
            self._forget_run_stream(run)

    async def _stop_run(self, schedule: Schedule, action: asyncio.Task[None], run: _RunState) -> None:
        """The user stopped this scheduled run: end its model run, its speech and its ringing alarm.

        Same as the Chat tab's Stop: ``AgentExecutor.cancel()`` for every executor
        of this run (found by its command stream, so no other turn is touched),
        then the task is cancelled. Only this run's own speak calls are cut: one
        still waiting for the voice is dropped without touching what is playing.
        """
        executors = 0
        try:
            from intent.agent_executor import cancel_stream_executors

            executors = cancel_stream_executors(run.stream_id, user_id=schedule.user_id)
        except Exception:  # noqa: BLE001, RUF100 - the task cancel below still ends the run
            logger.debug("Schedule %s stop: executor lookup failed", schedule.id, exc_info=True)
        action.cancel()
        speech = [task for task in run.speech if not task.done()]
        for task in speech:
            task.cancel()
        _done, unfinished = await asyncio.wait({action, *speech}, timeout=_STOP_GRACE_S)
        alarms = 0
        decoded = decode_tool_action(schedule.action)
        is_alarm = (decoded or {}).get("tool") == "alarm" or str(schedule.action or "").strip().lower() == (
            "play alarm sound"
        )
        if is_alarm:
            # A ringing alarm is stopped through its own stop.
            from services.alarm_ringer import stop_ringing_alarm

            alarms = stop_ringing_alarm(schedule.user_id, str(schedule.id), reason="stopped")
        logger.debug(
            "Schedule %s stop: %d executor(s) cancelled, %d speech call(s) cut, %d alarm(s) stopped, %d still unwinding",
            schedule.id,
            executors,
            len(speech),
            alarms,
            len(unfinished),
        )

    @staticmethod
    def _forget_run_stream(run: _RunState) -> None:
        """The run's command stream was never registered; drop anything recorded under its id."""
        try:
            from services.llm.stream_bus import remove_stream

            remove_stream(run.stream_id)
        except Exception:  # noqa: BLE001, RUF100 - nothing was registered; this is tidying only
            logger.debug("Scheduled run stream cleanup failed", exc_info=True)

    async def _run_subagent(self, schedule: Schedule) -> None:
        """Dispatch the schedule's action through the intent pipeline.

        The sub-agent processes the action as if a user spoke it, but:
        - No conversation history (fire-and-forget)
        - Dangerous tools are auto-denied
        - User memory context is injected
        """
        if self._intent_pipeline is None:
            logger.warning(
                "No intent pipeline wired for scheduler — skipping schedule %d",
                schedule.id,
            )
            raise RuntimeError("Scheduled action could not be processed (service unavailable)")

        try:
            result = _schedule_result_fields(await self._dispatch_schedule_action(schedule))
            ok = bool(result.get("ok", False))
            if not ok:
                data = result.get("data", {})
                data_error = data.get("error", "") if isinstance(data, dict) else ""
                data_message = data.get("message", "") if isinstance(data, dict) else ""
                error_msg = str(
                    result.get("error")
                    or data_error
                    or result.get("message", "")
                    or data_message
                    or "the action finished without saying why"
                )
                logger.warning(
                    "Sub-agent returned not-ok for schedule %d: %s",
                    schedule.id,
                    error_msg,
                )
                if error_msg.startswith(_SCHEDULED_ACTION_SAFETY_PREFIX):
                    raise ServiceError(
                        "Scheduled action blocked by safety policy: %s" % error_msg,
                        ErrorContext(
                            component="services.scheduler",
                            operation="run_schedule",
                            params={"schedule_id": schedule.id},
                            user_message="The scheduled action was blocked by safety policy.",
                            recovery_hint="Run this action interactively if you want to use that tool.",
                        ),
                    )
                raise ServiceError(
                    "Scheduled action did not complete: %s" % error_msg,
                    ErrorContext(
                        component="services.scheduler",
                        operation="run_schedule",
                        params={"schedule_id": schedule.id},
                        user_message="The scheduled action could not be completed.",
                        recovery_hint="Check the schedule configuration and sub-agent availability.",
                    ),
                )
            logger.info(
                "Sub-agent completed for schedule %d: %s",
                schedule.id,
                result.get("message", "ok"),
            )
        except (ServiceError, _UserStop):
            raise
        except Exception as exc:
            logger.exception(
                "Sub-agent dispatch failed for schedule %d: %s",
                schedule.id,
                exc,
            )
            raise ServiceError(
                "Scheduled action failed due to an unexpected error",
                ErrorContext(
                    component="services.scheduler",
                    operation="run_schedule",
                    params={"schedule_id": schedule.id},
                    user_message="The scheduled action encountered an unexpected error.",
                    recovery_hint="Check the logs for details and retry the scheduled action.",
                ),
            ) from exc

    async def _deliver_schedule_reply(
        self, schedule: Schedule, result: dict[str, Any], *, deadline: float | None = None
    ) -> None:
        """Say what a model-run schedule produced; nobody else will.

        A typed or spoken request has a caller waiting for the reply. A schedule
        has none, so the joke was written and then dropped.
        """
        reply = _schedule_reply_text(result)
        if not reply:
            return
        if deadline is None:
            deadline = time.monotonic() + _SUBAGENT_TIMEOUT
        spoken = False
        speak = getattr(getattr(self._intent_pipeline, "tts", None), "speak", None)
        if callable(speak):
            _raise_if_stopped()
            try:
                spoken = await _say_when_voice_free(speak, reply, schedule_id=schedule.id, deadline=deadline)
            except (RuntimeError, OSError, TypeError, ValueError) as exc:
                logger.warning("Scheduled reply TTS failed for schedule=%s: %s", schedule.id, exc)
        from intent.tools.notification_tools import deliver_notification_handler

        _raise_if_stopped()
        delivered = await deliver_notification_handler(
            message=reply,
            user_id=schedule.user_id,
            metadata={"schedule_id": schedule.id, "spoken": spoken},
            user_requested=True,
        )
        if not spoken and not getattr(delivered, "ok", False):
            raise RuntimeError("Scheduled action ran but its reply could not be delivered")

    async def _dispatch_schedule_action(self, schedule: Schedule) -> Any:
        """Dispatch a scheduled action while preserving the owning user context.

        F-016: identity is scoped via ``user_scope`` and torn down in a
        ``finally`` so a slow/erroring sub-agent cannot leak the schedule
        owner's ContextVar onto whatever runs next on the same task.
        """
        # The scheduler cancels the whole action at _SUBAGENT_TIMEOUT; speech waits within it.
        deadline = time.monotonic() + _SUBAGENT_TIMEOUT
        with user_scope(schedule.user_id):
            structured_action = decode_tool_action(schedule.action)
            if structured_action is None and str(schedule.action or "").strip().lower() == "play alarm sound":
                # Legacy alarm rows store this plain text. Ring them directly
                # instead of sending the words through the model.
                structured_action = {"tool": "alarm", "args": {"action": "sound", "label": schedule.label or "Alarm"}}
            if structured_action is not None:
                return await self._dispatch_structured_action(schedule, structured_action, deadline=deadline)

            process = getattr(self._intent_pipeline, "process", None)
            if callable(process):
                from services.llm.stream_bus import command_stream_context

                run = _CURRENT_RUN.get()
                # The run's own command stream, so a Stop reaches exactly this
                # run's executors (cancel_stream_executors, as the Chat tab's Stop).
                tagged = command_stream_context(run.stream_id) if run is not None else contextlib.nullcontext()
                with _scheduled_action_tool_guard(schedule.id), tagged:
                    result = _schedule_result_fields(await process(schedule.action, user_key=schedule.user_id))
                # A run the user stopped while it was finishing says and shows nothing.
                _raise_if_stopped()
                if result.get("ok"):
                    await self._deliver_schedule_reply(schedule, result, deadline=deadline)
                return result

            raise RuntimeError("Scheduled action could not be processed (pipeline unavailable)")

    async def _dispatch_structured_action(
        self, schedule: Schedule, action: dict[str, Any], *, deadline: float | None = None
    ) -> dict[str, Any]:
        """Dispatch a tool-owned scheduler action without LLM or instant routing."""
        if deadline is None:
            deadline = time.monotonic() + _SUBAGENT_TIMEOUT
        tool = str(action.get("tool") or "").strip().lower()
        raw_args = action.get("args")
        args = raw_args if isinstance(raw_args, dict) else {}

        if tool == "playback" and args.get("action") == "stop":
            return await self._dispatch_playback_stop(schedule, args)

        if tool == "alarm" and args.get("action") == "sound":
            from intent.tools.alarm_tools import play_alarm_sound_handler

            tts = getattr(self._intent_pipeline, "tts", None)
            _raise_if_stopped()
            result = await play_alarm_sound_handler(
                label=str(args.get("label") or schedule.label or "Alarm"),
                tts=tts,
                user_id=schedule.user_id,
                alarm_id=str(schedule.id),
            )
            return _tool_result_to_schedule_result(result)

        if tool == "notify":
            from intent.tools.notification_tools import deliver_notification_handler

            from services.scheduler.actions import reminder_wording

            message = str(args.get("message") or schedule.label)
            spoken = False
            tts = getattr(self._intent_pipeline, "tts", None)
            speak = getattr(tts, "speak", None)
            if callable(speak):
                _raise_if_stopped()
                try:
                    # Said with the card's wording ("Reminder: Stretch"), not the bare word.
                    words = reminder_wording(message)
                    logger.info("Scheduled reminder schedule=%s: saying %r", schedule.id, words)
                    spoken = await _say_when_voice_free(speak, words, schedule_id=schedule.id, deadline=deadline)
                except (RuntimeError, OSError, TypeError, ValueError) as exc:
                    logger.warning("Scheduled reminder TTS failed for schedule=%s: %s", schedule.id, exc)

            _raise_if_stopped()

            # user_requested: this row exists because the user asked to be
            # reminded at this moment (#4790), so it is delivered now rather
            # than parked in the push queue, and quiet hours does not swallow
            # it. Without that the reminder reached the user through nothing at
            # all on a desktop-only install.
            result = await deliver_notification_handler(
                message=message,
                channel=str(args.get("channel") or "") or None,
                user_id=schedule.user_id,
                metadata={"schedule_id": schedule.id, "spoken": spoken},
                user_requested=True,
            )
            return _tool_result_to_schedule_result(result)

        raise RuntimeError("Scheduled action has unsupported structured tool: %s" % (tool or "unknown"))

    async def _dispatch_playback_stop(self, schedule: Schedule, args: dict[str, Any]) -> dict[str, Any]:
        """Stop playback for a structured scheduler action."""
        executor = getattr(self._intent_pipeline, "_command_executor", None)
        execute = getattr(executor, "execute_command", None)
        if callable(execute):
            result = await execute("stop", {})
            ok = bool(result.get("success")) if isinstance(result, dict) else False
            return {
                "ok": ok,
                "message": result.get("message", "Playback stop completed") if isinstance(result, dict) else "",
                "data": {
                    "schedule_id": schedule.id,
                    "tool": "playback",
                    "action": "stop",
                    "reason": args.get("reason"),
                    "result": result,
                },
            }

        music = getattr(self._intent_pipeline, "music", None)
        stop = getattr(music, "stop", None)
        if not callable(stop):
            raise RuntimeError("Scheduled playback stop could not run (music controller unavailable)")
        result = stop()
        if inspect.isawaitable(result):
            result = await result
        return {
            "ok": True,
            "message": "Playback stop completed",
            "data": {
                "schedule_id": schedule.id,
                "tool": "playback",
                "action": "stop",
                "reason": args.get("reason"),
                "result": result,
            },
        }


def _schedule_result_fields(result: Any) -> dict[str, Any]:
    """Read a dispatch result as a dict.

    ``IntentPipeline.process`` returns a ``PipelineResult`` dataclass, while the
    structured actions return dicts. Reading only dicts marked every model-run
    schedule failed with an empty reason, whatever really happened.
    """
    if isinstance(result, dict):
        return result
    ok = getattr(result, "ok", None)
    if ok is None:
        return {"ok": False, "error": "the action returned no result"}
    return {"ok": bool(ok), "error": getattr(result, "error", None), "data": getattr(result, "data", None)}


def _own_speech_started(called_at: float) -> bool:
    """True when the voice started speaking after ``called_at`` (the words asked for then are playing).

    Reads the speaking state every engine reports (``diagnostics.wake_state_sync``):
    a reading in progress started before the call; words that got the voice once
    it was free started after it.
    """
    try:
        from diagnostics.wake_state_sync import get_state_sync_monitor

        tts = get_state_sync_monitor().get_sync_health().tts_state
        started = tts.speech_start_timestamp
        return bool(tts.is_speaking) and started is not None and started >= called_at
    except Exception:  # noqa: BLE001, RUF100 - a diagnostics read must never decide delivery
        return False


async def _say_when_voice_free(speak: Any, words: str, *, schedule_id: Any, deadline: float) -> bool:
    """Say ``words`` if the voice becomes free in time; True when they were said.

    Voice free: the words are said in full, as before. Still busy after
    ``_SPEECH_WAIT_S``: the call, which is only waiting for its turn, is dropped,
    one WARNING is logged, and False is returned so the caller shows the
    notification. The speech in progress is not interrupted and nothing is queued
    for later. An error from the engine itself reaches the caller as before.
    """
    called_at = time.time()
    budget = max(0.0, deadline - time.monotonic() - _DELIVERY_RESERVE_S)
    task = asyncio.ensure_future(speak(words))
    run = _CURRENT_RUN.get()
    if run is not None:
        # This run's own speech: a Stop cuts it (and only it).
        run.speech.append(task)
    done, _pending = await asyncio.wait({task}, timeout=min(_SPEECH_WAIT_S, budget))
    if not done and _own_speech_started(called_at):
        # The voice became free and these words are playing: let them finish.
        left = max(0.0, deadline - time.monotonic() - _DELIVERY_RESERVE_S)
        done, _pending = await asyncio.wait({task}, timeout=left)
    if done:
        task.result()
        return True
    started = _own_speech_started(called_at)
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)
    if started:
        logger.warning(
            "Schedule %s: speech ran past the time left and was stopped; delivered as a notification",
            schedule_id,
        )
    elif budget < 1.0:
        # The run itself used up the time (a long model turn before its reply).
        logger.warning(
            "Schedule %s: no time left to speak before the scheduler's limit; delivered as a notification",
            schedule_id,
        )
    else:
        logger.warning(
            "Schedule %s: the voice stayed busy for %.0fs; not spoken, delivered as a notification",
            schedule_id,
            time.time() - called_at,
        )
    return False


def _schedule_reply_text(result: dict[str, Any]) -> str:
    data = result.get("data")
    if not isinstance(data, dict) or data.get("queued"):
        return ""
    for key in ("response", "answer", "message"):
        value = data.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def _tool_result_to_schedule_result(result: Any) -> dict[str, Any]:
    """Convert a ToolResult-like object to the scheduler's result shape."""
    ok = bool(getattr(result, "ok", False))
    data = getattr(result, "data", None)
    error = getattr(result, "error", None)
    return {
        "ok": ok,
        "message": str(error or "") if not ok else "ok",
        "data": data if isinstance(data, dict) else {"result": data},
    }


# ---------------------------------------------------------------------------
# Singleton access
# ---------------------------------------------------------------------------


def get_scheduler_service(store: ScheduleStore | None = None) -> SchedulerService:
    """Return the process-wide SchedulerService singleton."""
    global _SERVICE_SINGLETON
    if _SERVICE_SINGLETON is None:
        with _SERVICE_LOCK:
            if _SERVICE_SINGLETON is None:
                _SERVICE_SINGLETON = SchedulerService(store=store)
    return _SERVICE_SINGLETON


def peek_scheduler_service() -> SchedulerService | None:
    """Return the scheduler singleton if one exists, without creating it."""
    return _SERVICE_SINGLETON


def reset_scheduler_service_for_tests() -> None:
    """Dispose of the singleton. For test suites only."""
    global _SERVICE_SINGLETON
    with _SERVICE_LOCK:
        _SERVICE_SINGLETON = None
