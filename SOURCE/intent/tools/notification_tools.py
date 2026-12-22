"""Agent tool handlers for user notifications."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from intent.tool_types import ToolResult
from intent.tools._schedule_time import parse_schedule_time
from services.scheduler.actions import decode_tool_action, describe_tool_action, encode_tool_action


def _resolve_user_id(user_id: str | None = None) -> str:
    if user_id:
        return user_id
    try:
        from core.user_context import get_current_user_id

        return get_current_user_id()
    except LookupError as exc:
        raise PermissionError(
            "Notification tool requires an explicit user_id or an authenticated request context"
        ) from exc


def _normalize_channel(channel: str | None) -> str | None:
    value = (channel or "").strip().lower()
    if not value:
        return None
    if value in {"phone", "text", "sms"}:
        return "sms"
    return value


def _sms_transport_configured() -> bool:
    """Whether a real SMS/text transport (e.g. Twilio) is wired up.

    None exists today: ``services/notifications/push_service.py`` has no
    SMS-specific delivery path, so a ``channel="sms"`` request just falls
    through to an OS toast / web-push notification and used to report
    ``notification_sent: True`` under the "sms" label -- delivering a desktop
    popup while claiming a text was sent (#2774). Fail closed instead of
    silently mislabeling the delivery channel.
    """
    return False


_NOW_WORDS = frozenset({"now", "right now", "immediately"})


def _means_now(when: str | None) -> bool:
    """True for a ``when`` that asks for delivery at once ("now")."""
    return " ".join(str(when or "").lower().split()).strip(" .!") in _NOW_WORDS


def _parse_when(when: str | None, *, now: datetime | None = None) -> datetime | None:
    """Parse `when` into an aware UTC datetime, or None if unparseable.

    Delegates to the shared ``alarm``/``notify`` parser (#2774) so "remind me
    tomorrow at 8am" schedules correctly instead of only understanding ISO
    timestamps and durations.
    """
    return parse_schedule_time(when, now=now)


async def notify_handler(
    message: str,
    when: str | None = None,
    channel: str | None = None,
    user_id: str = "",
) -> ToolResult:
    """Send or schedule a notification to the user."""
    body = " ".join((message or "").strip().split())
    if not body:
        return ToolResult(ok=False, data=None, error="Notification message cannot be empty.")

    uid = _resolve_user_id(user_id)
    normalized_channel = _normalize_channel(channel)

    # No SMS/text transport exists (#2774) -- fail closed up front rather than
    # scheduling a reminder that promises a text and can only ever deliver a
    # desktop/push notification (or nothing) when it fires.
    if normalized_channel == "sms" and not _sms_transport_configured():
        return ToolResult(
            ok=False,
            data={"message": body, "channel": normalized_channel},
            error=(
                "SMS/text delivery is not available: no SMS transport is configured. "
                "The message was not sent or scheduled as a text; use a different channel."
            ),
        )

    if _means_now(when):
        # "now" is a delivery time the model sends for a notification it wants
        # shown at once; it is not a time to schedule, and not unparseable.
        when = None
    scheduled_at = _parse_when(when)

    # A caller who supplied a delivery time expects the notification to be
    # SCHEDULED, not delivered now. If that time can't be parsed we must NOT
    # silently fall through to immediate delivery (that fires "remind me at 5pm"
    # instantly and reports it as a success). Surface the parse failure instead,
    # matching how the alarm tool rejects an unparseable time.
    if when and when.strip() and scheduled_at is None:
        return ToolResult(
            ok=False,
            data=None,
            error="Could not parse the notification time %r. Use ISO-8601 (e.g. "
            "'2026-03-22T17:00') or a duration like 'in 30 minutes'." % when,
        )

    if scheduled_at is not None:
        from services.scheduler.service import scheduled_run_refusal

        # Inside a fired scheduled command a reminder for later would be a new
        # schedule row made by an unattended run (the live loop); one sent now is not.
        refused = scheduled_run_refusal("notify with a time")
        if refused is not None:
            return ToolResult(ok=False, data=None, error=refused)
        try:
            from services.scheduler.service import get_scheduler_service

            scheduler = get_scheduler_service()
            action = encode_tool_action(
                "notify",
                {
                    "message": body,
                    "channel": normalized_channel,
                },
            )
            schedule_id = scheduler.add(
                uid,
                label="Notification",
                action=action,
                one_shot_at=scheduled_at.isoformat(),
            )
            return ToolResult(
                ok=True,
                data={
                    "notification_scheduled": True,
                    "schedule_id": schedule_id,
                    "message": body,
                    "channel": normalized_channel,
                    "when": scheduled_at.isoformat(),
                },
            )
        except Exception as exc:
            return ToolResult(ok=False, data=None, error="notify schedule failed: %s" % exc)

    return await deliver_notification_handler(body, channel=normalized_channel, user_id=uid)


# Scheduler rows owned by another always-loaded tool, which lists them itself.
_OTHER_LISTED_TOOLS = frozenset({"notify", "alarm", "timer"})


def _reminder_status(schedule: Any) -> str:
    """pending (will still fire), finished (a one-time reminder that already fired) or disabled."""
    if bool(getattr(schedule, "enabled", False)):
        return "pending"
    if getattr(schedule, "one_shot_at", None) and int(getattr(schedule, "run_count", 0) or 0) > 0:
        return "finished"
    return "disabled"


def _scheduled_task_entry(schedule: Any) -> dict[str, Any]:
    cron_expr = getattr(schedule, "cron_expr", None)
    return {
        "schedule_id": schedule.id,
        "label": schedule.label,
        "action": describe_tool_action(str(getattr(schedule, "action", "") or ""), schedule.label),
        "repeats": "cron %s" % cron_expr if cron_expr else "once",
        "next_run_at": schedule.next_run_at,
        "enabled": bool(schedule.enabled),
        "last_status": schedule.last_status,
    }


async def list_notify_reminders_handler(enabled_only: bool = True, user_id: str = "") -> ToolResult:
    """List reminders created through notify, plus the user's other scheduled tasks.

    Reminders and scheduled tasks are rows of one store. Asked "list my
    scheduled tasks", the model reached for this always-loaded tool, which
    showed reminders only, so a weekday 7am task did not exist as far as the
    answer went (1.0.5 build 10 laptop, bug 12; reproduced 2026-11-12). The
    same read now returns both, each under its own key.

    Pending alarms are returned too. "Set a reminder to stretch in 2 hours" can
    be stored through the alarm tool, and a list without it answered "you have
    no reminders" while one was still going to ring (final 1.0.5 check).
    """
    uid = _resolve_user_id(user_id)
    try:
        from services.scheduler.service import get_scheduler_service

        scheduler = get_scheduler_service()
        schedules = scheduler.list_schedules(uid, enabled_only=enabled_only)
        reminders: list[dict[str, Any]] = []
        scheduled_tasks: list[dict[str, Any]] = []
        alarms: list[dict[str, Any]] = []
        for schedule in schedules:
            decoded = decode_tool_action(str(getattr(schedule, "action", "") or ""))
            if not decoded or decoded.get("tool") not in _OTHER_LISTED_TOOLS:
                scheduled_tasks.append(_scheduled_task_entry(schedule))
                continue
            if decoded.get("tool") == "alarm" and bool(schedule.enabled):
                alarms.append({"alarm_id": schedule.id, "label": schedule.label, "next_run_at": schedule.next_run_at})
            if decoded.get("tool") != "notify":
                continue

            args = decoded.get("args")
            notify_args = args if isinstance(args, dict) else {}
            message = str(notify_args.get("message") or schedule.label)
            channel = notify_args.get("channel")
            reminders.append(
                {
                    "schedule_id": schedule.id,
                    "message": message,
                    "channel": channel if isinstance(channel, str) and channel else None,
                    "when": schedule.one_shot_at or schedule.next_run_at,
                    "next_run_at": schedule.next_run_at,
                    "enabled": bool(schedule.enabled),
                    "status": _reminder_status(schedule),
                    "last_status": schedule.last_status,
                    "created_at": schedule.created_at,
                }
            )

        pending = sum(1 for item in reminders if item["status"] == "pending")
        data: dict[str, Any] = {
            "count": len(reminders),
            "pending_count": pending,
            "reminders": reminders,
            "scheduled_task_count": len(scheduled_tasks),
            "scheduled_tasks": scheduled_tasks,
        }
        if alarms:
            data["alarms"] = alarms
            data["alarms_note"] = "These will also go off. Cancel one with the alarm tool, by alarm_id."
        if len(reminders) > pending:
            data["note"] = (
                "Reminders with status finished or disabled are history: they will not fire again. "
                "Do not present them as upcoming."
            )
        return ToolResult(ok=True, data=data)
    except Exception as exc:
        return ToolResult(ok=False, data=None, error="list_notify_reminders failed: %s" % exc)


async def delete_notify_reminder_handler(reminder: str, user_id: str = "") -> ToolResult:
    """Delete one reminder by its schedule id or by words from its message.

    Reminders are the only rows this reaches, so a slip cannot remove an alarm
    or a scheduled job. Finished and disabled reminders count: Solo has no other
    tool that can clear them.
    """
    ref = " ".join(str(reminder or "").split())
    if not ref:
        return ToolResult(ok=False, data=None, error="Say which reminder to delete: its id or its words.")
    uid = _resolve_user_id(user_id)
    listed = await list_notify_reminders_handler(enabled_only=False, user_id=uid)
    if not listed.ok:
        return listed
    reminders = listed.data["reminders"]
    matches = [item for item in reminders if str(item["schedule_id"]) == ref]
    if not matches:
        matches = [item for item in reminders if ref.lower() in str(item["message"]).lower()]
    if not matches:
        alarms = [
            item
            for item in listed.data.get("alarms", [])
            if str(item["alarm_id"]) == ref or ref.lower() in str(item["label"]).lower()
        ]
        if alarms:
            options = "; ".join("alarm_id %s: %s" % (item["alarm_id"], item["label"]) for item in alarms)
            return ToolResult(
                ok=False,
                data=None,
                error="No reminder matches %r, but this is set as an alarm: %s. Cancel it with the alarm tool."
                % (ref, options),
            )
        return ToolResult(ok=False, data=None, error="No reminder matches %r." % ref)
    if len(matches) > 1:
        options = "; ".join("id %s: %s" % (item["schedule_id"], item["message"]) for item in matches)
        return ToolResult(ok=False, data=None, error="More than one reminder matches. Pick an id: %s" % options)
    target = matches[0]
    try:
        from services.scheduler.service import get_scheduler_service

        deleted = await get_scheduler_service().delete_async(uid, int(target["schedule_id"]))
    except Exception as exc:
        return ToolResult(ok=False, data=None, error="delete_notify_reminder failed: %s" % exc)
    if not deleted:
        return ToolResult(ok=False, data=None, error="Reminder %s was not deleted." % target["schedule_id"])
    return ToolResult(
        ok=True,
        data={"deleted": True, "schedule_id": target["schedule_id"], "message": target["message"]},
    )


async def deliver_notification_handler(
    message: str,
    channel: str | None = None,
    user_id: str = "",
    metadata: dict[str, Any] | None = None,
    user_requested: bool = False,
) -> ToolResult:
    """Deliver a notification immediately through the notification service.

    ``user_requested`` is set by the scheduler when a reminder the user
    personally scheduled comes due (#4790). It makes the push service deliver
    now instead of parking the notification in the background queue, and stops
    quiet hours from deferring a notification the user asked to receive at this
    exact time. See ``PushNotificationService.send``.
    """
    body = " ".join((message or "").strip().split())
    if not body:
        return ToolResult(ok=False, data=None, error="Notification message cannot be empty.")

    uid = _resolve_user_id(user_id)
    normalized_channel = _normalize_channel(channel)

    # No SMS/text transport exists (#2774): without this, a "sms" request
    # falls through to an OS toast / web-push notification below and reports
    # `notification_sent: True` under the "sms" label -- a false success that
    # tells the caller a text was sent when only a desktop popup fired.
    if normalized_channel == "sms" and not _sms_transport_configured():
        return ToolResult(
            ok=False,
            data={"notification_sent": False, "message": body, "channel": normalized_channel},
            error=(
                "SMS/text delivery is not available: no SMS transport is configured. "
                "The message was not sent as a text."
            ),
        )

    priority = "high" if normalized_channel == "sms" else "normal"
    try:
        from services.notifications.push_service import get_push_service

        svc = get_push_service()
        queue_size_before = int(getattr(svc, "queue_size", 0) or 0)
        sent = await svc.send(
            body,
            priority=priority,
            channel=normalized_channel,
            user_id=uid,
            title="Viola Notification",
            metadata={
                "tool": "notify",
                "delivery_channel": normalized_channel,
                **(metadata or {}),
            },
            user_requested=user_requested,
        )
        if sent:
            queue_size = int(getattr(svc, "queue_size", 0) or 0)
            # `sent=True` only tells us the push service ACCEPTED the
            # notification -- for NORMAL priority (and HIGH under throttle),
            # PushNotificationService.send() always just enqueues it and
            # `_queue_loop` delivers it later (and can still drop it on
            # dedup/throttle/staleness). A grown queue means "queued", not
            # "delivered right now" -- report that honestly instead of
            # claiming delivery just because enqueueing succeeded (#2774).
            queued_now = queue_size > queue_size_before
            quiet_hours_queued = False
            if queued_now:
                try:
                    queue = list(getattr(svc, "_queue", []) or [])
                    for notification in reversed(queue):
                        if (
                            getattr(notification, "message", None) == body
                            and getattr(notification, "user_id", None) == uid
                            and isinstance(getattr(notification, "metadata", None), dict)
                            and notification.metadata.get("quiet_hours_queued") is True
                        ):
                            quiet_hours_queued = True
                            break
                except (AttributeError, TypeError):
                    quiet_hours_queued = False

            if quiet_hours_queued:
                return ToolResult(
                    ok=True,
                    data={
                        "notification_sent": False,
                        "notification_queued": True,
                        "notification_deferred": True,
                        "quiet_hours_queued": True,
                        "defer_reason": "quiet_hours",
                        "message": body,
                        "channel": normalized_channel,
                        "priority": priority,
                        "queue_size": queue_size,
                    },
                )
            if queued_now:
                return ToolResult(
                    ok=True,
                    data={
                        "notification_sent": False,
                        "notification_queued": True,
                        "message": body,
                        "channel": normalized_channel,
                        "priority": priority,
                        "queue_size": queue_size,
                    },
                )
            return ToolResult(
                ok=True,
                data={
                    "notification_sent": True,
                    "notification_queued": False,
                    "message": body,
                    "channel": normalized_channel,
                    "priority": priority,
                    "queue_size": queue_size,
                },
            )
        return ToolResult(
            ok=False,
            data={
                "notification_sent": False,
                "message": body,
                "channel": normalized_channel,
            },
            error="Notification could not be delivered by any configured channel.",
        )
    except Exception as exc:
        return ToolResult(ok=False, data=None, error="notify delivery failed: %s" % exc)


__all__ = ["deliver_notification_handler", "list_notify_reminders_handler", "notify_handler"]
