"""Shell command tool for the agent.

Provides a ``run_command`` tool that executes shell commands after
command-language-aware validation, a per-command length cap, dedicated
audit logging, and explicit permission classification.
"""

from __future__ import annotations

import asyncio
import datetime
import fnmatch
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Literal

from core.logging_config import get_logger
from core.platform import get_logs_dir
from core.subprocess_env import is_code_injection_env_key
from intent.log_redaction import redact_diagnostic_payload
from intent.permissions.shell_safety import (
    ShellName,
    ShellSafetyDecision,
    executable_name,
    split_command_segments,
    validate_shell_command,
)
from intent.tool_types import ToolResult
from intent.sensitive_values import clip_for_log

logger = get_logger(__name__)

_MAX_OUTPUT_CHARS = 4000
_MAX_COMMAND_LENGTH = 500
_DEFAULT_TIMEOUT = 30.0
_MAX_TIMEOUT = 120.0

# Viola project root (two levels up from intent/tools/shell.py)
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

_SENSITIVE_ENV_PATTERNS = (
    # Generic credential suffixes
    "*_API_KEY",
    "*_TOKEN",
    "*_SECRET",
    "*_PASSWORD",
    "*_PASS",
    "*_PRIVATE_KEY*",
    "*_REFRESH_TOKEN",
    "*_ACCESS_TOKEN",
    "*_CLIENT_SECRET",
    "*_WEBHOOK_SECRET",
    "*SECRET_KEY*",
    "*SECRET_ACCESS_KEY*",
    "*ACCESS_KEY_ID*",
    "*DATABASE_URL*",
    "*DATABASE_DSN*",
    "*POSTGRES_DSN*",
    "*CONNECTION_STRING*",
    # Known provider prefixes (catches all related credentials regardless of suffix)
    "OPENAI_*",
    "ANTHROPIC_*",
    "GOOGLE_*",
    "GROQ_*",
    "CEREBRAS_*",
    "DEEPSEEK_*",
    "XAI_*",
    "PERPLEXITY_*",
    "OPENROUTER_*",
    "MISTRAL_*",
    "COHERE_*",
    "STRIPE_*",
    "BTCPAY_*",
    "TWILIO_*",
    "TELNYX_*",
    "RESEND_*",
    "PUSHOVER_*",
    "PAGERDUTY_*",
    "CLOUDFLARE_*",
    "SUPABASE_*",
    "GOTRUE_*",
    "R2_*",
    "AWS_*",
    "GCS_*",
    "AZURE_*",
    "DROPBOX_*",
    "GITHUB_*",
    "GITLAB_*",
    "VERCEL_*",
    "NETLIFY_*",
    "FLY_*",
    "RENDER_*",
    "HEROKU_*",
    "SENTRY_*",
    "DATADOG_*",
    "DD_*",
    "NEWRELIC_*",
    "SPOTIFY_*",
    "YOUTUBE_*",
    # Viola-specific credential prefixes
    "VIOLA_AUTH_*",
    "VIOLA_JWT_*",
    "VIOLA_SECURITY_*",
    "VIOLA_ADMIN_*",
    "VIOLA_GOOGLE_*",
    "VIOLA_SPOTIFY_*",
    "VIOLA_APPLE_*",
    "VIOLA_OPENAI_*",
    "VIOLA_ANTHROPIC_*",
    "VIOLA_STRIPE_*",
    "VIOLA_BTCPAY_*",
    "VIOLA_TELNYX_*",
    "VIOLA_RESEND_*",
    "VIOLA_PUSHOVER_*",
    "VIOLA_PAGERDUTY_*",
    "VIOLA_CLOUDFLARE_*",
    "VIOLA_WAKEWORD_*",
    "VIOLA_APP_DATABASE_*",
    "VIOLA_DATABASE_*",
    "VIOLA_MIGRATION_DATABASE_*",
    "VIOLA_GOTRUE_DATABASE_*",
    "VIOLA_ALERT_*",
    "VIOLA_EXTERNAL_MONITOR_TOKEN",
    "VIOLA_API_KEY",
    "VIOLA_OPS_*",
    "POSTGRES_*",
    "PG*PASSWORD",
)

# Specific env names always stripped regardless of pattern matching above.
# Use this for vars whose names do not fit the credential suffix convention.
_SENSITIVE_ENV_EXACT = frozenset(
    {
        "AWS_ACCESS_KEY_ID",
        "AWS_SECRET_ACCESS_KEY",
        "AWS_SESSION_TOKEN",
        "R2_ACCESS_KEY_ID",
        "R2_SECRET_ACCESS_KEY",
        "GCS_SERVICE_ACCOUNT_KEY",
        "DATABASE_URL",
        "POSTGRES_PASSWORD",
        "VIOLA_DATABASE_URL",
        "VIOLA_MIGRATION_DATABASE_URL",
        "VIOLA_GOTRUE_DATABASE_URL",
        "VIOLA_APP_DATABASE_PASSWORD",
        "GOTRUE_DB_PASSWORD",
        "GOTRUE_JWT_SECRET",
        "GOTRUE_SMTP_PASS",
        "GOTRUE_SMTP_USER",
        "GOTRUE_WEBHOOK_SECRET",
        "GOTRUE_EXTERNAL_GOOGLE_SECRET",
        "VIOLA_SMTP_PASS",
        "VIOLA_SMTP_USER",
        "VIOLA_BTCPAY_API_KEY",
        "VIOLA_BTCPAY_WEBHOOK_SECRET",
        "VIOLA_BTCPAY_STORE_ID",
        "VIOLA_STRIPE_SECRET_KEY",
        "VIOLA_STRIPE_PUBLISHABLE_KEY",
        "VIOLA_STRIPE_WEBHOOK_SECRET",
        "VIOLA_JWT_SECRET",
        "VIOLA_JWT_SECRET_PREVIOUS",
        "VIOLA_SECURITY_TOKEN_SECRET",
        "VIOLA_SECURITY_API_KEY",
        "VIOLA_API_KEY",
        "VIOLA_ADMIN_TOKEN",
        "VIOLA_ALERT_TELEGRAM_BOT_TOKEN",
        "VIOLA_ALERT_WEBHOOK_URL",
        "VIOLA_PAGERDUTY_ROUTING_KEY",
        "VIOLA_PUSHOVER_APP_TOKEN",
        "VIOLA_PUSHOVER_USER_KEY",
        "VIOLA_CLOUDFLARE_EMAIL_API_TOKEN",
        "VIOLA_EXTERNAL_MONITOR_TOKEN",
        "VIOLA_WAKEWORD_SERVICE_KEY",
        "VIOLA_TELNYX_API_KEY",
        "VIOLA_TELNYX_MESSAGING_PROFILE_ID",
        "VIOLA_RESEND_API_KEY",
        "VIOLA_TRAINING_UPLOAD_ENDPOINT",
        "VIOLA_APPLE_PRIVATE_KEY_PATH",
        "VIOLA_APPLE_TEAM_ID",
        "VIOLA_APPLE_KEY_ID",
        "VIOLA_APPLE_CLIENT_ID",
        "VIOLA_GOOGLE_CLIENT_SECRET",
        "VIOLA_GOOGLE_CLIENT_ID",
        "VIOLA_GOOGLE_API_KEY",
        "VIOLA_SPOTIFY_CLIENT_ID",
        "VIOLA_SPOTIFY_CLIENT_SECRET",
        "SPOTIFY_DEVICE_ID",
        "SPOTIFY_REFRESH_TOKEN",
        "OPENAI_API_KEY",
        "VIOLA_OPENAI_API_KEY",
        "VIOLA_ANTHROPIC_API_KEY",
        "ANTHROPIC_API_KEY",
    }
)


def sanitized_env() -> dict[str, str]:
    """Return a copy of os.environ with sensitive credential keys stripped.

    Strips three classes of variables before exposing the environment to
    untrusted subprocesses (shell tool, self-management restart, spawned
    workers): exact names known to carry secrets, glob patterns covering
    third-party SDK conventions, and Viola's own ``VIOLA_*`` credential
    prefixes. The default is "deny when in doubt" — a leaked secret in a
    tool stdout is much more expensive than a subprocess that can't read a
    config value.
    """

    env = os.environ.copy()
    keys_to_remove = [
        k
        for k in env
        if (
            (normalized_key := str(k).upper()) in _SENSITIVE_ENV_EXACT
            or any(fnmatch.fnmatch(normalized_key, pat) for pat in _SENSITIVE_ENV_PATTERNS)
            or is_code_injection_env_key(k)
        )
    ]
    for key in keys_to_remove:
        del env[key]
    return env


# Keep audit output in the configured runtime boundary, including composed CI
# lanes and read-only installs. The canonical resolver retains local-dev defaults.
_SHELL_LOG_DIR = get_logs_dir()
_SHELL_LOG_FILE = _SHELL_LOG_DIR / "shell_commands.log"


def _extract_executable(token: str) -> str:
    """Normalize an executable token: strip path prefix and .exe suffix."""

    return executable_name(token)


def _split_command_segments(command: str) -> list[str]:
    """Split a command string into parser-level command segments."""

    return split_command_segments(command, _infer_shell(command, None))


def _is_denied(command: str) -> str | None:
    """Return a human-readable denial or permission reason, if not auto-allowed."""

    decision = validate_shell_command(command, _infer_shell(command, None), str(_PROJECT_ROOT), "default")
    if decision.behavior == "allow":
        return None
    if decision.behavior == "ask":
        return "Command blocked pending shell permission: %s" % (
            decision.required_permission or decision.normalized_command
        )
    return "Command blocked by shell safety policy: %s" % (decision.reason or "denied")


def _infer_shell(command: str, shell: str | None) -> ShellName:
    """Infer the command language used for safety validation."""

    if shell:
        lower = shell.lower()
        if lower in {"powershell", "pwsh"}:
            return "powershell"
        if lower in {"cmd", "cmd.exe"}:
            return "cmd"
        return "bash"

    first_exe = _extract_executable(_first_token(command))
    if _looks_like_powershell(command, first_exe):
        return "powershell"
    if "$" in command or "`" in command:
        return "bash"
    if sys.platform == "win32":
        return "cmd"
    return "bash"


def _first_token(command: str) -> str:
    stripped = command.strip()
    if not stripped:
        return ""
    if stripped[0] in {'"', "'"}:
        end = stripped.find(stripped[0], 1)
        return stripped[1:end] if end > 0 else stripped[1:]
    return stripped.split(None, 1)[0]


def _looks_like_powershell(command: str, first_exe: str) -> bool:
    if first_exe in {"powershell", "pwsh"}:
        return False
    return (
        first_exe.startswith("get-")
        or first_exe.startswith("select-")
        or first_exe.startswith("set-")
        or first_exe in {"cat", "gci", "gc", "gps", "ls", "pwd", "test-path", "type", "write-output", "where-object"}
        or "$env:" in command
    )


def _requires_shell_interpretation(command: str, shell: ShellName) -> bool:
    if shell == "powershell":
        return True
    if shell == "cmd" and _extract_executable(_first_token(command)) in {"dir", "echo", "type", "ver"}:
        return True
    return len(_split_command_segments(command)) > 1


def _split_windows_words(command: str) -> list[str]:
    """Split a command line the way a Windows program receives it.

    Double quotes group and are not part of the argument; backslash-quote is a
    literal quote. ``shlex`` in non-POSIX mode kept the quotes, and Windows then
    passed them on: ``python "C:/a/primes.py"`` looked for a file whose name
    starts with a quote and exited 2, though the same line works in a normal
    shell (1.0.5 laptop K1).
    """
    words: list[str] = []
    current: list[str] = []
    quoted = False
    started = False
    for char in command:
        if char == '"':
            if current and current[-1] == "\\":
                current[-1] = '"'
            else:
                quoted = not quoted
                started = True
        elif char.isspace() and not quoted:
            if started:
                words.append("".join(current))
                current = []
                started = False
        else:
            current.append(char)
            started = True
    if quoted:
        raise ValueError("No closing quotation")
    if started:
        words.append("".join(current))
    return words


def _argv_for_direct_run(command: str, shell: ShellName) -> list[str]:
    """Split a command for running without a shell, into what the program should receive."""
    if shell == "bash":
        return shlex.split(command, posix=True)
    return _split_windows_words(command)


def _decision_payload(decision: ShellSafetyDecision) -> dict[str, str | bool | None]:
    return {
        "behavior": decision.behavior,
        "normalized_command": decision.normalized_command,
        "shell": decision.shell,
        "cwd": decision.cwd,
        "read_only": decision.read_only,
        "reason": decision.reason,
        "required_permission": decision.required_permission,
    }


def _audit_log(
    command: str,
    working_directory: str,
    exit_code: int | None,
    *,
    blocked: bool = False,
    status_override: str | None = None,
) -> bool:
    """Append an entry to the shell command audit log."""

    try:
        _SHELL_LOG_DIR.mkdir(parents=True, exist_ok=True)
        ts = datetime.datetime.now(tz=datetime.UTC).isoformat()
        status = status_override or ("BLOCKED" if blocked else ("OK" if exit_code == 0 else "FAIL(%s)" % exit_code))
        safe_cwd = _redact_shell_log_value(working_directory)
        safe_command = _redact_shell_log_value(command)
        line = "[%s] %s | cwd=%s | cmd=%s\n" % (ts, status, safe_cwd, safe_command)
        with open(_SHELL_LOG_FILE, "a", encoding="utf-8") as file:
            file.write(line)
        return True
    except OSError:
        logger.debug("Could not write shell audit log")
        return False


def _redact_shell_log_value(value: str) -> str:
    """Redact secrets and low-ambiguity PII before writing shell audit logs."""

    return str(redact_diagnostic_payload(str(value or "")))


# Words that mark a read of secrets (keys, passwords, tokens, browser and
# credential stores). A read-only command naming any of them still asks.
_SENSITIVE_READ_RE = re.compile(
    r"ssh|\.aws|gnupg|\bgpg\b|credential|passw|secret|token|\bkeys?\b|\.key\b|\.pem\b|id_rsa|id_ed25519"
    r"|\.env\b|netrc|npmrc|pypirc|wallet|cookie|vault|keychain|keystore|login data|cmdkey|vaultcmd"
    r"|\bdpapi\b|\bsam\b|system32[\\/]config\b",
    re.IGNORECASE,
)


_WINDOWS_HOME_VARIABLE_RE = re.compile(r"\$\{HOME\}|\$HOME\b|\$env:USERPROFILE\b", re.IGNORECASE)


def _with_windows_home_written_out(command: str) -> str:
    """Write out the home folder where a model used a POSIX or PowerShell variable.

    Windows runs a plain command in cmd.exe, which does not know ``$HOME``. So
    ``dir "$HOME/Desktop"`` asked for confirmation (``$`` looks like bash), then
    found nothing, and each new spelling the model tried asked again: "run dir on
    my desktop" looped on confirmations at Symphony.
    """
    if sys.platform != "win32" or "$" not in command:
        return command
    return _WINDOWS_HOME_VARIABLE_RE.sub(lambda _match: str(Path.home()), command)


def is_read_only_command(command: object, working_directory: object = "") -> bool:
    """True when the shell safety parser proves the command only reads.

    ``echo``, ``dir``, ``pwd``, ``git status`` and the like change nothing,
    so they run without a confirmation (founder rule: confirm only at
    crucial moments). Anything the parser cannot prove read-only, or that is
    too long to run, keeps the confirmation. Fails closed on any error.
    """
    text, _replaced = _with_real_user_folders(str(command or "").strip())
    text = _with_windows_home_written_out(text)
    working_directory = _real_working_directory(str(working_directory or ""))
    if not text or len(text) > _MAX_COMMAND_LENGTH:
        return False
    if _SENSITIVE_READ_RE.search(text):
        # Reading keys, passwords or tokens is never "harmless": the file
        # tools refuse those paths, so the shell must at least ask.
        return False
    try:
        cwd = str(working_directory or "").strip() or _default_working_directory()
        decision = validate_shell_command(text, _infer_shell(text, None), cwd, "default")
    except Exception:  # noqa: BLE001, RUF100 - an unparseable command keeps its confirmation
        return False
    return decision.behavior == "allow" and bool(decision.read_only)


_IS_WINDOWS = sys.platform == "win32"
_USER_FOLDER_NAMES = ("Desktop", "Documents", "Downloads", "Pictures", "Music", "Videos")
_HOME_SPELLINGS = r"%USERPROFILE%|%HOMEDRIVE%%HOMEPATH%|\$env:USERPROFILE|\$\{HOME\}|\$HOME|~"


def _with_real_user_folders(text: str) -> tuple[str, dict[str, str]]:
    """Point home-based user folders at the real ones, on Windows.

    "On my desktop" became ``%USERPROFILE%\\Desktop`` in a command, but OneDrive
    can move the Desktop, so an approved ``mkdir`` would make a folder the user
    never sees. Each spelling of home plus a user folder is replaced by the
    Windows known folder, only when that is somewhere else. A path with spaces
    is replaced only inside quotes, so the command keeps its words. Returns the
    new text and what was replaced.
    """
    if not _IS_WINDOWS or not text:
        return text, {}
    from intent.tools.filesystem import user_known_folder

    try:
        home = Path.home()
    except (OSError, RuntimeError):
        return text, {}
    pattern = re.compile(
        r"(?<![\w%%$~])(?:%s|%s)[\\/](%s)(?=$|[\\/\"'\s])"
        % (_HOME_SPELLINGS, re.escape(str(home)), "|".join(_USER_FOLDER_NAMES)),
        re.IGNORECASE,
    )
    replaced: dict[str, str] = {}

    def real_folder(match: re.Match[str]) -> str:
        real = user_known_folder(match.group(1))
        if real is None or str(real).lower() == str(home / match.group(1)).lower():
            return match.group(0)
        quoted = match.start() > 0 and text[match.start() - 1] == '"'
        if " " in str(real) and not quoted:
            return match.group(0)
        replaced[match.group(0)] = str(real)
        return str(real)

    return pattern.sub(real_folder, text), replaced


def _real_working_directory(working_directory: str) -> str:
    """A working folder named "Desktop" or "~/Desktop" means the real one."""
    text, _replaced = _with_real_user_folders(str(working_directory or "").strip())
    if _IS_WINDOWS and text.lower() in {name.lower() for name in _USER_FOLDER_NAMES}:
        from intent.tools.filesystem import user_known_folder

        real = user_known_folder(text)
        if real is not None:
            return str(real)
    return text


_SCRIPT_RUNNERS = frozenset({"python", "python3", "py", "node"})
_SCRIPT_SUFFIXES = frozenset({".py", ".pyw", ".js", ".mjs", ".cjs"})
_SHELL_SYNTAX_CHARS = frozenset("|&;<>^%$`\n\r")


def script_run_target(command: object, working_directory: object = "") -> Path | None:
    """The script file a plain ``python primes.py`` command runs, else None.

    Only one interpreter running one existing script file: no pipes, chaining,
    redirection, variables, ``-c`` or ``-m``. Anything else returns None and
    stays a plain shell command to every gate. Fails closed on any error.
    """
    text, _replaced = _with_real_user_folders(str(command or "").strip())
    working_directory = _real_working_directory(str(working_directory or ""))
    if not text or len(text) > _MAX_COMMAND_LENGTH or _SHELL_SYNTAX_CHARS & set(text):
        return None
    try:
        shell = "cmd" if sys.platform == "win32" else "bash"
        argv = _argv_for_direct_run(text, shell)
        if len(argv) < 2 or executable_name(argv[0]) not in _SCRIPT_RUNNERS or argv[1].startswith("-"):
            return None
        script = Path(argv[1]).expanduser()
        if not script.is_absolute():
            script = Path(str(working_directory or "").strip() or _default_working_directory()) / script
        script = script.resolve()
        if script.suffix.lower() not in _SCRIPT_SUFFIXES or not script.is_file():
            return None
    except (OSError, RuntimeError, ValueError):
        return None
    return script


def _default_working_directory() -> str:
    """Where a command runs when the model names no folder: the user's home.

    It used to be Viola's own folder, which on an installed build is the
    program directory, so "dir" or a relative path answered about Viola's
    install instead of the user's files.
    """
    try:
        home = Path.home()
        if home.is_dir():
            return str(home)
    except (OSError, RuntimeError):
        pass
    return str(_PROJECT_ROOT)


def _run_process_blocking(
    command: str,
    argv: list[str] | None,
    cwd: str,
    env: dict[str, str],
    timeout: float,
) -> tuple[int, bytes, bytes]:
    """Run one command to completion on the calling (worker) thread.

    ``subprocess.run`` kills the child when ``timeout`` expires and re-raises
    ``TimeoutExpired``. No console window is opened on Windows.
    """
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0
    completed = subprocess.run(  # noqa: S603, RUF100 - validated by validate_shell_command and confirmed by the user
        command if argv is None else argv,
        shell=argv is None,  # noqa: S602, RUF100 - same: shell syntax was validated before this point
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        cwd=cwd,
        env=env,
        timeout=timeout,
        check=False,
        creationflags=creationflags,
    )
    return completed.returncode, completed.stdout or b"", completed.stderr or b""


async def run_command(
    command: str,
    timeout: float = _DEFAULT_TIMEOUT,
    working_directory: str = "",
    shell: Literal["bash", "powershell", "cmd"] | None = None,
    permission_mode: str = "default",
) -> ToolResult:
    """Execute a shell command and return its output.

    Args:
        command: Shell command to execute (max 500 chars).
        timeout: Timeout in seconds (default 30, max 120).
        working_directory: Directory to run in (defaults to Viola project root).
        shell: Optional explicit command language for validation/execution.
        permission_mode: Claude-style permission mode for non-read-only commands.
    """

    command, user_folders = _with_real_user_folders(command)
    command = _with_windows_home_written_out(command)
    working_directory = _real_working_directory(working_directory)
    if len(command) > _MAX_COMMAND_LENGTH:
        return ToolResult(
            ok=False,
            error="Command exceeds maximum length of %d characters" % _MAX_COMMAND_LENGTH,
        )

    if working_directory:
        # A relative folder is relative to where commands run, not to Viola's own.
        cwd = (Path(_default_working_directory()) / Path(working_directory).expanduser()).resolve()
        if not cwd.is_dir():
            return ToolResult(ok=False, error="Working directory does not exist: %s" % cwd)
        cwd_str = str(cwd)
    else:
        cwd_str = _default_working_directory()

    timeout = min(max(float(timeout), 1.0), _MAX_TIMEOUT)
    decision = validate_shell_command(command, _infer_shell(command, shell), cwd_str, permission_mode)
    if decision.behavior != "allow":
        logger.warning("Denied shell command: %s", _redact_shell_log_value(clip_for_log(command, 100)))
        _audit_log(command, cwd_str, exit_code=None, blocked=True)
        # S9-14: surface ``ask`` as the canonical Claude permission-prompt
        # signal — callers (agent loop, MCP approval bridge) can distinguish
        # "user needs to approve" from "policy denies" by inspecting
        # ``permission_behavior``. The error string keeps the legacy text so
        # existing model-visible diagnostics stay stable.
        if decision.behavior == "ask":
            error = "Command blocked pending shell permission: %s" % (
                decision.required_permission or decision.normalized_command
            )
            data = {
                "shell_safety": _decision_payload(decision),
                "permission_behavior": "ask",
                "permission_rule": decision.required_permission or "",
                "reason": decision.reason or "",
            }
        else:
            error = "Command blocked by shell safety policy: %s" % (decision.reason or "denied")
            data = {
                "shell_safety": _decision_payload(decision),
                "permission_behavior": "deny",
                "reason": decision.reason or "",
            }
        return ToolResult(ok=False, error=error, data=data)

    env = sanitized_env()
    python_dir = str(Path(sys.executable).parent)
    path = env.get("PATH", "")
    if python_dir.lower() not in path.lower():
        env["PATH"] = python_dir + os.pathsep + path

    if not _audit_log(command, cwd_str, exit_code=None, status_override="STARTED"):
        return ToolResult(ok=False, error="Shell audit log unavailable; command was not executed")

    use_shell = _requires_shell_interpretation(command, decision.shell)
    proc: asyncio.subprocess.Process | None = None
    if decision.shell == "powershell":
        powershell_exe = "powershell.exe" if sys.platform == "win32" else "pwsh"
        argv: list[str] | None = [powershell_exe, "-NoProfile", "-NonInteractive", "-Command", command]
    elif use_shell:
        argv = None
    else:
        argv = _argv_for_direct_run(command, decision.shell)
    returncode: int | None = None

    try:
        try:
            if argv is None:
                proc = await asyncio.create_subprocess_shell(
                    command,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                    cwd=cwd_str,
                    env=env,
                )
            else:
                proc = await asyncio.create_subprocess_exec(
                    *argv,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                    cwd=cwd_str,
                    env=env,
                )
        except NotImplementedError:
            # The desktop runs its tools on a Windows selector event loop
            # (Qt integration), which cannot create subprocesses. Every
            # confirmed command then failed and the model asked to confirm a
            # new one, forever (1.0.5 laptop X8.1). Run it on a worker thread.
            returncode, stdout, stderr = await asyncio.to_thread(
                _run_process_blocking, command, argv, cwd_str, env, timeout
            )
        else:
            stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=timeout)
            returncode = proc.returncode
    except (TimeoutError, subprocess.TimeoutExpired):
        logger.warning("Shell command timed out after %.0fs: %s", timeout, _redact_shell_log_value(clip_for_log(command, 100)))
        if proc is not None:
            try:
                proc.kill()
            except ProcessLookupError:
                logger.debug("Timed-out process was already terminated")
        _audit_log(command, cwd_str, exit_code=None)
        return ToolResult(ok=False, error="Command timed out after %.0f seconds" % timeout)
    except OSError as exc:
        _audit_log(command, cwd_str, exit_code=None)
        return ToolResult(ok=False, error="Failed to execute command: %s" % exc)

    stdout_text = stdout.decode("utf-8", errors="replace") if stdout else ""
    stderr_text = stderr.decode("utf-8", errors="replace") if stderr else ""

    truncated = False
    if len(stdout_text) > _MAX_OUTPUT_CHARS:
        stdout_text = stdout_text[:_MAX_OUTPUT_CHARS] + "\n... [output truncated]"
        truncated = True
    if len(stderr_text) > _MAX_OUTPUT_CHARS:
        stderr_text = stderr_text[:_MAX_OUTPUT_CHARS] + "\n... [stderr truncated]"
        truncated = True

    returncode = returncode or 0
    _audit_log(command, cwd_str, exit_code=returncode)

    result_data = {
        "command": command,
        "normalized_command": decision.normalized_command,
        "shell": decision.shell,
        "read_only": decision.read_only,
        "permission_behavior": decision.behavior,
        "working_directory": cwd_str,
        "returncode": returncode,
        "stdout": stdout_text,
        "shell_safety": _decision_payload(decision),
    }
    if stderr_text:
        result_data["stderr"] = stderr_text
    if user_folders:
        # Tell the model where the folder really is, for the rest of the task.
        result_data["user_folders"] = user_folders

    return ToolResult(
        ok=returncode == 0,
        data=result_data,
        error=("Command failed with exit code %d" % returncode if returncode != 0 else None),
        truncated=truncated,
    )
