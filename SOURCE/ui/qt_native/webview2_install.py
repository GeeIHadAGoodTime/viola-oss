"""Adds Microsoft's WebView2 runtime to a PC that does not have it.

YouTube plays in WebView2. Windows 11 and current Windows 10 have it; on a PC
without it YouTube stops a song after about 40 seconds. Viola then fetches
Microsoft's small installer in the background, checks that Microsoft signed it,
and runs it for this user only (no administrator question). Nothing waits for
it, and a failure is tried again the next time Viola starts.
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
import threading
from collections.abc import Callable
from pathlib import Path

from core.logging_config import get_logger
from core.subprocess_utils import NO_WINDOW

logger = get_logger(__name__)

# Microsoft's permanent link to the "Evergreen Bootstrapper", about 2 MB.
_INSTALLER_URL = "https://go.microsoft.com/fwlink/p/?LinkId=2124703"
_MAX_BYTES = 20 * 1024 * 1024
_INSTALL_TIMEOUT_S = 15 * 60

_lock = threading.Lock()
_state = "idle"


def state() -> str:
    """"idle" (not needed or not started), "installing", "installed" or "failed"."""
    return _state


def ensure_installed(on_installed: Callable[[], None]) -> None:
    """Start adding WebView2 in the background, once per run of Viola.

    ``on_installed`` is called from the background thread when it worked.
    """
    global _state
    if sys.platform != "win32":
        return
    with _lock:
        if _state != "idle":
            return
        _state = "installing"
    threading.Thread(target=_run, args=(on_installed,), name="webview2-install", daemon=True).start()


def _run(on_installed: Callable[[], None]) -> None:
    global _state
    try:
        _install()
    except Exception:
        logger.warning("WebView2 could not be installed; music uses the built-in player", exc_info=True)
        _state = "failed"
        return
    logger.info("WebView2 is installed")
    _state = "installed"
    try:
        on_installed()
    except RuntimeError:  # Viola is closing and the player is already gone
        logger.debug("The player was gone before WebView2 was ready")


def _install() -> None:
    from ui.qt_native.webview2_player import runtime_version

    with tempfile.TemporaryDirectory(prefix="viola-webview2-", ignore_cleanup_errors=True) as folder:
        installer = Path(folder) / "MicrosoftEdgeWebview2Setup.exe"
        _download(installer)
        _require_microsoft_signature(installer)
        logger.info("Installing WebView2 from Microsoft")
        done = subprocess.run(
            [str(installer), "/silent", "/install"],
            timeout=_INSTALL_TIMEOUT_S,
            creationflags=NO_WINDOW,
            check=False,
        )
    # The installer's exit code is not the answer: it also reports an error when
    # another program was adding WebView2 at the same moment.
    if runtime_version() is None:
        raise RuntimeError(f"WebView2 is still missing after its installer ended with {done.returncode}")


def _download(target: Path) -> None:
    import httpx

    size = 0
    with httpx.stream("GET", _INSTALLER_URL, follow_redirects=True, timeout=30.0) as response:
        response.raise_for_status()
        with target.open("wb") as out:
            for chunk in response.iter_bytes():
                size += len(chunk)
                if size > _MAX_BYTES:
                    raise RuntimeError("the WebView2 download is larger than expected")
                out.write(chunk)


def _require_microsoft_signature(path: Path) -> None:
    from utils.desktop_updater import _read_authenticode_signature

    signature = _read_authenticode_signature(path)
    if signature.status != "Valid" or "O=Microsoft Corporation" not in signature.subject:
        raise RuntimeError(f"the WebView2 download is not signed by Microsoft (status {signature.status})")
