"""
Viola Qt WebView Window - React UI in QWebEngineView

Replaces native widgets with a single WebView loading the React app.
This provides a unified UI experience between browser and desktop.

URL loading is deferred until the backend is ready via attach_startup_coordinator().
"""

from __future__ import annotations

import hashlib
import html
import json
import sys
import threading
import time
from ipaddress import ip_address
from pathlib import Path
from urllib.parse import urlparse

from PySide6.QtCore import (
    QBuffer,
    QByteArray,
    QEasingCurve,
    QEvent,
    QIODevice,
    QObject,
    QPoint,
    QPropertyAnimation,
    QStandardPaths,
    QRect,
    QSize,
    Qt,
    QThread,
    QTimer,
    QUrl,
    Signal,
    Slot,
)
from PySide6.QtGui import (
    QAction,
    QDragEnterEvent,
    QDragLeaveEvent,
    QDragMoveEvent,
    QDropEvent,
    QIcon,
    QKeyEvent,
    QKeySequence,
    QMouseEvent,
    QPixmap,
    QShortcut,
)
from PySide6.QtWebEngineCore import (
    QWebEnginePage,
    QWebEngineSettings,
    QWebEngineUrlRequestInterceptor,
)
from PySide6.QtWebEngineWidgets import QWebEngineView
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QGraphicsOpacityEffect,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QStackedWidget,
    QSystemTrayIcon,
    QVBoxLayout,
    QWidget,
)

from core.constants import DEFAULT_API_PORT, LOCALHOST, LOCALHOST_NAME
from core.logging_config import get_logger
from core.platform import get_cache_dir, get_data_dir
from intent.sensitive_values import clip_for_log

logger = get_logger(__name__)

_MAX_EXTERNAL_URL_LENGTH = 2048
_ALLOWED_EXTERNAL_URL_HOSTS = frozenset(
    {
        "accounts.google.com",
        "accounts.spotify.com",
        "api.useviola.com",
        "appleid.apple.com",
        "login.live.com",
        "login.microsoftonline.com",
        "oauth2.googleapis.com",
        "open.spotify.com",
        "useviola.com",
        "www.spotify.com",
        "www.useviola.com",
    }
)
_ALLOWED_EXTERNAL_URL_SUFFIXES = (".useviola.com",)
_LOCAL_EXTERNAL_URL_HOSTS = frozenset(
    {
        "localhost",
        "localhost.localdomain",
    }
)
_LOCAL_CERTIFICATE_URL_HOSTS = frozenset({LOCALHOST_NAME, LOCALHOST, "::1"})

_FULLSCREEN_HINT_TEXT = "Press Esc or F11 to exit fullscreen"
# On a touch screen there may be no keyboard at all (a Surface in tablet mode).
# The label on the title bar's fullscreen button while fullscreen; the touch
# hint names it, so the two must say the same thing.
FULLSCREEN_EXIT_BUTTON_TEXT = "Exit full screen"
_FULLSCREEN_HINT_TEXT_TOUCH = "Tap the top edge, then Exit full screen"
# A finger tap near the top reveals the hidden fullscreen title bar and keeps
# it up this long: a finger has no hover, so the cursor poll that hides the bar
# when the mouse moves away must not hide it before the user can tap Exit.
_FULLSCREEN_TOUCH_REVEAL_PX = 48
_FULLSCREEN_TOUCH_REVEAL_HOLD_S = 5.0
# How often the docked touch keyboard's position is read while it may be up.
_TOUCH_KEYBOARD_POLL_MS = 250
_TOUCH_KEYBOARD_IDLE_POLLS = 12
_FULLSCREEN_HINT_VISIBLE_MS = 3000
# After the window comes back from the tray or the taskbar, wait this long for
# it to be on screen before asking the page for a fresh frame.
_RESTORE_SURFACE_REFRESH_MS = 250
_SHELL_LOAD_RETRY_MS = 5_000  # an unanswered request for the UI shell is repeated after this
_SHELL_LOAD_RETRY_MAX_MS = 30_000
_SHELL_ANSWER_MS = 500
_SURFACE_BOUNCE_MS = 120
_FULLSCREEN_HINT_FADE_MS = 180
_FULLSCREEN_HINT_TOP_MARGIN = 18
_FULLSCREEN_TITLE_BAR_REVEAL_PX = 30
_FULLSCREEN_TITLE_BAR_HIDE_PX = 80
_FULLSCREEN_TITLE_BAR_HIDE_DELAY_MS = 400
_FULLSCREEN_POINTER_POLL_MS = 150

# ---------------------------------------------------------------------------
# Main window placement (remembered across launches) and Windows Snap support
# ---------------------------------------------------------------------------
#
# The main window used to open at a computed 1400x800 every time, which on a
# small or high-DPI screen (a Surface at 200% has about 1440x900 logical
# pixels) fills the screen and looks maximized on first launch, then came back
# "not maximized" after a relaunch because nothing was remembered. Placement is
# now one rule: a first launch maximizes when the default size would fill the
# screen anyway, and every later launch restores what the user left (normal
# rectangle plus maximized flag), kept on screen. The file is desktop-local UI
# state, never synced.

_WINDOW_STATE_FILENAME = "window_state.json"
_WINDOW_DEFAULT_SIZE = (1400, 800)
_WINDOW_MIN_SIZE = (1024, 600)
# A first launch whose default size covers this share of the screen maximizes.
_WINDOW_FILL_RATIO = 0.9
# How much of a remembered window must be on a screen to keep its position.
_WINDOW_MIN_VISIBLE_PX = 120

Rect = tuple[int, int, int, int]


def _window_state_path() -> Path:
    return get_data_dir() / _WINDOW_STATE_FILENAME


def load_window_state(path: Path | None = None) -> dict | None:
    """Read the remembered window placement, or None when there is none usable."""
    target = path or _window_state_path()
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    normal = data.get("normal")
    if (
        not isinstance(normal, list)
        or len(normal) != 4
        or not all(isinstance(v, int) and not isinstance(v, bool) for v in normal)
        or normal[2] <= 0
        or normal[3] <= 0
    ):
        return None
    return {"normal": [int(v) for v in normal], "maximized": bool(data.get("maximized", False))}


def save_window_state(normal: Rect, maximized: bool, path: Path | None = None) -> bool:
    """Remember the window's normal rectangle and maximized flag."""
    x, y, w, h = (int(v) for v in normal)
    if w <= 0 or h <= 0:
        return False
    target = path or _window_state_path()
    payload = {"version": 1, "normal": [x, y, w, h], "maximized": bool(maximized)}
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(target.name + ".tmp")
        tmp.write_text(json.dumps(payload), encoding="utf-8")
        tmp.replace(target)
    except OSError as exc:
        logger.debug("Window placement not saved: %s", exc)
        return False
    return True


def _overlap(a: Rect, b: Rect) -> tuple[int, int]:
    width = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    height = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    return max(0, width), max(0, height)


def _fit_into(rect: Rect, screen: Rect) -> Rect:
    x, y, w, h = rect
    sx, sy, sw, sh = screen
    w = min(w, sw)
    h = min(h, sh)
    x = min(max(x, sx), sx + sw - w)
    y = min(max(y, sy), sy + sh - h)
    return x, y, w, h


def minimum_size_for(screen: Rect | None) -> tuple[int, int]:
    """The smallest window size, never larger than the screen's work area."""
    if screen is None or screen[2] <= 0 or screen[3] <= 0:
        return _WINDOW_MIN_SIZE
    return min(_WINDOW_MIN_SIZE[0], screen[2]), min(_WINDOW_MIN_SIZE[1], screen[3])


def resolve_window_placement(
    saved: dict | None,
    screens: list[Rect],
    *,
    default_size: tuple[int, int] = _WINDOW_DEFAULT_SIZE,
) -> tuple[Rect, bool]:
    """Pick the startup rectangle and maximized flag.

    ``screens`` are the available (work-area) rectangles, primary first.
    """
    usable = [s for s in screens if s[2] > 0 and s[3] > 0]
    if not usable:
        return (0, 0, default_size[0], default_size[1]), False
    primary = usable[0]
    if saved is not None:
        normal = tuple(saved["normal"])
        best = max(usable, key=lambda s: _overlap(normal, s)[0] * _overlap(normal, s)[1])
        visible_w, visible_h = _overlap(normal, best)
        if visible_w >= _WINDOW_MIN_VISIBLE_PX and visible_h >= _WINDOW_MIN_VISIBLE_PX:
            return _fit_into(normal, best), bool(saved["maximized"])
        # The screen it was on is gone (monitor unplugged, resolution change):
        # keep the size and the maximized choice, centre it on the primary.
        w, h = min(normal[2], primary[2]), min(normal[3], primary[3])
        centred = (primary[0] + (primary[2] - w) // 2, primary[1] + (primary[3] - h) // 2, w, h)
        return centred, bool(saved["maximized"])
    w, h = min(default_size[0], primary[2]), min(default_size[1], primary[3])
    rect = (primary[0] + (primary[2] - w) // 2, primary[1] + (primary[3] - h) // 2, w, h)
    fills_screen = w >= primary[2] * _WINDOW_FILL_RATIO or h >= primary[3] * _WINDOW_FILL_RATIO
    return rect, fills_screen


# Win32 bits for giving the frameless window the styles Windows Snap needs.
# Snap (Win+arrow keys, drag to a screen edge, Snap Layouts) only acts on
# windows that have a sizing frame and a maximize box; Qt's FramelessWindowHint
# creates a bare WS_POPUP window without them. The styles are added after the
# native window exists, and WM_NCCALCSIZE is answered so Windows still draws no
# frame or caption of its own: the custom title bar stays the only chrome.
_WS_CAPTION = 0x00C00000
_WS_THICKFRAME = 0x00040000
_WS_MINIMIZEBOX = 0x00020000
_WS_MAXIMIZEBOX = 0x00010000
SNAP_WINDOW_STYLES = _WS_CAPTION | _WS_THICKFRAME | _WS_MINIMIZEBOX | _WS_MAXIMIZEBOX
_WM_NCCALCSIZE = 0x0083
_GWL_STYLE = -16
_SWP_FRAMECHANGED = 0x0020
_SWP_NOSIZE = 0x0001
_SWP_NOMOVE = 0x0002
_SWP_NOZORDER = 0x0004
_SWP_NOACTIVATE = 0x0010
_SM_CXSIZEFRAME = 32
_SM_CYSIZEFRAME = 33
_SM_CXPADDEDBORDER = 92


def snap_style_bits(style: int) -> int:
    """Return ``style`` with the Snap styles added (idempotent)."""
    return (int(style) | SNAP_WINDOW_STYLES) & 0xFFFFFFFF


def maximized_client_inset(frame_x: int, frame_y: int, padded: int) -> tuple[int, int]:
    """How far a maximized WS_THICKFRAME window overhangs each screen edge.

    Windows positions a maximized window with its sizing frame outside the
    monitor; with WM_NCCALCSIZE returning the whole window as client area that
    overhang would put the title bar and edges off screen, so the client
    rectangle is pulled in by the frame thickness.
    """
    return int(frame_x) + int(padded), int(frame_y) + int(padded)


_CLSID_TASKBAR_LIST = "{56FDF344-FD6D-11d0-958A-006097C9A090}"
_IID_ITASKBAR_LIST2 = "{602D4995-B13A-429b-A66E-1935E44F4317}"
# ITaskbarList2 vtable: IUnknown (0-2), HrInit 3, AddTab 4, DeleteTab 5,
# ActivateTab 6, SetActiveAlt 7, MarkFullscreenWindow 8.
_TASKBAR_HRINIT = 3
_TASKBAR_MARK_FULLSCREEN = 8


def force_foreground(hwnd: int, user32=None, kernel32=None) -> bool:
    """Put this window in front when the user asked for it (a second launch).

    Qt's activateWindow only flashes the taskbar when Windows' foreground lock
    refuses it, and the second launch that asks is not the foreground process
    by then, so a minimized Viola came back behind everything (1.0.5 build 9).
    Sharing the foreground thread's input for the one call is what Qt itself
    does for its "always activate" mode. Windows only; never raises.
    """
    if not hwnd or (user32 is None and sys.platform != "win32"):
        return False
    try:
        import ctypes

        user32 = user32 or ctypes.WinDLL("user32")
        kernel32 = kernel32 or ctypes.WinDLL("kernel32")
        foreground = user32.GetForegroundWindow()
        if foreground == hwnd:
            return True
        ours = kernel32.GetCurrentThreadId()
        theirs = user32.GetWindowThreadProcessId(foreground, None) if foreground else 0
        attached = bool(theirs and theirs != ours and user32.AttachThreadInput(theirs, ours, True))
        try:
            user32.BringWindowToTop(hwnd)
            return bool(user32.SetForegroundWindow(hwnd))
        finally:
            if attached:
                user32.AttachThreadInput(theirs, ours, False)
    except Exception as exc:  # noqa: BLE001, RUF100 - bringing a window forward must never break restore
        logger.debug("force_foreground failed: %s", exc)
        return False


def mark_taskbar_fullscreen(hwnd: int, fullscreen: bool) -> bool:
    """Tell the Windows shell this window is (or no longer is) full screen.

    Qt's showFullScreen() on a frameless window that keeps the Snap styles is
    not recognised by the shell straight away, so the taskbar stayed on top for
    a few seconds before Windows' own detection hid it (1.0.5 build 5). This is
    the call browsers make for the same reason. Windows only; never raises.
    """
    if sys.platform != "win32" or not hwnd:
        return False
    try:
        import ctypes
        from ctypes import wintypes

        ole32 = ctypes.windll.ole32
        # Qt normally initialised COM on the GUI thread already (S_FALSE);
        # balance any successful init, ignore RPC_E_CHANGED_MODE.
        com_init = ctypes.c_long(ole32.CoInitializeEx(None, 0x2)).value
        try:
            return _mark_taskbar_fullscreen_com(ctypes, wintypes, ole32, hwnd, fullscreen)
        finally:
            if com_init in (0, 1):
                ole32.CoUninitialize()
    except Exception as exc:  # noqa: BLE001, RUF100 - a shell hint must never break fullscreen
        logger.debug("MarkFullscreenWindow failed: %s", exc)
        return False


def _mark_taskbar_fullscreen_com(ctypes, wintypes, ole32, hwnd: int, fullscreen: bool) -> bool:
    """CoCreate ITaskbarList2 and call MarkFullscreenWindow (COM already initialised)."""

    class _GUID(ctypes.Structure):
        _fields_ = [
            ("Data1", wintypes.DWORD),
            ("Data2", wintypes.WORD),
            ("Data3", wintypes.WORD),
            ("Data4", ctypes.c_ubyte * 8),
        ]

    def _guid(text: str) -> _GUID:
        value = _GUID()
        ole32.CLSIDFromString(ctypes.c_wchar_p(text), ctypes.byref(value))
        return value

    clsid = _guid(_CLSID_TASKBAR_LIST)
    iid = _guid(_IID_ITASKBAR_LIST2)
    instance = ctypes.c_void_p()
    hr = ole32.CoCreateInstance(ctypes.byref(clsid), None, 0x1, ctypes.byref(iid), ctypes.byref(instance))
    if hr != 0 or not instance.value:
        return False
    vtable = ctypes.cast(instance, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
    hr_init = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p)(vtable[_TASKBAR_HRINIT])
    mark = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, wintypes.HWND, wintypes.BOOL)(
        vtable[_TASKBAR_MARK_FULLSCREEN]
    )
    release = ctypes.WINFUNCTYPE(ctypes.c_ulong, ctypes.c_void_p)(vtable[2])
    try:
        if hr_init(instance) != 0:
            return False
        return mark(instance, wintypes.HWND(hwnd), wintypes.BOOL(1 if fullscreen else 0)) == 0
    finally:
        release(instance)


def _apply_snap_styles(hwnd: int) -> bool:
    import ctypes

    user32 = ctypes.windll.user32
    get_style = getattr(user32, "GetWindowLongPtrW", None) or user32.GetWindowLongW
    set_style = getattr(user32, "SetWindowLongPtrW", None) or user32.SetWindowLongW
    get_style.restype = ctypes.c_ssize_t
    get_style.argtypes = [ctypes.c_void_p, ctypes.c_int]
    set_style.restype = ctypes.c_ssize_t
    set_style.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_ssize_t]
    current = int(get_style(hwnd, _GWL_STYLE)) & 0xFFFFFFFF
    wanted = snap_style_bits(current)
    if wanted == current:
        return False
    set_style(hwnd, _GWL_STYLE, wanted)
    user32.SetWindowPos(
        ctypes.c_void_p(hwnd),
        None,
        0,
        0,
        0,
        0,
        _SWP_FRAMECHANGED | _SWP_NOSIZE | _SWP_NOMOVE | _SWP_NOZORDER | _SWP_NOACTIVATE,
    )
    return True


def _handle_nccalcsize(hwnd: int, lparam: int) -> None:
    """Make the whole window client area; pull it in when maximized."""
    import ctypes
    from ctypes import wintypes

    user32 = ctypes.windll.user32
    if not user32.IsZoomed(ctypes.c_void_p(hwnd)):
        return
    rect = wintypes.RECT.from_address(lparam)
    get_dpi = getattr(user32, "GetDpiForWindow", None)
    metrics_for_dpi = getattr(user32, "GetSystemMetricsForDpi", None)
    dpi = int(get_dpi(ctypes.c_void_p(hwnd))) if get_dpi is not None else 0
    if dpi and metrics_for_dpi is not None:
        frame_x = metrics_for_dpi(_SM_CXSIZEFRAME, dpi)
        frame_y = metrics_for_dpi(_SM_CYSIZEFRAME, dpi)
        padded = metrics_for_dpi(_SM_CXPADDEDBORDER, dpi)
    else:
        frame_x = user32.GetSystemMetrics(_SM_CXSIZEFRAME)
        frame_y = user32.GetSystemMetrics(_SM_CYSIZEFRAME)
        padded = user32.GetSystemMetrics(_SM_CXPADDEDBORDER)
    inset_x, inset_y = maximized_client_inset(frame_x, frame_y, padded)
    rect.left += inset_x
    rect.right -= inset_x
    rect.top += inset_y
    rect.bottom -= inset_y
    if _taskbar_autohides():
        # A window covering the whole monitor would stop an auto-hide taskbar
        # from sliding back up.
        rect.bottom -= 2


def _taskbar_autohides() -> bool:
    import ctypes
    from ctypes import wintypes

    class _APPBARDATA(ctypes.Structure):
        _fields_ = [
            ("cbSize", wintypes.DWORD),
            ("hWnd", wintypes.HWND),
            ("uCallbackMessage", wintypes.UINT),
            ("uEdge", wintypes.UINT),
            ("rc", wintypes.RECT),
            ("lParam", wintypes.LPARAM),
        ]

    data = _APPBARDATA()
    data.cbSize = ctypes.sizeof(_APPBARDATA)
    try:
        state = ctypes.windll.shell32.SHAppBarMessage(0x00000004, ctypes.byref(data))  # ABM_GETSTATE
    except (AttributeError, OSError):
        return False
    return bool(state & 0x0000001)  # ABS_AUTOHIDE


_NEW_WINDOW_POLICY_POPUP = "popup"
_NEW_WINDOW_POLICY_CURRENT_PAGE = "current_page"
_ALLOWED_NEW_WINDOW_POLICIES = frozenset(
    {
        _NEW_WINDOW_POLICY_POPUP,
        _NEW_WINDOW_POLICY_CURRENT_PAGE,
    }
)
_STARTUP_RETRY_URL = "viola://startup-retry"

# Inline loading screen shown instantly while backend starts (~1.5s vs ~5s)
_LOADING_HTML = (
    '<!DOCTYPE html><html><head><meta charset="utf-8"><style>'
    "body{margin:0;background:#000;display:flex;align-items:center;"
    "justify-content:center;height:100vh;overflow:hidden}"
    "img{width:128px;height:128px;animation:breathe 2s ease-in-out infinite}"
    "@keyframes breathe{0%,100%{opacity:.3}50%{opacity:1}}"
    "</style></head><body>"
    '<img src="data:image/png;base64,'
    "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"  # pragma: allowlist secret
    '" alt="Viola"></body></html>'
)
_SLOW_START_HTML = _LOADING_HTML.replace(
    "</body>",
    '<p role="status" style="position:fixed;top:calc(50% + 88px);left:24px;right:24px;margin:0;'
    "text-align:center;color:rgba(255,255,255,.75);font:16px 'Segoe UI',sans-serif\">"
    "Viola is still starting. This can take a few minutes on a slower PC. "
    "It opens by itself when it is ready.</p></body>",
)


class YouTubeRefererInterceptor(QWebEngineUrlRequestInterceptor):
    """
    Intercepts HTTP requests to YouTube and ensures proper Referer header is set.

    This is CRITICAL for major label content (Sony, Universal, YG) which requires
    proper Referer verification after YouTube's July 2025 API update.

    We intercept ALL youtube.com and related Google domain requests because:
    - YouTube checks Referer on multiple endpoints (embed, api, video_info, etc.)
    - Missing Referer on ANY request can trigger Error 150
    """

    # Domains that need Referer header for YouTube embeds
    # CRITICAL: youtube-nocookie.com is used for privacy-enhanced embeds and
    # must be included here since we set host: 'https://www.youtube-nocookie.com'
    YOUTUBE_DOMAINS = (
        "youtube.com",
        "youtube-nocookie.com",
        "youtubei.googleapis.com",
        "googlevideo.com",
        "yt3.ggpht.com",
        "ytimg.com",
        "google.com",  # Some auth requests go through google.com
    )

    def __init__(self, origin: str, parent=None):
        super().__init__(parent)
        self._origin = origin
        self._origin_bytes = QByteArray(origin.encode("utf-8"))
        self._intercept_count = 0
        logger.info("YouTubeRefererInterceptor initialized with origin: %s", origin)

    def interceptRequest(self, info):
        """Intercept requests and add Referer header for all YouTube-related domains."""
        try:
            url = info.requestUrl().toString()

            # Check if this is a YouTube-related request
            is_youtube = any(domain in url for domain in self.YOUTUBE_DOMAINS)

            if is_youtube:
                self._intercept_count += 1
                info.setHttpHeader(QByteArray(b"Referer"), self._origin_bytes)
                # Also set Origin header for CORS
                info.setHttpHeader(QByteArray(b"Origin"), self._origin_bytes)
                # Log first 10 intercepts, then every 100th
                if self._intercept_count <= 10 or self._intercept_count % 100 == 0:
                    logger.info(
                        "[REFERER-INTERCEPT #%d] SET headers for: %s",
                        self._intercept_count,
                        clip_for_log(url, 100),
                    )
        except Exception:
            logger.exception("[REFERER-INTERCEPT] Error intercepting request")


def _external_url_result(
    *,
    ok: bool,
    url: str,
    code: str | None = None,
    message: str | None = None,
) -> dict[str, object]:
    result: dict[str, object] = {"ok": ok, "url": url}
    if not ok:
        result["error"] = {
            "code": code or "external_url_rejected",
            "message": message or "External URL rejected",
        }
    return result


def _has_control_character(value: str) -> bool:
    return any(ord(ch) < 32 or ord(ch) == 127 for ch in value)


def _canonical_external_host(host: str) -> str:
    return host.rstrip(".").encode("idna").decode("ascii").lower()


def _is_local_external_host(host: str) -> bool:
    if host in _LOCAL_EXTERNAL_URL_HOSTS or host.endswith(".localhost"):
        return True
    try:
        parsed_ip = ip_address(host.strip("[]"))
    except ValueError:
        return False
    return parsed_ip.is_loopback or parsed_ip.is_private or parsed_ip.is_link_local or parsed_ip.is_unspecified


def _is_allowed_external_host(host: str) -> bool:
    return host in _ALLOWED_EXTERNAL_URL_HOSTS or any(
        host.endswith(suffix) for suffix in _ALLOWED_EXTERNAL_URL_SUFFIXES
    )


def _local_certificate_ports() -> set[int]:
    ports = {DEFAULT_API_PORT}
    try:
        from config.settings import settings as _cfg

        configured_port = int(getattr(_cfg, "api_port", DEFAULT_API_PORT))
    except (ImportError, RuntimeError, TypeError, ValueError, AttributeError):
        return ports
    if 0 < configured_port <= 65535:
        ports.add(configured_port)
    return ports


def _is_local_viola_certificate_url(url: str) -> bool:
    try:
        parts = urlparse(str(url or "").strip())
    except ValueError:
        return False
    if parts.scheme.lower() != "https":
        return False
    host = (parts.hostname or "").lower()
    if host not in _LOCAL_CERTIFICATE_URL_HOSTS:
        return False
    try:
        port = parts.port
    except ValueError:
        return False
    return port in _local_certificate_ports()


def _is_local_viola_webview_url(url: str, extra_ports: set[int] | None = None) -> bool:
    try:
        parts = urlparse(str(url or "").strip())
    except ValueError:
        return False
    if parts.scheme.lower() not in {"http", "https"}:
        return False
    host = (parts.hostname or "").lower()
    if host not in _LOCAL_CERTIFICATE_URL_HOSTS:
        return False
    try:
        port = parts.port
    except ValueError:
        return False
    allowed_ports = _local_certificate_ports()
    if extra_ports:
        allowed_ports.update(extra_ports)
    return port in allowed_ports


def _safe_url_log_parts(url: str) -> tuple[str, str]:
    try:
        parts = urlparse(str(url or "").strip())
    except ValueError:
        return "", ""
    return parts.scheme.lower(), (parts.hostname or "").lower()


def validate_external_url(url: str) -> dict[str, object]:
    """Validate URLs before the Qt bridge hands them to the OS."""
    if not isinstance(url, str) or not url:
        return _external_url_result(
            ok=False,
            url="",
            code="empty_url",
            message="External URL must be a non-empty string",
        )
    if len(url) > _MAX_EXTERNAL_URL_LENGTH:
        return _external_url_result(
            ok=False,
            url=url[:120],
            code="url_too_long",
            message="External URL exceeds the maximum allowed length",
        )
    if url != url.strip() or _has_control_character(url):
        return _external_url_result(
            ok=False,
            url=url[:120],
            code="unsafe_characters",
            message="External URL contains whitespace or control characters",
        )

    parsed = urlparse(url)
    if parsed.scheme.lower() != "https":
        return _external_url_result(
            ok=False,
            url=url,
            code="scheme_not_allowed",
            message="Only https external URLs are allowed",
        )
    if not parsed.netloc or not parsed.hostname:
        return _external_url_result(
            ok=False,
            url=url,
            code="malformed_url",
            message="External URL must include a host",
        )
    if parsed.username or parsed.password:
        return _external_url_result(
            ok=False,
            url=url,
            code="userinfo_not_allowed",
            message="External URLs must not include embedded credentials",
        )
    try:
        # Accessing parsed.port validates malformed port values.
        _ = parsed.port
        host = _canonical_external_host(parsed.hostname)
    except (UnicodeError, ValueError):
        return _external_url_result(
            ok=False,
            url=url,
            code="malformed_url",
            message="External URL host is malformed",
        )
    if _is_local_external_host(host):
        return _external_url_result(
            ok=False,
            url=url,
            code="local_host_not_allowed",
            message="Local or private hosts cannot be opened through the native bridge",
        )
    if not _is_allowed_external_host(host):
        return _external_url_result(
            ok=False,
            url=url,
            code="host_not_allowed",
            message="External URL host is not on the native bridge allowlist",
        )
    return _external_url_result(ok=True, url=url)


_FRONTEND_ERROR_BRIDGE_SCRIPT = r"""
(function () {
  if (window.__VIOLA_FRONTEND_ERROR_BRIDGE_INSTALLED__) {
    return;
  }
  window.__VIOLA_FRONTEND_ERROR_BRIDGE_INSTALLED__ = true;
  var queue = [];
  function text(value) {
    try {
      if (value && value.stack) {
        return String(value.stack);
      }
      if (value && value.message) {
        return String(value.message);
      }
      return String(value);
    } catch (err) {
      return '[unserializable]';
    }
  }
  function payload(kind, data) {
    data = data || {};
    data.kind = kind;
    data.url = window.location.href;
    data.timestamp = new Date().toISOString();
    return data;
  }
  function send(data) {
    try {
      if (window.viola && typeof window.viola.reportFrontendError === 'function') {
        window.viola.reportFrontendError(JSON.stringify(data));
        return;
      }
    } catch (err) {
      // Keep buffering; Python side may not be ready yet.
    }
    queue.push(data);
    if (queue.length > 25) {
      queue.shift();
    }
  }
  window.__VIOLA_FLUSH_FRONTEND_ERRORS__ = function () {
    var pending = queue.splice(0, queue.length);
    pending.forEach(send);
  };
  window.addEventListener('error', function (event) {
    var error = event.error || {};
    send(payload('error_event', {
      message: event.message || text(error),
      error_type: error.name || 'Error',
      stack: error.stack || '',
      source: event.filename || '',
      line: event.lineno || 0,
      column: event.colno || 0
    }));
  });
  window.addEventListener('unhandledrejection', function (event) {
    var reason = event.reason || {};
    send(payload('unhandled_rejection', {
      message: text(reason),
      error_type: reason.name || 'UnhandledRejection',
      stack: reason.stack || ''
    }));
  });
  var originalError = console.error;
  console.error = function () {
    var args = Array.prototype.slice.call(arguments);
    var firstError = args.find(function (item) { return item && item.stack; }) || {};
    send(payload('console_error', {
      message: args.map(text).join(' '),
      error_type: firstError.name || 'ConsoleError',
      stack: firstError.stack || ''
    }));
    return originalError.apply(console, arguments);
  };
}());
"""


def _external_url_log_summary(url: str) -> str:
    """Where an external URL goes, for the log, without its query values.

    The old line logged ``url[:100]``. A Google sign-in URL is
    ``https://api.useviola.com/auth/v1/authorize?provider=google&redirect_to=https%3A%2F%2Fuseviola.com%2F...``
    and the 100th character falls right after ``useviola.com%2F``, so the log
    read as if sign-in redirected to the website root (1.0.5 laptop report,
    2026-10-28). Log the target and, for OAuth, where it returns to instead;
    never the PKCE challenge, state or codes.
    """
    from urllib.parse import parse_qs

    parts = urlparse(url)
    summary = "%s://%s%s" % (parts.scheme, parts.netloc, parts.path)
    redirect = (parse_qs(parts.query).get("redirect_to") or [""])[0]
    if redirect:
        target = urlparse(redirect)
        summary += " (returns to %s://%s%s)" % (target.scheme, target.netloc, target.path)
    return summary


class ViolaBridge(QObject):
    """Qt/JS bridge for system browser OAuth and other native operations.

    Registered as 'viola' on QWebChannel so JavaScript can call
    window.viola.openExternalUrl(url) to open the system browser,
    or window.viola.setBrowserOverlayBounds(x, y, w, h) to position
    the browser overlay over the media area.
    """

    # The native video player (Windows): what the player page posted, as JSON,
    # and that it cannot be used, so React goes back to its own iframe.
    nativeVideoMessage = Signal(str)
    nativeVideoFailed = Signal(str)
    nativeVideoAdded = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._window: ViolaWebViewWindow | None = None

    def set_window(self, window: ViolaWebViewWindow) -> None:
        """Set the parent window reference for overlay positioning."""
        self._window = window
        video = getattr(window, "_native_video", None)
        if video is not None:
            video.message.connect(self.nativeVideoMessage)
            video.failed.connect(self.nativeVideoFailed)
            video.added.connect(self.nativeVideoAdded)

    def _native_video(self):
        """The window's native video player, for calls from Viola's own page only."""
        if self._window is None or not self._caller_page_is_local():
            return None
        return getattr(self._window, "_native_video", None)

    @Slot(result=bool)
    def nativeVideoAvailable(self) -> bool:
        """Whether YouTube videos play in the native player on this PC."""
        video = self._native_video()
        return video is not None and video.available()

    @Slot(result=str)
    def nativeVideoRuntimeProblem(self) -> str:
        """``missing``, ``outdated`` or ``installing`` when WebView2 is why it cannot, else empty."""
        video = self._native_video()
        return "" if video is None else video.runtime_problem()

    @Slot(str, result=bool)
    def openNativeVideo(self, path: str) -> bool:
        """Load Viola's player page (``/static/webviews/youtube_iframe_v3.html?...``)."""
        video = self._native_video()
        return video is not None and video.open(path)

    @Slot(str)
    def postNativeVideoMessage(self, message: str) -> None:
        """Send the player page one command, as JSON."""
        video = self._native_video()
        if video is not None:
            video.post(message)

    @Slot(int, int, int, int, bool)
    def setNativeVideoBounds(self, x: int, y: int, w: int, h: int, visible: bool) -> None:
        """Where the video goes, and whether anything must be on top of it now."""
        video = self._native_video()
        if video is not None:
            video.set_bounds(x, y, w, h, visible)

    @Slot()
    def closeNativeVideo(self) -> None:
        video = self._native_video()
        if video is not None:
            video.close()

    def _caller_page_is_local(self) -> bool:
        """True only when the page hosting this bridge is a local Viola surface.

        Defense-in-depth for issue #2748. The structural fix registers this
        bridge ONLY on the trusted main-shell page, so an untrusted overlay page
        has no bridge to call. This per-method guard is the second line: it
        mirrors ``reportFrontendError``'s origin check so that even if a bridge
        were ever reachable from a non-local caller, the token-minting and
        OS-opening methods refuse it. Fails closed on any error.
        """
        try:
            page = self.parent()
        except RuntimeError:
            return False
        page_url = ""
        try:
            if page is not None and hasattr(page, "url"):
                page_url = page.url().toString()
        except (AttributeError, RuntimeError, TypeError, ValueError):
            page_url = ""
        extra_ports = getattr(page, "_frontend_error_allowed_ports", None)
        return _is_local_viola_webview_url(page_url, extra_ports)

    @Slot(str, result=str)
    def openExternalUrl(self, url: str) -> str:
        """Open an allowlisted URL in the system default browser."""
        from PySide6.QtCore import QUrl
        from PySide6.QtGui import QDesktopServices

        if not self._caller_page_is_local():
            logger.warning("[ViolaBridge] Refused openExternalUrl from non-local caller page")
            return json.dumps(
                _external_url_result(
                    ok=False,
                    url=url if isinstance(url, str) else "",
                    code="origin_not_allowed",
                    message="Caller page is not a local Viola surface",
                ),
                sort_keys=True,
            )

        validation = validate_external_url(url)
        if not validation["ok"]:
            logger.warning("[ViolaBridge] Refused external URL: %s", validation)
            return json.dumps(validation, sort_keys=True)

        safe_url = str(validation["url"])
        logger.info("[ViolaBridge] Opening external URL: %s", _external_url_log_summary(safe_url))
        opened = bool(QDesktopServices.openUrl(QUrl(safe_url)))
        if not opened:
            result = _external_url_result(
                ok=False,
                url=safe_url,
                code="open_failed",
                message="Operating system refused to open the external URL",
            )
            logger.warning("[ViolaBridge] Failed to open external URL: %s", result)
            return json.dumps(result, sort_keys=True)
        return json.dumps(validation, sort_keys=True)

    @Slot(str, result=str)
    def validateExternalUrl(self, url: str) -> str:
        """Return the native external-URL policy decision without opening it."""
        return json.dumps(validate_external_url(url), sort_keys=True)

    @Slot()
    def hideBrowserOverlay(self) -> None:
        """React closed the browser view (close / Done / Esc / another pill).

        Goes through the overlay controller so it leaves "agentic"/"login"
        and React hears the hidden state; a sign-in closed this way is a
        cancelled sign-in.
        """
        if not self._caller_page_is_local():
            logger.warning("[ViolaBridge] Refused hideBrowserOverlay from non-local caller page")
            return
        if self._window is not None:
            overlay = getattr(self._window, "_overlay_controller", None)
            if overlay is not None and hasattr(overlay, "close_by_user"):
                overlay.close_by_user()
            elif overlay is not None:
                overlay.hide()
            else:
                self._window.hide_browser_overlay()
            logger.info("[ViolaBridge] hideBrowserOverlay called from React")

    @Slot()
    def showBrowserOverlay(self) -> None:
        """Reopen the agent's browser view from React (pill or Ctrl+K).

        Shows the native browser surface again where React's browser stage
        publishes its bounds. It does not start or resume an agent task; the
        page the agent left open is simply visible again (1.0.5 build 5, A5.2:
        "Open Agent Browser" showed nothing once the view had been hidden).
        Goes through the overlay controller when there is one, so every close
        path (and React) knows the view is up again (build 7, A5.2: a reopened
        view could not be closed).
        """
        if not self._caller_page_is_local():
            logger.warning("[ViolaBridge] Refused showBrowserOverlay from non-local caller page")
            return
        if self._window is not None:
            overlay = getattr(self._window, "_overlay_controller", None)
            if overlay is not None and hasattr(overlay, "reopen_agentic"):
                if not overlay.reopen_agentic():
                    logger.info("[ViolaBridge] showBrowserOverlay: no agent page to reopen")
                    return
            else:
                self._window.show_browser_overlay("agentic")
            logger.info("[ViolaBridge] showBrowserOverlay called from React")

    @Slot(bool)
    def setBrowserSurfaceActive(self, active: bool) -> None:
        """React: its browser stage surface is (not) on screen, uncovered.

        The native view may only sit on screen while this is true; otherwise
        it is parked so the music stage, the Ctrl+K palette and dialogs stay
        visible and clickable.
        """
        if not self._caller_page_is_local():
            logger.warning("[ViolaBridge] Refused setBrowserSurfaceActive from non-local caller page")
            return
        if self._window is not None and hasattr(self._window, "set_browser_surface_active"):
            self._window.set_browser_surface_active(bool(active))

    @Slot(result=str)
    def quitApp(self) -> str:
        """Quit Viola from the in-app UI (the "..." menu / Settings > System).

        Same shutdown as the tray menu's Quit: it calls the window's
        ``_quit_app`` (force-quit past minimize-to-tray, hide the tray icon,
        ``QApplication.quit()``). Deferred one event-loop turn so this
        QWebChannel call returns to JavaScript before teardown starts.
        Refused for non-local caller pages, like the other native actions.
        """
        if not self._caller_page_is_local():
            logger.warning("[ViolaBridge] Refused quitApp from non-local caller page")
            return json.dumps({"ok": False, "error": "origin_not_allowed"}, sort_keys=True)
        window = self._window
        if window is None:
            return json.dumps({"ok": False, "error": "window_unavailable"}, sort_keys=True)
        logger.info("[ViolaBridge] quitApp called from React")
        QTimer.singleShot(0, window._quit_app)
        return json.dumps({"ok": True}, sort_keys=True)

    @Slot(bool, result=str)
    def setVideoFullscreen(self, enabled: bool) -> str:
        """Voice "full screen" / "end full screen" for the playing video.

        Chromium refuses ``requestFullscreen()`` without a user gesture, so a
        spoken request cannot go full screen from React; the Qt window does it
        instead and React lays the video over the whole page. Refused for
        non-local caller pages, like the other native actions.
        """
        if not self._caller_page_is_local():
            logger.warning("[ViolaBridge] Refused setVideoFullscreen from non-local caller page")
            return json.dumps({"ok": False, "error": "origin_not_allowed"}, sort_keys=True)
        window = self._window
        if window is None:
            return json.dumps({"ok": False, "error": "window_unavailable"}, sort_keys=True)
        logger.info("[ViolaBridge] setVideoFullscreen(%s) called from React", bool(enabled))
        return json.dumps(window.set_video_fullscreen(bool(enabled)), sort_keys=True)

    @Slot(result=str)
    def showTouchKeyboard(self) -> str:
        """A finger tapped into a text field: make sure the touch keyboard shows.

        QtWebEngine does not ask Windows for the touch keyboard the way Chrome
        does, so the page calls this on a touch focus. Only acts when the
        device is in tablet posture; with a keyboard attached Windows' own
        policy decides. Refused for non-local caller pages.
        """
        if not self._caller_page_is_local():
            return json.dumps({"ok": False, "error": "origin_not_allowed"}, sort_keys=True)
        window = self._window
        if window is None:
            return json.dumps({"ok": False, "error": "window_unavailable"}, sort_keys=True)
        return json.dumps({"ok": bool(window.show_touch_keyboard())}, sort_keys=True)

    @Slot(int, int, int, int)
    def setBrowserOverlayBounds(self, x: int, y: int, w: int, h: int) -> None:
        """Called from React when the media area resizes.

        The coordinates are relative to the QWebEngineView (React webview)
        viewport, which is the same coordinate space as the content stack.
        """
        if self._window is not None:
            self._window.update_browser_overlay_bounds(x, y, w, h)

    @Slot(result=str)
    def generateWsAuthToken(self) -> str:
        """Generate a short-lived WebSocket auth token for the web UI."""
        if not self._caller_page_is_local():
            logger.warning("[ViolaBridge] Refused generateWsAuthToken from non-local caller page")
            return ""
        try:
            from ui.security.auth import AuthenticationPlugin
            from ui.security.config import get_security_config

            auth_plugin = AuthenticationPlugin(get_security_config())
            return auth_plugin.generate_ws_auth_token()
        except Exception:
            logger.exception("[ViolaBridge] Failed to generate WS auth token")
            return ""

    @Slot(str, result=str)
    def reportFrontendError(self, payload_json: str) -> str:
        """Receive a sanitized frontend error payload from the local React webview."""
        try:
            page = self.parent()
        except RuntimeError:
            return json.dumps({"ok": False, "error": "bridge_unavailable"}, sort_keys=True)
        page_url = ""
        try:
            if page is not None and hasattr(page, "url"):
                page_url = page.url().toString()
        except (AttributeError, RuntimeError, TypeError, ValueError):
            page_url = ""
        extra_ports = getattr(page, "_frontend_error_allowed_ports", None)
        if not _is_local_viola_webview_url(page_url, extra_ports):
            logger.warning(
                "[ViolaBridge] Refused frontend error from non-local page: %s",
                clip_for_log(page_url, 120),
            )
            return json.dumps({"ok": False, "error": "origin_not_allowed"}, sort_keys=True)
        if len(payload_json or "") > 16000:
            return json.dumps({"ok": False, "error": "payload_too_large"}, sort_keys=True)
        try:
            payload = json.loads(payload_json or "{}")
        except json.JSONDecodeError:
            return json.dumps({"ok": False, "error": "invalid_json"}, sort_keys=True)
        if not isinstance(payload, dict):
            return json.dumps({"ok": False, "error": "invalid_payload"}, sort_keys=True)
        payload["url"] = payload.get("url") or page_url
        payload["surface"] = "qt_desktop"
        try:
            from core.sentry_integration import capture_qt_frontend_error

            event_id = capture_qt_frontend_error(payload)
        except Exception:
            logger.exception("[ViolaBridge] Frontend error hand-off failed")
            event_id = None
        return json.dumps({"ok": True, "event_id": event_id or ""}, sort_keys=True)


class _OAuthPopupWindow(QWidget):
    """Popup for OAuth flows in non-Google providers.

    NOTE: Google OAuth uses system browser (RFC 8252), not this popup.
    Kept for Apple/other providers that may allow embedded auth.
    """

    def __init__(self, profile, on_close=None, parent=None):
        super().__init__(parent)
        self._on_close = on_close
        self.setWindowTitle("Sign In")
        self.resize(500, 650)
        # Center on screen
        from PySide6.QtWidgets import QApplication

        screen = QApplication.primaryScreen()
        if screen:
            screen_geo = screen.availableGeometry()
            x = (screen_geo.width() - 500) // 2
            y = (screen_geo.height() - 650) // 2
            self.move(x, y)

        self._webview = QWebEngineView()
        page = QWebEnginePage(profile, self._webview)
        self._webview.setPage(page)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self._webview)

        page.windowCloseRequested.connect(self.close)
        self.show()

    def page(self):
        """Return the page so createWindow() callers can navigate it."""
        return self._webview.page()

    def closeEvent(self, event):
        if self._on_close:
            self._on_close()
        super().closeEvent(event)


# ---------------------------------------------------------------------------
# Singleton QWebEngineProfile — the ONLY profile creation in the codebase.
# Qt6's defaultProfile() is PERMANENTLY off-the-record and silently ignores
# setPersistentStoragePath / setPersistentCookiesPolicy.  A NAMED profile
# is required for cookie persistence.  Do NOT create profiles anywhere else.
# ---------------------------------------------------------------------------
_viola_profile = None
_viola_profile_persistent = False  # cached bool — safe to read from any thread


def _legacy_qt_storage_paths() -> list[Path]:
    """Return historical Qt webengine storage locations (most-recent first).

    Pre-2026-05-08, Viola's Qt webengine profile defaulted to AppData/Roaming via
    QStandardPaths. The c-leak migration relocated it to ./.viola/qtwebengine/profile
    but did not carry forward existing cookie/session data — see _migrate_legacy_qt_storage.
    """
    home = Path.home()
    candidates = [
        home / "AppData" / "Roaming" / "Viola" / "Viola" / "Viola" / "webengine",
        home / "AppData" / "Roaming" / "Viola" / "Viola" / "QtWebEngine" / "viola",
    ]
    populated = []
    for path in candidates:
        try:
            if path.is_dir() and any(path.iterdir()):
                populated.append(path)
        except (OSError, PermissionError):
            continue
    return populated


def _migrate_legacy_qt_storage(target: Path) -> None:
    """One-shot copy of legacy Qt webengine data into the project-local profile.

    Idempotent via a `.migrated_from_legacy` marker. Non-destructive: leaves the
    legacy directory in place. If the target already has a Cookies file (either
    from a fresh login or a prior migration), this is a no-op so we don't clobber
    user data.
    """
    marker = target / ".migrated_from_legacy"
    if marker.exists():
        return

    target_cookies = target / "Cookies"
    if target_cookies.exists() and target_cookies.stat().st_size > 0:
        # Target already has data — likely from a post-migration login. Tag and skip.
        try:
            marker.write_text("target_already_populated")
        except OSError as exc:
            logger.debug("Could not write target_already_populated marker: %s", exc)
        return

    legacy_dirs = _legacy_qt_storage_paths()
    if not legacy_dirs:
        return

    legacy = legacy_dirs[0]
    if not legacy.is_dir():
        return
    try:
        legacy_children = list(legacy.iterdir())
    except (OSError, PermissionError):
        return
    if not legacy_children:
        return

    import shutil

    copied = 0
    failures = 0
    for child in legacy_children:
        dest = target / child.name
        if dest.exists():
            continue
        try:
            if child.is_dir():
                shutil.copytree(child, dest)
            else:
                shutil.copy2(child, dest)
            copied += 1
        except (OSError, PermissionError) as exc:
            failures += 1
            logger.warning(
                "Could not migrate Qt webengine entry %s -> %s: %s",
                child,
                dest,
                exc,
            )

    if failures and (not target_cookies.exists() or target_cookies.stat().st_size == 0):
        logger.warning(
            "Qt webengine migration from %s to %s left critical cookie data unavailable; " "will retry on next launch",
            legacy,
            target,
        )
        return

    try:
        marker.write_text("migrated_from=%s\nentries=%d\nfailures=%d\n" % (legacy, copied, failures))
    except OSError as exc:
        logger.debug("Could not write migration marker: %s", exc)

    logger.info(
        "Migrated %d Qt webengine entries from legacy %s to %s with %d failures",
        copied,
        legacy,
        target,
        failures,
    )


def _clear_http_cache_on_version_change(profile) -> bool:
    """Purge the QtWebEngine HTTP disk cache once when the app version changes.

    QtWebEngine heuristically caches responses that carry no explicit
    ``Cache-Control`` (Starlette's ``StaticFiles`` serves the SPA entry
    ``index.html`` with only ``ETag``/``Last-Modified``). The Qt shell loads
    ``/static/react/index.html`` directly, so across a desktop update the disk
    cache can still hold the PREVIOUS build's ``index.html`` — pointing at that
    build's content-hashed JS bundle — and serve it against the new backend
    until its heuristic freshness expires. That is issue #994: the old UI runs
    against the new backend.

    The server-side ``no-cache`` on the entry files (``ui/media/static.py``)
    stops this going forward, but a cache entry stored BEFORE that fix shipped
    was saved with no revalidation contract, so the very first boot of the
    fixed build can still be served from stale disk cache without ever hitting
    the network. Clearing the HTTP cache whenever the recorded app version
    differs from the running one forces a fresh ``index.html`` fetch on the
    first boot of every new build, so an update can never strand the old UI.

    A small marker file under the profile data dir records the last version the
    cache was validated against. Returns True when the cache was cleared (first
    run or version change), False when the version is unchanged.
    """
    from core.constants import VIOLA_VERSION

    marker = get_data_dir() / "qtwebengine" / ".ui_bundle_version"
    try:
        previous = marker.read_text(encoding="utf-8").strip() if marker.exists() else ""
    except OSError as exc:
        logger.warning("[Qt Profile] Could not read UI bundle version marker: %s", exc)
        previous = ""

    if previous == VIOLA_VERSION:
        return False

    try:
        profile.clearHttpCache()
        logger.info(
            "[Qt Profile] Cleared QtWebEngine HTTP cache on version change: %r -> %r (issue #994)",
            previous,
            VIOLA_VERSION,
        )
    except Exception:
        logger.exception("[Qt Profile] clearHttpCache on version change failed")

    # Persist the new version regardless of clear outcome so we don't purge the
    # cache on every launch (which would defeat the immutable-asset caching and
    # slow startup). The server-side no-cache contract remains the steady-state
    # guard; this purge is only the update-boundary self-heal.
    try:
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text(VIOLA_VERSION, encoding="utf-8")
    except OSError as exc:
        logger.warning("[Qt Profile] Could not write UI bundle version marker: %s", exc)

    return True


def is_profile_persistent() -> bool | None:
    """Check if the Qt profile has persistent cookie storage.

    Returns:
        True  — profile exists and is persistent (working)
        False — profile exists but is off-the-record (BROKEN)
        None  — profile not created yet (Qt window hasn't initialized)

    Used by the /health endpoint (Layer 2 regression guard).
    """
    if _viola_profile is None:
        return None
    return _viola_profile_persistent


def _handle_download_request(download):
    """Use the normal native Save dialog; never silently discard or auto-open exports."""
    try:
        filename = str(download.downloadFileName() or "download").replace("\\", "/").rsplit("/", 1)[-1]
        if filename in {"", ".", ".."}:
            filename = "download"
        directory = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.DownloadLocation) or str(Path.home())
        chosen, _ = QFileDialog.getSaveFileName(
            QApplication.activeWindow(), "Save file", str(Path(directory) / filename), "All files (*)"
        )
        if not chosen:
            download.cancel()
            return
        target = Path(chosen)
        download.setDownloadDirectory(str(target.parent))
        download.setDownloadFileName(target.name)

        def report_failure(state):
            if state == download.DownloadState.DownloadInterrupted:
                QMessageBox.warning(QApplication.activeWindow(), "Download failed", "The file could not be saved. Please try again.")

        download.stateChanged.connect(report_failure)
        download.accept()
    except Exception:
        download.cancel()
        logger.exception("Native download save failed")
        QMessageBox.warning(QApplication.activeWindow(), "Download failed", "The file could not be saved. Please try again.")


def _get_viola_profile():
    """Get or create the singleton Viola QWebEngineProfile with persistent cookies.

    This is the ONLY place in the codebase that creates a QWebEngineProfile for
    use with web pages.  It is called once and cached as a module global.

    IMPORTANT — ordering contract:
      1. Create named profile  (NOT defaultProfile)
      2. Set storage paths     (BEFORE cookie policy)
      3. Set cookie policy     (AFTER storage paths)
      4. Log regression guard   (error log if broken, info log if working)
    """
    global _viola_profile, _viola_profile_persistent
    if _viola_profile is not None:
        return _viola_profile

    from PySide6.QtNetwork import QNetworkCookie
    from PySide6.QtWebEngineCore import QWebEngineProfile

    # ---- 1. Storage paths (MUST be set BEFORE cookie policy) ----
    storage_path = get_data_dir() / "qtwebengine" / "profile"
    cache_path = get_cache_dir() / "qtwebengine"
    storage_path.mkdir(parents=True, exist_ok=True)
    cache_path.mkdir(parents=True, exist_ok=True)

    # ---- 1a. One-shot legacy migration ----
    # Pre-2026-05-08, Qt webengine profile lived under
    # %AppData%\Roaming\Viola\Viola\Viola\webengine (QStandardPaths AppDataLocation).
    # The c-leak migration moved storage to ./.viola/qtwebengine/profile but did not
    # carry forward the existing cookie store / login sessions, breaking the Spotify
    # CDP cookie-bridge cold-start path. Copy the legacy data once on first run.
    _migrate_legacy_qt_storage(storage_path)

    # ---- 2. Named profile (parent=None so it outlives any single page) ----
    profile = QWebEngineProfile("viola")
    profile.downloadRequested.connect(_handle_download_request)
    profile.setPersistentStoragePath(str(storage_path))
    profile.setCachePath(str(cache_path))

    # ---- 3. Force persistence AFTER storage path ----
    profile.setPersistentCookiesPolicy(QWebEngineProfile.PersistentCookiesPolicy.ForcePersistentCookies)

    # ---- 4. REGRESSION GUARD (Layer 1: startup log) ----
    if profile.isOffTheRecord():
        logger.error(
            "[Qt Profile] CRITICAL: Profile is off-the-record! "
            "Cookie persistence WILL NOT WORK. "
            "Login sessions will be lost on restart. "
            "Do not use defaultProfile() in Qt6."
        )
    else:
        logger.info(
            "[Qt Profile] persistent=True, storage='%s', policy=%s",
            profile.persistentStoragePath(),
            profile.persistentCookiesPolicy(),
        )

    # ---- Chrome-like User-Agent (avoids YouTube restrictions) ----
    chrome_ua = (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    )
    profile.setHttpUserAgent(chrome_ua)

    # ---- YouTube consent cookies ----
    cookie_store = profile.cookieStore()
    consent_cookie = QNetworkCookie(b"CONSENT", b"PENDING+987")
    consent_cookie.setDomain(".youtube.com")
    consent_cookie.setPath("/")
    cookie_store.setCookie(consent_cookie)
    socs_cookie = QNetworkCookie(b"SOCS", b"CAESEwgDEgk2MTk2ODMwNTYaAmVuIAEaBgiA6p6yBg")
    socs_cookie.setDomain(".youtube.com")
    socs_cookie.setPath("/")
    cookie_store.setCookie(socs_cookie)
    logger.info("Set YouTube consent cookies for embed playback")

    # ---- Cookie instrumentation (permanent diagnostic) ----
    def _on_cookie_added(cookie):
        name = cookie.name().data().decode()
        if name == "viola_session":
            logger.info(
                "[Qt Cookie] ADDED: name=%s domain=%s path=%s " "isSessionCookie=%s expirationDate=%s",
                name,
                cookie.domain(),
                cookie.path(),
                cookie.isSessionCookie(),
                cookie.expirationDate().toString(),
            )
            if cookie.isSessionCookie():
                logger.warning("[Qt Cookie] WARNING: viola_session is a session " "cookie — will not persist!")
        else:
            logger.debug("[Qt Cookie] ADDED: name=%s domain=%s", name, cookie.domain())

    def _on_cookie_removed(cookie):
        name = cookie.name().data().decode()
        if name == "viola_session":
            logger.info("[Qt Cookie] REMOVED: name=%s domain=%s", name, cookie.domain())

    cookie_store.cookieAdded.connect(_on_cookie_added)
    cookie_store.cookieRemoved.connect(_on_cookie_removed)

    # ---- URL request interceptor for YouTube Referer headers ----
    from config.settings import settings as _cfg

    _scheme = "https" if _cfg.ssl_enabled else "http"
    origin = f"{_scheme}://{LOCALHOST_NAME}:{DEFAULT_API_PORT}"
    referer_interceptor = YouTubeRefererInterceptor(origin, parent=None)
    profile.setUrlRequestInterceptor(referer_interceptor)
    # prevent GC — stored on the profile object itself
    profile._viola_referer_interceptor = referer_interceptor
    logger.info("Installed YouTubeRefererInterceptor for origin: %s", origin)

    _viola_profile_persistent = not profile.isOffTheRecord()
    _viola_profile = profile

    # ---- 5. Bust stale UI bundle cache on app-version change (issue #994) ----
    # Runs once, before the shell loads /static/react/index.html, so a desktop
    # update can never serve the previous build's cached index.html (pointing at
    # the old JS bundle) against the new backend.
    _clear_http_cache_on_version_change(profile)

    return profile


class ConsoleCapturePage(QWebEnginePage):
    """Custom WebEnginePage that captures JavaScript console messages."""

    def __init__(
        self,
        parent=None,
        *,
        report_frontend_errors: bool = False,
        allowed_local_ports: set[int] | None = None,
        expose_bridge: bool = False,
    ):
        # Always use the singleton persistent profile — never accept an external
        # profile parameter.  This prevents accidental off-the-record usage that
        # has caused cookie persistence regressions THREE times.
        # See _get_viola_profile() for the canonical profile setup.
        profile = _get_viola_profile()
        super().__init__(profile, parent)
        # Store interceptor reference on self to prevent GC
        if hasattr(profile, "_viola_referer_interceptor"):
            self._referer_interceptor = profile._viola_referer_interceptor
        self._console_log = []
        self._max_log_entries = 500
        self._oauth_popup = None  # Prevent GC of popup
        self._new_window_policy = _NEW_WINDOW_POLICY_POPUP
        self._startup_retry_handler = None
        self._report_frontend_errors = report_frontend_errors
        self._frontend_error_allowed_ports = set(allowed_local_ports or set())

        # SECURITY (issue #2748): the native ``viola`` QWebChannel bridge — which
        # exposes ``generateWsAuthToken()`` / ``openExternalUrl()`` etc. — is
        # registered ONLY on Viola's own trusted shell page. The browser-overlay
        # page (``_browser_webview``) is ALSO a ``ConsoleCapturePage`` but it
        # navigates to ARBITRARY third-party sites during agentic browsing and
        # music-provider login; ``setWebChannel`` injects ``qt.webChannelTransport``
        # into the page's main world, so any script on a loaded untrusted page could
        # otherwise do ``new QWebChannel(qt.webChannelTransport, ...)`` and reach the
        # bridge (harvesting a short-lived WS auth token for the local backend).
        # Gate the whole bridge + placeholder behind this trusted-shell flag
        # (default False) so untrusted pages get NO bridge at all. Same root-cause
        # family as the mic/camera auto-grant hole fixed in #2739.
        self._expose_bridge = bool(expose_bridge)
        if self._expose_bridge:
            # Setup QWebChannel for ViolaBridge (system browser OAuth)
            from PySide6.QtWebChannel import QWebChannel

            self._bridge = ViolaBridge(self)
            self._channel = QWebChannel(self)
            self._channel.registerObject("viola", self._bridge)
            self.setWebChannel(self._channel)

            # window.viola placeholder injected at DocumentCreation so React's
            # isCloudSurface() check at mount time correctly classifies desktop.
            # The real bridge object replaces this when QWebChannel finishes its
            # async handshake (~200ms later). Without this, React reads
            # window.viola === undefined at first render, picks the cloud branch,
            # and mounts CloudAuthGate; no re-render ever re-checks.
            from PySide6.QtWebEngineCore import QWebEngineScript

            placeholder = QWebEngineScript()
            placeholder.setName("viola_bridge_placeholder")
            placeholder.setInjectionPoint(QWebEngineScript.InjectionPoint.DocumentCreation)
            placeholder.setWorldId(QWebEngineScript.ScriptWorldId.MainWorld)
            placeholder.setRunsOnSubFrames(False)
            placeholder.setSourceCode("window.viola = window.viola || { __pending: true };")
            self.scripts().insert(placeholder)
            if self._report_frontend_errors:
                frontend_error_bridge = QWebEngineScript()
                frontend_error_bridge.setName("viola_frontend_error_bridge")
                frontend_error_bridge.setInjectionPoint(QWebEngineScript.InjectionPoint.DocumentCreation)
                frontend_error_bridge.setWorldId(QWebEngineScript.ScriptWorldId.MainWorld)
                frontend_error_bridge.setRunsOnSubFrames(False)
                frontend_error_bridge.setSourceCode(_FRONTEND_ERROR_BRIDGE_SCRIPT)
                self.scripts().insert(frontend_error_bridge)

        # CRITICAL: Connect permission request signals for microphone access (PTT)
        # Without this, getUserMedia() calls are silently denied!
        #
        # Qt6.5+ uses a NEW permission API (permissionRequested signal with QWebEnginePermission)
        # Older Qt6 uses featurePermissionRequested signal
        # We connect BOTH for compatibility
        self.featurePermissionRequested.connect(self._handle_permission_request)

        # Qt6.5+ new permission API - this is what actually works for media capture!
        if hasattr(self, "permissionRequested"):
            self.permissionRequested.connect(self._handle_permission_requested_new)
            logger.info("[PERMISSION] Connected to NEW permissionRequested signal (Qt6.5+)")

        # Accept self-signed SSL certificates only for the local Viola HTTPS app.
        # Public/OAuth certificate errors must fail closed.
        if hasattr(self, "certificateError"):
            self.certificateError.connect(self._handle_certificate_error)
            logger.info("[SSL] Connected certificateError handler for local Viola cert acceptance")

        # Detect Chromium render-process crashes (GPU driver issues, DLL
        # conflicts, OOM) so they are logged instead of silently vanishing.
        self.renderProcessTerminated.connect(self._on_render_process_terminated)

        # A successful load means the render process is healthy again, so the
        # crash-recovery budget must reset. Without this, _render_recovery_count
        # only ever increments over the app's whole lifetime, so three transient
        # render crashes spread across hours (each recovered fine) would exhaust
        # the budget and leave a permanent blank webview with no way back. The
        # limit is meant to break a tight crash->reload->crash LOOP (where a load
        # never completes), not to cap lifetime recoveries.
        self.loadFinished.connect(self._reset_render_recovery_budget)

        # PRE-GRANT permissions for localhost using Qt6.5+ API
        # This avoids the need for a permission prompt in some Qt versions
        self._pregrant_localhost_permissions(profile)

    def set_startup_retry_handler(self, handler) -> None:
        """Install the trusted desktop-startup retry callback, if any.

        Only the main Viola shell page installs this handler.  Other
        ``ConsoleCapturePage`` instances are used for arbitrary browser-overlay
        content, where the private ``viola://`` URL must remain inert.
        """
        self._startup_retry_handler = handler

    def acceptNavigationRequest(self, url, navigation_type, is_main_frame: bool) -> bool:
        """Consume the local error-surface retry link without loading a URL."""
        if is_main_frame and url.toString() == _STARTUP_RETRY_URL:
            handler = self._startup_retry_handler
            if callable(handler):
                logger.info("Startup retry requested from the branded failure surface")
                QTimer.singleShot(0, handler)
            else:
                logger.warning("Ignored startup retry request without a trusted handler")
            return False
        return super().acceptNavigationRequest(url, navigation_type, is_main_frame)

    def _handle_certificate_error(self, error):
        """Accept self-signed certificate errors only for the local Viola server.

        Qt6.4+ passes a QWebEngineCertificateError with acceptCertificate().
        """
        try:
            raw_url = error.url() if hasattr(error, "url") else ""
            url = raw_url.toString() if hasattr(raw_url, "toString") else str(raw_url or "")
        except (RuntimeError, TypeError, ValueError):
            url = ""

        scheme, host = _safe_url_log_parts(url)
        if not _is_local_viola_certificate_url(url):
            logger.warning(
                "[SSL] Rejecting certificate error outside Viola local origin: scheme=%s host=%s",
                scheme or "<none>",
                host or "<none>",
            )
            if hasattr(error, "rejectCertificate"):
                error.rejectCertificate()
            return False

        logger.info(
            "[SSL] Certificate error for local Viola origin: scheme=%s host=%s - accepting self-signed cert",
            scheme,
            host,
        )
        if hasattr(error, "acceptCertificate"):
            error.acceptCertificate()
            return True
        if hasattr(error, "ignoreCertificateError"):
            error.ignoreCertificateError()
            return True
        logger.warning("[SSL] No method available to accept certificate error")
        return False

    def _pregrant_localhost_permissions(self, profile):
        """
        Pre-grant media permissions for localhost origins.

        This is a workaround for Qt versions where the permissionRequested signal
        doesn't fire properly or where permissions are silently denied.

        Uses Qt6.5+ API: QWebEngineProfile.setPermission(origin, feature, state)
        """
        try:
            from PySide6.QtWebEngineCore import QWebEnginePermission

            # Check if profile has setPermission method (Qt6.5+)
            if not hasattr(profile, "setPermission"):
                logger.debug("[PERMISSION_PREGRANT] setPermission not available (Qt < 6.5)")
                return

            # Origins to pre-grant (both localhost variants, HTTP and HTTPS)
            origins = [
                QUrl(f"http://{LOCALHOST_NAME}:{DEFAULT_API_PORT}"),
                QUrl(f"http://{LOCALHOST}:{DEFAULT_API_PORT}"),
                QUrl(f"https://{LOCALHOST_NAME}:{DEFAULT_API_PORT}"),
                QUrl(f"https://{LOCALHOST}:{DEFAULT_API_PORT}"),
            ]

            # Permission types to pre-grant
            perm_types = [
                QWebEnginePermission.PermissionType.MediaAudioCapture,
                QWebEnginePermission.PermissionType.MediaVideoCapture,
                QWebEnginePermission.PermissionType.MediaAudioVideoCapture,
            ]
            # Viola's own UI shows "Now playing" / mic-mute pop-ups through the
            # Web Notifications API. Granted for these exact local origins only.
            if hasattr(QWebEnginePermission.PermissionType, "Notifications"):
                perm_types.append(QWebEnginePermission.PermissionType.Notifications)

            for origin in origins:
                for perm_type in perm_types:
                    try:
                        profile.setPermission(origin, perm_type, QWebEnginePermission.State.Granted)
                        logger.info(
                            "[PERMISSION_PREGRANT] Pre-granted %s for %s",
                            (perm_type.name if hasattr(perm_type, "name") else str(perm_type)),
                            origin.toString(),
                        )
                    except Exception as e:
                        logger.debug(
                            "[PERMISSION_PREGRANT] Failed to pre-grant %s for %s: %s",
                            perm_type,
                            origin.toString(),
                            e,
                        )

            logger.info("[PERMISSION_PREGRANT] Completed pre-granting permissions for localhost")

        except ImportError:
            logger.debug("[PERMISSION_PREGRANT] QWebEnginePermission not available")
        except AttributeError as e:
            logger.debug("[PERMISSION_PREGRANT] Permission API not available: %s", e)
        except Exception as e:
            logger.warning("[PERMISSION_PREGRANT] Unexpected error: %s", e)

    _MAX_RENDER_RECOVERIES = 3

    def _reset_render_recovery_budget(self, ok: bool) -> None:
        """Reset the render-crash recovery budget after a page loads cleanly.

        Connected to ``loadFinished``. A completed load (``ok=True``) proves the
        render process came back healthy, so the budget that guards against a
        tight crash->reload->crash loop is restored. In a real loop the reload
        never finishes loading before the next crash, so ``ok=True`` never fires
        and the counter still trips ``_MAX_RENDER_RECOVERIES`` — this only frees
        recoveries that were separated by a genuinely working UI.
        """
        if ok and getattr(self, "_render_recovery_count", 0):
            logger.info("[RENDER] Load succeeded — resetting crash-recovery budget")
            self._render_recovery_count = 0

    def _on_render_process_terminated(self, termination_status, exit_code):
        """Log and auto-recover when the Chromium render process crashes.

        Common causes: MSVC DLL version conflicts, GPU driver bugs, OOM,
        audio-service subprocess conflicts with WASAPI loopback capture.
        Without recovery the WebView goes blank with no Python traceback.
        """
        status_names = {
            QWebEnginePage.RenderProcessTerminationStatus.NormalTerminationStatus: "normal",
            QWebEnginePage.RenderProcessTerminationStatus.AbnormalTerminationStatus: "abnormal",
            QWebEnginePage.RenderProcessTerminationStatus.CrashedTerminationStatus: "crashed",
            QWebEnginePage.RenderProcessTerminationStatus.KilledTerminationStatus: "killed",
        }
        status_str = status_names.get(termination_status, "unknown(%s)" % termination_status)
        logger.error(
            "[RENDER] Chromium render process terminated: status=%s, exit_code=%d",
            status_str,
            exit_code,
        )

        # Auto-recover on abnormal/crash/killed by reloading the current URL.
        if termination_status == QWebEnginePage.RenderProcessTerminationStatus.NormalTerminationStatus:
            return

        count = getattr(self, "_render_recovery_count", 0) + 1
        self._render_recovery_count = count
        if count > self._MAX_RENDER_RECOVERIES:
            logger.error(
                "[RENDER] Recovery limit reached (%d/%d), not reloading",
                count,
                self._MAX_RENDER_RECOVERIES,
            )
            return

        current_url = self.url()
        if current_url and not current_url.isEmpty():
            logger.warning(
                "[RENDER] Auto-recovering (%d/%d): reloading %s",
                count,
                self._MAX_RENDER_RECOVERIES,
                current_url.toString(),
            )
            # Defer reload so the terminated handler finishes before Qt
            # re-creates the render process.
            from PySide6.QtCore import QTimer

            QTimer.singleShot(500, lambda: self.setUrl(current_url))

    # No native JavaScript dialogs, on any page. Qt runs them as a modal loop
    # nested inside Chromium's own callback, and the window stopped repainting
    # after Escape on one (1.0.5 build 9, 11-01). Viola's own pages use the React
    # dialog; a third-party page in the agent browser gets the "cancelled" answer
    # a blocked dialog gets in a browser.
    def javaScriptAlert(self, securityOrigin, msg):
        logger.info("Page alert() dismissed: no native dialogs in Viola")

    def javaScriptConfirm(self, securityOrigin, msg):
        logger.info("Page confirm() answered no: no native dialogs in Viola")
        return False

    def javaScriptPrompt(self, securityOrigin, msg, defaultValue, result=None):
        logger.info("Page prompt() cancelled: no native dialogs in Viola")
        return False, ""

    def javaScriptConsoleMessage(self, level, message, lineNumber, sourceId):
        """Capture JS console messages and log them."""
        level_map = {
            QWebEnginePage.JavaScriptConsoleMessageLevel.InfoMessageLevel: "INFO",
            QWebEnginePage.JavaScriptConsoleMessageLevel.WarningMessageLevel: "WARN",
            QWebEnginePage.JavaScriptConsoleMessageLevel.ErrorMessageLevel: "ERROR",
        }
        level_str = level_map.get(level, "LOG")

        # Only log VIOLA-YT messages at info level, others at debug
        if "[VIOLA-YT]" in message:
            logger.info("[JS %s] %s", level_str, message)
        else:
            logger.debug("[JS %s] %s (line %s)", level_str, message, lineNumber)

        # Store in memory for diagnostics
        if len(self._console_log) < self._max_log_entries:
            self._console_log.append(
                {
                    "level": level_str,
                    "message": message,
                    "line": lineNumber,
                    "source": sourceId,
                }
            )
        if (
            self._report_frontend_errors
            and level == QWebEnginePage.JavaScriptConsoleMessageLevel.ErrorMessageLevel
            and _is_local_viola_webview_url(self.url().toString(), self._frontend_error_allowed_ports)
        ):
            self._capture_console_error(message, lineNumber, sourceId)

    def _capture_console_error(self, message: str, line_number: int, source_id: str) -> None:
        try:
            from core.sentry_integration import capture_qt_frontend_error

            capture_qt_frontend_error(
                {
                    "kind": "console_error",
                    "message": message,
                    "error_type": "ConsoleError",
                    "source": source_id,
                    "line": line_number,
                    "url": self.url().toString(),
                }
            )
        except Exception:
            logger.exception("[JS ERROR] Sentry hand-off failed")

    def get_console_log(self):
        """Get captured console log entries."""
        return list(self._console_log)

    def clear_console_log(self):
        """Clear captured console log."""
        self._console_log.clear()

    def set_new_window_policy(self, policy: str) -> None:
        """Choose whether WebEngine new-window requests create a popup."""
        if policy not in _ALLOWED_NEW_WINDOW_POLICIES:
            logger.warning("Ignoring unknown WebEngine new-window policy: %s", policy)
            return
        self._new_window_policy = policy

    def createWindow(self, window_type):
        """Handle window.open() calls from JavaScript.

        Creates an OAuth popup for non-Google providers.
        CRITICAL: The popup must be stored as self._oauth_popup to prevent
        Python GC from destroying it after this method returns.
        """
        if self._new_window_policy == _NEW_WINDOW_POLICY_CURRENT_PAGE:
            logger.info(
                "Keeping WebEngine new-window request inside embedded page: %s",
                window_type,
            )
            return self

        # Close existing popup if any
        if self._oauth_popup is not None:
            self._oauth_popup.close()
            self._oauth_popup = None
        popup = _OAuthPopupWindow(
            self.profile(),
            on_close=self._on_oauth_popup_closed,
        )
        self._oauth_popup = popup  # CRITICAL: prevent GC
        return popup.page()

    def _on_oauth_popup_closed(self):
        self._oauth_popup = None

    def _origin_is_local_grant(self, origin_str: str) -> bool:
        """Whether an origin may be auto-granted mic/camera/media capture.

        Must be an EXACT local Viola origin, not a hostname that merely starts
        with or contains "localhost"/"127.0.0.1". The previous prefix/substring
        checks (``startswith("http://localhost")`` / ``"localhost:" in origin``)
        matched attacker-controlled hosts like ``http://localhost.evil.com`` or
        ``https://127.0.0.1.evil.com`` and auto-granted them the microphone and
        camera. Because this handler is attached to every ConsoleCapturePage —
        including the browser overlay that loads untrusted external sites during
        agentic browsing and music-provider login — that was a silent capture
        hijack. Parse the host and require an exact local-host + local-port
        match via the same helper the certificate/frontend-error paths use.
        """
        allowed_ports = set(getattr(self, "_frontend_error_allowed_ports", set()) or set())
        return _is_local_viola_webview_url(origin_str, extra_ports=allowed_ports)

    def _handle_permission_request(self, origin: QUrl, feature):
        """Handle permission requests from the webpage.

        CRITICAL: This is required for PTT (Push-to-Talk) to work!
        Without this handler, getUserMedia() calls for microphone access
        are silently denied by Qt WebEngine.

        We auto-grant permissions for localhost (our own React app) only.
        """
        from PySide6.QtWebEngineCore import QWebEnginePage

        # Debug: Log what we received
        origin_str = origin.toString()
        feature_name = feature.name if hasattr(feature, "name") else str(feature)
        feature_value = int(feature) if hasattr(feature, "__int__") else feature

        logger.info(
            "[PERMISSION_DEBUG] Request received: origin=%s, feature=%s (value=%s, type=%s)",
            origin_str,
            feature_name,
            feature_value,
            type(feature).__name__,
        )

        # Only allow permissions from our local Viola server (HTTP or HTTPS).
        is_localhost = self._origin_is_local_grant(origin_str)

        logger.info("[PERMISSION_DEBUG] is_localhost=%s", is_localhost)

        # Permission feature types we auto-grant for localhost
        # Compare by value to handle PyQt6 enum quirks
        mic_capture = QWebEnginePage.Feature.MediaAudioCapture
        vid_capture = QWebEnginePage.Feature.MediaVideoCapture
        av_capture = QWebEnginePage.Feature.MediaAudioVideoCapture

        # Check both enum and value equality (PyQt6 can be inconsistent)
        is_media_permission = feature in (mic_capture, vid_capture, av_capture) or (
            hasattr(feature, "value") and feature.value in [mic_capture.value, vid_capture.value, av_capture.value]
        )

        logger.info(
            "[PERMISSION_DEBUG] is_media_permission=%s (mic=%s, vid=%s, av=%s)",
            is_media_permission,
            mic_capture,
            vid_capture,
            av_capture,
        )

        # Viola's own UI may raise desktop notifications; external pages may not.
        notifications_feature = getattr(QWebEnginePage.Feature, "Notifications", None)
        is_notification_permission = notifications_feature is not None and (
            feature == notifications_feature
            or (hasattr(feature, "value") and feature.value == getattr(notifications_feature, "value", None))
        )
        if is_localhost and is_notification_permission:
            logger.info("[PERMISSION_GRANT] Granting notifications for Viola origin: %s", origin_str)
            self.setFeaturePermission(origin, feature, QWebEnginePage.PermissionPolicy.PermissionGrantedByUser)
            return

        if is_localhost and is_media_permission:
            logger.info(
                "[PERMISSION_GRANT] Granting %s for origin: %s",
                feature_name,
                origin_str,
            )
            # CRITICAL: This is the actual Qt API call that grants permission
            self.setFeaturePermission(origin, feature, QWebEnginePage.PermissionPolicy.PermissionGrantedByUser)
            logger.info("[PERMISSION_GRANT] setFeaturePermission() called successfully")
        else:
            logger.warning(
                "[PERMISSION_DENY] Denying %s for origin: %s (localhost=%s, media=%s)",
                feature_name,
                origin_str,
                is_localhost,
                is_media_permission,
            )
            self.setFeaturePermission(origin, feature, QWebEnginePage.PermissionPolicy.PermissionDeniedByUser)

    def _handle_permission_requested_new(self, permission):
        """Handle permission requests using the NEW Qt6.5+ API.

        This is the API that actually works for getUserMedia() in Qt6.5+.
        The signal passes a QWebEnginePermission object with grant()/deny() methods.
        """
        from PySide6.QtWebEngineCore import QWebEnginePermission

        # Get permission details
        perm_type = permission.permissionType()
        origin = permission.origin().toString()
        perm_type_name = perm_type.name if hasattr(perm_type, "name") else str(perm_type)

        logger.info(
            "[PERMISSION_NEW] Request received: type=%s, origin=%s",
            perm_type_name,
            origin,
        )

        # Only auto-grant to our own local Viola server (HTTP or HTTPS).
        is_localhost = self._origin_is_local_grant(origin)

        # Media capture permission types to auto-grant
        media_types = {
            QWebEnginePermission.PermissionType.MediaAudioCapture,
            QWebEnginePermission.PermissionType.MediaVideoCapture,
            QWebEnginePermission.PermissionType.MediaAudioVideoCapture,
        }

        # Also grant desktop capture for potential screen sharing
        if hasattr(QWebEnginePermission.PermissionType, "DesktopAudioVideoCapture"):
            media_types.add(QWebEnginePermission.PermissionType.DesktopAudioVideoCapture)
        if hasattr(QWebEnginePermission.PermissionType, "DesktopVideoCapture"):
            media_types.add(QWebEnginePermission.PermissionType.DesktopVideoCapture)

        is_media = perm_type in media_types

        logger.info("[PERMISSION_NEW] is_localhost=%s, is_media=%s", is_localhost, is_media)

        # Viola's own UI may raise desktop notifications ("Now playing",
        # mic muted). Only the exact local Viola origin is granted; pages in
        # the browser overlay (agentic browsing, provider logins) stay denied.
        notifications_type = getattr(QWebEnginePermission.PermissionType, "Notifications", None)
        if is_localhost and notifications_type is not None and perm_type == notifications_type:
            logger.info("[PERMISSION_NEW] GRANTING notifications for Viola origin %s", origin)
            permission.grant()
            return

        if is_localhost and is_media:
            logger.info("[PERMISSION_NEW] GRANTING %s for %s", perm_type_name, origin)
            permission.grant()
            logger.info("[PERMISSION_NEW] permission.grant() called successfully!")
        else:
            logger.warning(
                "[PERMISSION_NEW] DENYING %s for %s (localhost=%s, media=%s)",
                perm_type_name,
                origin,
                is_localhost,
                is_media,
            )
            permission.deny()


def _load_support_api_key() -> str:
    """Load the local desktop API key for support submissions."""
    try:
        from config import env

        env_key = env.get("VIOLA_SECURITY_API_KEY")
        if env_key:
            return env_key.strip()
    except (ImportError, AttributeError, RuntimeError, OSError):
        logger.debug(
            "Could not read VIOLA_SECURITY_API_KEY for bug report submission",
            exc_info=True,
        )

    try:
        from ui.security.config import get_security_config

        config = get_security_config()
        if config and config.auth_api_key:
            return config.auth_api_key
    except (ImportError, AttributeError, RuntimeError, OSError):
        logger.debug(
            "Could not read security config API key for bug report submission",
            exc_info=True,
        )

    try:
        from ui.security.bootstrap import load_bootstrap_api_key

        return load_bootstrap_api_key() or ""
    except (ImportError, AttributeError, RuntimeError, OSError):
        logger.debug("Could not read bootstrap API key for bug report submission", exc_info=True)
    return ""


class _BugReportWorker(QThread):
    """Background worker that submits a user bug report to /v1/bug-report."""

    completed = Signal(dict)
    failed = Signal(str)

    def __init__(
        self,
        *,
        message: str,
        context: dict[str, object],
        port: int,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._message = message
        self._context = context
        self._port = port

    def run(self) -> None:
        try:
            import httpx

            api_key = _load_support_api_key()
            headers = {"X-API-Key": api_key} if api_key else {}
            with httpx.Client(timeout=12.0) as client:
                resp = client.post(
                    "http://%s:%d/v1/bug-report" % (LOCALHOST, self._port),
                    json={
                        "message": self._message,
                        "type": "bug",
                        "context": self._context,
                    },
                    headers=headers,
                )
            try:
                payload = resp.json()
            except ValueError:
                self.failed.emit("Bug report returned non-JSON (HTTP %d)" % resp.status_code)
                return
            if resp.status_code >= 400 or not payload.get("ok"):
                err = payload.get("error") if isinstance(payload, dict) else {}
                if isinstance(err, dict):
                    msg = err.get("message") or err.get("code") or "HTTP %d" % resp.status_code
                else:
                    msg = str(err) or "HTTP %d" % resp.status_code
                self.failed.emit(str(msg))
                return
            data = payload.get("data") if isinstance(payload, dict) else {}
            self.completed.emit(data if isinstance(data, dict) else {})
        except Exception as exc:
            logger.exception("Bug report submission failed")
            self.failed.emit(str(exc) or exc.__class__.__name__)


class CustomTitleBar(QWidget):
    """Custom title bar with window controls for frameless window."""

    def __init__(self, parent: QMainWindow):
        super().__init__(parent)
        self._parent = parent
        self._drag_pos: QPoint | None = None
        self._bug_report_workers: list[_BugReportWorker] = []
        self._setup_ui()

    def _setup_ui(self):
        """Create title bar layout with logo and window controls."""
        # A touch screen (a Surface in tablet mode) gets finger-sized chrome:
        # 44px tall with 56px caption buttons instead of the 32x46 mouse size.
        from ui.qt_native.touch_input import has_touch_screen, title_bar_metrics

        self._touch_chrome = has_touch_screen()
        bar_height, button_width = title_bar_metrics(self._touch_chrome)
        self.setFixedHeight(bar_height)
        self.setStyleSheet("""
            CustomTitleBar {
                background-color: #0a0a0a;
                border-bottom: 1px solid #1a1a1a;
            }
        """)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(8, 0, 0, 0)
        layout.setSpacing(8)

        # App logo
        logo_label = QLabel()
        logo_path = Path(__file__).parent.parent.parent / "assets" / "images" / "viola_logo_small.png"
        if logo_path.exists():
            pixmap = QPixmap(str(logo_path))
            scaled = pixmap.scaled(
                20,
                20,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            logo_label.setPixmap(scaled)
        else:
            # Fallback to text if logo not found
            logo_label.setText("🎵")
            logo_label.setStyleSheet("font-size: 14px;")
        layout.addWidget(logo_label)

        # (Logo only — no title text beside it)

        # Spacer
        layout.addStretch()

        # Window control buttons (Windows 11 style SVG icons)
        def btn_style_base(hover_bg: str) -> str:
            return f"""
            QPushButton {{
                background: transparent;
                border: none;
                min-width: {button_width}px;
                max-width: {button_width}px;
                min-height: {bar_height}px;
                max-height: {bar_height}px;
                padding: 0;
                qproperty-iconSize: 10px 10px;
            }}
            QPushButton:hover {{
                background: {hover_bg};
            }}
        """

        # Fullscreen button (arrows)
        self.btn_fullscreen = QPushButton()
        self.btn_fullscreen.setObjectName("fullscreenToggleButton")
        self.btn_fullscreen.setAccessibleName("Enter fullscreen")
        self.btn_fullscreen.setToolTip("Enter fullscreen (F11)")
        self.btn_fullscreen.setStyleSheet(btn_style_base(hover_bg="rgba(255, 255, 255, 0.1)"))
        self._fullscreen_btn_style = btn_style_base(hover_bg="rgba(255, 255, 255, 0.1)")
        # In fullscreen the button carries words, so the "exit button" the
        # touch hint names is plain to see (1.0.5 build 7, A11.3: the hint
        # promised an exit button and only the small arrows glyph appeared).
        self._fullscreen_btn_style_active = f"""
            QPushButton {{
                background: rgba(255, 255, 255, 0.08);
                border: none;
                color: white;
                min-height: {bar_height}px;
                max-height: {bar_height}px;
                padding: 0 14px;
                font-size: 13px;
                font-weight: 600;
            }}
            QPushButton:hover {{
                background: rgba(255, 255, 255, 0.16);
            }}
        """
        self._set_fullscreen_icon(False)
        self.btn_fullscreen.setIconSize(QSize(12, 12))
        self.btn_fullscreen.clicked.connect(self._toggle_fullscreen)
        layout.addWidget(self.btn_fullscreen)

        self.btn_minimize = QPushButton()
        self.btn_minimize.setAccessibleName("Minimize")
        self.btn_minimize.setToolTip("Minimize")
        self.btn_minimize.setStyleSheet(btn_style_base(hover_bg="rgba(255, 255, 255, 0.1)"))
        self.btn_minimize.setIcon(
            self._create_icon_from_svg(
                '<svg viewBox="0 0 10 10"><line x1="0" y1="5" x2="10" y2="5" stroke="white" stroke-width="1"/></svg>'
            )
        )
        self.btn_minimize.setIconSize(QSize(10, 10))
        self.btn_minimize.clicked.connect(self._parent.showMinimized)
        layout.addWidget(self.btn_minimize)

        # Maximize/Restore button (square outline)
        self.btn_maximize = QPushButton()
        self.btn_maximize.setStyleSheet(btn_style_base(hover_bg="rgba(255, 255, 255, 0.1)"))
        self._set_maximize_icon(False)
        self.btn_maximize.setIconSize(QSize(10, 10))
        self.btn_maximize.clicked.connect(self._toggle_maximize)
        layout.addWidget(self.btn_maximize)

        # Close button (X)
        self.btn_close = QPushButton()
        self.btn_close.setAccessibleName("Close")
        self.btn_close.setToolTip("Close")
        self.btn_close.setStyleSheet(btn_style_base(hover_bg="#c42b1c"))
        self.btn_close.setIcon(
            self._create_icon_from_svg(
                '<svg viewBox="0 0 10 10"><line x1="0" y1="0" x2="10" y2="10" stroke="white" stroke-width="1"/><line x1="10" y1="0" x2="0" y2="10" stroke="white" stroke-width="1"/></svg>'
            )
        )
        self.btn_close.setIconSize(QSize(10, 10))
        self.btn_close.clicked.connect(self._parent.close)
        layout.addWidget(self.btn_close)

        # Like Windows' own caption buttons, these never take the keyboard from
        # the page when clicked: with the focus left on the full screen button
        # the next space bar pressed it again. Tab still reaches them.
        for button in (self.btn_fullscreen, self.btn_minimize, self.btn_maximize, self.btn_close):
            button.setFocusPolicy(Qt.FocusPolicy.TabFocus)

    def _create_icon_from_svg(self, svg_content: str) -> QIcon:
        """Create a QIcon from SVG string."""
        from PySide6.QtGui import QImage, QPainter
        from PySide6.QtSvg import QSvgRenderer

        # Create image and render SVG
        image = QImage(20, 20, QImage.Format.Format_ARGB32)
        image.fill(Qt.GlobalColor.transparent)

        renderer = QSvgRenderer(svg_content.encode())
        painter = QPainter(image)
        renderer.render(painter)
        painter.end()

        return QIcon(QPixmap.fromImage(image))

    def _open_bug_report_dialog(self) -> None:
        dialog = QDialog(self)
        dialog.setWindowTitle("Report a bug")
        dialog.setModal(True)
        dialog.setMinimumWidth(420)
        dialog.setStyleSheet("""
            QDialog {
                background-color: #111111;
                color: white;
            }
            QLabel {
                color: rgba(255, 255, 255, 0.78);
                font-size: 13px;
            }
            QPlainTextEdit {
                background: #1b1b1b;
                color: white;
                border: 1px solid rgba(255, 255, 255, 0.16);
                border-radius: 6px;
                padding: 8px;
                font-size: 13px;
                selection-background-color: #4a4a4a;
            }
            QCheckBox {
                color: rgba(255, 255, 255, 0.78);
                font-size: 13px;
            }
        """)

        layout = QVBoxLayout(dialog)
        layout.setContentsMargins(18, 18, 18, 14)
        layout.setSpacing(12)

        label = QLabel("What broke?")
        layout.addWidget(label)

        editor = QPlainTextEdit()
        editor.setObjectName("bugReportDescriptionInput")
        editor.setAccessibleName("Bug description")
        editor.setPlaceholderText("What were you trying to do?")
        editor.setFixedHeight(118)
        layout.addWidget(editor)

        # The report carries window details as text only; no image is sent
        # (the backend keeps screenshot metadata only, since pixels cannot be
        # redacted), so the label must not promise a screenshot.
        screen_capture = QCheckBox("Include window details (no screenshot is sent)")
        screen_capture.setObjectName("bugReportScreenshotCheckbox")
        screen_capture.setAccessibleName("Include window details")
        screen_capture.setChecked(True)
        layout.addWidget(screen_capture)

        button_box = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
        submit_button = button_box.addButton("Submit report", QDialogButtonBox.ButtonRole.AcceptRole)
        submit_button.setObjectName("bugReportSubmitButton")
        submit_button.setAccessibleName("Submit bug report")
        button_box.rejected.connect(dialog.reject)

        def accept_if_ready() -> None:
            if not editor.toPlainText().strip():
                QMessageBox.warning(dialog, "Report a bug", "Add a short description.")
                return
            dialog.accept()

        submit_button.clicked.connect(accept_if_ready)
        layout.addWidget(button_box)

        if dialog.exec() != QDialog.DialogCode.Accepted:
            return

        message = editor.toPlainText().strip()[:1200]
        context = self._build_bug_report_context(include_screen_capture=screen_capture.isChecked())
        self._submit_bug_report(message, context)

    def _build_bug_report_context(self, *, include_screen_capture: bool) -> dict[str, object]:
        current_url = ""
        webview = getattr(self._parent, "webview", None)
        if webview is not None:
            try:
                current_url = webview.url().toString()
            except (AttributeError, RuntimeError, TypeError, ValueError):
                current_url = ""

        window_state = (
            "fullscreen" if self._parent.isFullScreen() else "maximized" if self._parent.isMaximized() else "normal"
        )
        context: dict[str, object] = {
            "source": "qt_desktop_title_bar",
            "surface": "qt_desktop",
            "ui_entrypoint": "qt_title_bar",
            "current_url": current_url,
            "recent_action": {
                "kind": "desktop_view",
                "entrypoint": "qt_title_bar",
                "current_url": current_url,
                "window_state": window_state,
            },
            "window": {
                "width": self._parent.width(),
                "height": self._parent.height(),
                "fullscreen": self._parent.isFullScreen(),
                "maximized": self._parent.isMaximized(),
            },
        }
        if include_screen_capture:
            context["screen_capture_metadata"] = self._capture_screen_metadata()
        else:
            context["screen_capture_metadata"] = {
                "requested": False,
                "provided": False,
                "storage": "metadata_only",
            }
        return context

    def _capture_screen_metadata(self) -> dict[str, object]:
        metadata: dict[str, object] = {
            "requested": True,
            "provided": False,
            "storage": "metadata_only",
            "scope": "qt_main_window",
        }
        try:
            pixmap = self._parent.grab()
            if pixmap.isNull():
                metadata["capture_error"] = "empty_pixmap"
                return metadata
            data = QByteArray()
            buffer = QBuffer(data)
            buffer.open(QIODevice.OpenModeFlag.WriteOnly)
            saved = pixmap.save(buffer, "PNG")
            buffer.close()
            if not saved:
                metadata["capture_error"] = "encode_failed"
                return metadata
            payload = bytes(data)
            metadata.update(
                {
                    "provided": True,
                    "mime_type": "image/png",
                    "byte_count": len(payload),
                    "sha256": hashlib.sha256(payload).hexdigest(),
                }
            )
        except (OSError, RuntimeError, TypeError, ValueError):
            logger.debug("Could not capture bug report screenshot metadata", exc_info=True)
            metadata["capture_error"] = "capture_failed"
        return metadata

    def _submit_bug_report(self, message: str, context: dict[str, object]) -> None:
        worker = _BugReportWorker(
            message=message,
            context=context,
            port=getattr(self._parent, "port", DEFAULT_API_PORT),
            parent=self,
        )
        worker.completed.connect(self._on_bug_report_completed)
        worker.failed.connect(self._on_bug_report_failed)
        worker.finished.connect(lambda w=worker: self._on_bug_report_finished(w))
        self._bug_report_workers.append(worker)
        worker.start()

    @Slot(dict)
    def _on_bug_report_completed(self, result: dict) -> None:
        ticket_id = result.get("bug_ticket_id")
        suffix = " Ticket #%s." % ticket_id if ticket_id else ""
        QMessageBox.information(self, "Report a bug", "Bug report sent.%s" % suffix)

    @Slot(str)
    def _on_bug_report_failed(self, message: str) -> None:
        QMessageBox.warning(self, "Report a bug", message or "Bug report failed.")

    def _on_bug_report_finished(self, worker: _BugReportWorker) -> None:
        if worker in self._bug_report_workers:
            self._bug_report_workers.remove(worker)
        worker.deleteLater()

    def _set_maximize_icon(self, is_maximized: bool):
        """Set the maximize button icon based on window state."""
        if is_maximized:
            # Restore icon (two overlapping squares)
            svg = '<svg viewBox="0 0 10 10"><rect x="2" y="0" width="8" height="8" fill="none" stroke="white" stroke-width="1"/><rect x="0" y="2" width="8" height="8" fill="#0a0a0a" stroke="white" stroke-width="1"/></svg>'
        else:
            # Maximize icon (single square)
            svg = '<svg viewBox="0 0 10 10"><rect x="0" y="0" width="10" height="10" fill="none" stroke="white" stroke-width="1"/></svg>'
        self.btn_maximize.setIcon(self._create_icon_from_svg(svg))
        label = "Restore" if is_maximized else "Maximize"
        self.btn_maximize.setAccessibleName(label)
        self.btn_maximize.setToolTip(label)

    def _set_fullscreen_icon(self, is_fullscreen: bool) -> None:
        """Set the fullscreen button icon based on window state."""
        if is_fullscreen:
            svg = (
                '<svg viewBox="0 0 16 16" fill="none" stroke="white" stroke-width="1.4" '
                'stroke-linecap="round" stroke-linejoin="round">'
                '<path d="M6 2v4H2"/><path d="M6 6 1.5 1.5"/>'
                '<path d="M10 2v4h4"/><path d="M10 6l4.5-4.5"/>'
                '<path d="M6 14v-4H2"/><path d="M6 10l-4.5 4.5"/>'
                '<path d="M10 14v-4h4"/><path d="M10 10l4.5 4.5"/>'
                "</svg>"
            )
        else:
            svg = (
                '<svg viewBox="0 0 16 16" fill="none" stroke="white" stroke-width="1.4" '
                'stroke-linecap="round" stroke-linejoin="round">'
                '<path d="M6 2H2v4"/><path d="M2 2l4.5 4.5"/>'
                '<path d="M10 2h4v4"/><path d="M14 2 9.5 6.5"/>'
                '<path d="M6 14H2v-4"/><path d="M2 14l4.5-4.5"/>'
                '<path d="M10 14h4v-4"/><path d="M14 14 9.5 9.5"/>'
                "</svg>"
            )
        self.btn_fullscreen.setIcon(self._create_icon_from_svg(svg))

    def set_fullscreen_active(self, is_fullscreen: bool) -> None:
        """Update fullscreen button affordances for the current state."""
        self._set_fullscreen_icon(is_fullscreen)
        if is_fullscreen:
            self.btn_fullscreen.setAccessibleName("Exit fullscreen")
            self.btn_fullscreen.setToolTip("Exit fullscreen (Esc or F11)")
            self.btn_fullscreen.setText(FULLSCREEN_EXIT_BUTTON_TEXT)
            self.btn_fullscreen.setStyleSheet(getattr(self, "_fullscreen_btn_style_active", ""))
        else:
            self.btn_fullscreen.setAccessibleName("Enter fullscreen")
            self.btn_fullscreen.setToolTip("Enter fullscreen (F11)")
            self.btn_fullscreen.setText("")
            self.btn_fullscreen.setStyleSheet(getattr(self, "_fullscreen_btn_style", ""))

    def set_maximized_active(self, is_maximized: bool) -> None:
        """Update maximize/restore icon for externally changed window state."""
        self._set_maximize_icon(is_maximized)

    def _toggle_fullscreen(self) -> None:
        """Toggle the parent window's fullscreen state."""
        if hasattr(self._parent, "toggle_fullscreen"):
            self._parent.toggle_fullscreen()

    def _toggle_maximize(self):
        """Toggle between maximized and normal window state."""
        if self._parent.isFullScreen() and hasattr(self._parent, "exit_fullscreen"):
            self._parent.exit_fullscreen()
            return
        if self._parent.isMaximized():
            self._parent.showNormal()
            self._set_maximize_icon(False)
        else:
            self._parent.showMaximized()
            self._set_maximize_icon(True)

    def mousePressEvent(self, event: QMouseEvent):
        """Start window drag on left click."""
        if event.button() == Qt.MouseButton.LeftButton:
            window_pos = self._parent.mapFromGlobal(event.globalPosition().toPoint())
            if not self._parent.isMaximized() and self._parent._get_resize_edge(window_pos):
                # Let Qt propagate edge events to the existing window resize handlers.
                self._drag_pos = None
                event.ignore()
                return
            self._drag_pos = event.globalPosition().toPoint() - self._parent.frameGeometry().topLeft()
            event.accept()

    def mouseMoveEvent(self, event: QMouseEvent):
        """Drag window when mouse moves."""
        if self._parent._resize_edge is not None:
            event.ignore()
            return
        if self._drag_pos is not None and event.buttons() == Qt.MouseButton.LeftButton:
            if self._parent.isFullScreen():
                event.accept()
                return
            # Let the OS run the move: that is what makes drag-to-edge Snap,
            # Snap Layouts and drag-down-to-restore work. Started on the first
            # move, not on press, so a double-click still toggles maximize.
            handle = self._parent.windowHandle()
            try:
                started = bool(handle is not None and handle.startSystemMove())
            except (RuntimeError, TypeError):
                started = False
            if started:
                self._drag_pos = None
                event.accept()
                return
            # If maximized, restore before dragging
            if self._parent.isMaximized():
                self._parent.showNormal()
                self._set_maximize_icon(False)
                # Adjust drag position to keep cursor relative position
                self._drag_pos = QPoint(self._parent.width() // 2, 16)
            self._parent.move(event.globalPosition().toPoint() - self._drag_pos)
            event.accept()

    def mouseReleaseEvent(self, event: QMouseEvent):
        """End window drag."""
        self._drag_pos = None
        if self._parent._resize_edge is not None:
            event.ignore()

    def mouseDoubleClickEvent(self, event: QMouseEvent):
        """Toggle maximize on double-click."""
        if event.button() == Qt.MouseButton.LeftButton:
            if self._parent.isFullScreen() and hasattr(self._parent, "exit_fullscreen"):
                self._parent.exit_fullscreen()
            else:
                self._toggle_maximize()


class _KnowledgeUploadWorker(QThread):
    """Background worker that POSTs a single file to /v1/knowledge.

    Runs off the UI thread because httpx.Client() blocks while the
    classifier + extractor LLM calls run server-side (multi-second).
    """

    completed = Signal(dict)
    failed = Signal(str)

    def __init__(self, path: str, port: int, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._path = path
        self._port = port

    def run(self) -> None:
        from pathlib import Path as _Path

        try:
            import httpx

            from ui.security.bootstrap import load_bootstrap_api_key

            file_path = _Path(self._path)
            if not file_path.exists():
                self.failed.emit("Dropped file no longer exists: %s" % self._path)
                return
            api_key = load_bootstrap_api_key() or ""
            with file_path.open("rb") as fh:
                payload_bytes = fh.read()
            files = {"file": (file_path.name, payload_bytes)}
            with httpx.Client(timeout=60.0) as client:
                resp = client.post(
                    "http://127.0.0.1:%d/v1/knowledge" % self._port,
                    files=files,
                    headers={"X-API-Key": api_key} if api_key else {},
                )
            try:
                payload = resp.json()
            except ValueError:
                self.failed.emit("Knowledge upload returned non-JSON (HTTP %d)" % resp.status_code)
                return
            if resp.status_code >= 400 or not payload.get("ok"):
                err = payload.get("error") or {}
                if isinstance(err, dict):
                    msg = err.get("message") or err.get("code") or "HTTP %d" % resp.status_code
                else:
                    msg = str(err) or "HTTP %d" % resp.status_code
                self.failed.emit(msg)
                return
            data = payload.get("data") or {}
            if isinstance(data, dict):
                data.setdefault("filename", file_path.name)
            self.completed.emit(data if isinstance(data, dict) else {"filename": file_path.name})
        except Exception as exc:
            logger.exception("Knowledge drop upload failed for %s", self._path)
            self.failed.emit(str(exc) or exc.__class__.__name__)


# The app shell's right-click / long-press menu. QWebEngineView's standard menu
# is a web browser's (Back, Forward, Reload, Save page, View page source); in
# the Viola window Back and Reload throw away the app state and a long press on
# a touch screen raised that menu on almost any tap that lingered. Only text
# editing survives: Cut/Copy/Paste/Select all in a text field, Copy on a
# selection, and no menu at all anywhere else.
_EDIT_MENU_ACTIONS: tuple[str | None, ...] = ("Undo", "Redo", None, "Cut", "Copy", "Paste", None, "SelectAll")
_SELECTION_MENU_ACTIONS: tuple[str | None, ...] = ("Copy",)


def shell_context_menu_actions(is_editable: bool, selected_text: str) -> tuple[str | None, ...]:
    """WebAction names (None = separator) for the shell's context menu; () = no menu."""
    if is_editable:
        return _EDIT_MENU_ACTIONS
    if (selected_text or "").strip():
        return _SELECTION_MENU_ACTIONS
    return ()


class _KnowledgeAwareWebView(QWebEngineView):
    """Main React webview that routes file drops through /v1/knowledge.

    QWebEngineView's default drop behavior in an embedded context is unreliable:
    file drops are routed through the page's createWindow() instead of being
    dispatched to JS drop event listeners. In Viola that opens an OAuth
    "Sign In" popup (see _OAuthPopupWindow) which then navigates to the
    file:// URL — confusing and not what the user wants.

    This subclass intercepts drag/drop at the Qt level, posts each dropped
    file to /v1/knowledge via a background httpx call, and forwards the
    classifier result to the React app via runJavaScript() with a
    `viola:knowledge-ingest-result` CustomEvent that KnowledgeDropZone
    listens for.
    """

    def __init__(self, port: int = DEFAULT_API_PORT, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._knowledge_port = port
        self._knowledge_workers: list[_KnowledgeUploadWorker] = []
        self.setAcceptDrops(True)

    def contextMenuEvent(self, event) -> None:
        """Show only the text-editing menu (see shell_context_menu_actions)."""
        try:
            request = self.lastContextMenuRequest()
            is_editable = bool(request is not None and request.isContentEditable())
            selected = request.selectedText() if request is not None else ""
        except (AttributeError, RuntimeError):
            is_editable, selected = False, ""
        names = shell_context_menu_actions(is_editable, selected)
        if not names:
            event.accept()
            return
        menu = QMenu(self)
        menu.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        for name in names:
            if name is None:
                menu.addSeparator()
                continue
            action = self.pageAction(getattr(QWebEnginePage.WebAction, name))
            if action is not None:
                menu.addAction(action)
        menu.popup(event.globalPos())
        event.accept()

    @staticmethod
    def _has_local_files(event) -> bool:
        mime = event.mimeData()
        if mime is None or not mime.hasUrls():
            return False
        return any(url.isLocalFile() for url in mime.urls())

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if self._has_local_files(event):
            event.acceptProposedAction()
            self._js_dispatch("viola:knowledge-drag-start", {})
            return
        super().dragEnterEvent(event)

    def dragMoveEvent(self, event: QDragMoveEvent) -> None:
        if self._has_local_files(event):
            event.acceptProposedAction()
            return
        super().dragMoveEvent(event)

    def dragLeaveEvent(self, event: QDragLeaveEvent) -> None:
        self._js_dispatch("viola:knowledge-drag-end", {})
        super().dragLeaveEvent(event)

    def dropEvent(self, event: QDropEvent) -> None:
        if not self._has_local_files(event):
            super().dropEvent(event)
            return
        local_paths = [url.toLocalFile() for url in event.mimeData().urls() if url.isLocalFile()]
        if not local_paths:
            super().dropEvent(event)
            return
        event.acceptProposedAction()
        self._js_dispatch("viola:knowledge-drag-end", {})
        self._js_dispatch(
            "viola:knowledge-uploading",
            {
                "count": len(local_paths),
                "filenames": [_filename_only(p) for p in local_paths],
            },
        )
        for path in local_paths:
            self._spawn_upload(path)

    def _spawn_upload(self, path: str) -> None:
        worker = _KnowledgeUploadWorker(path, self._knowledge_port, self)
        worker.completed.connect(self._on_upload_completed)
        worker.failed.connect(self._on_upload_failed)
        worker.finished.connect(lambda w=worker: self._reap_worker(w))
        self._knowledge_workers.append(worker)
        worker.start()

    def _reap_worker(self, worker: _KnowledgeUploadWorker) -> None:
        if worker in self._knowledge_workers:
            self._knowledge_workers.remove(worker)
        worker.deleteLater()

    @Slot(dict)
    def _on_upload_completed(self, result: dict) -> None:
        self._js_dispatch("viola:knowledge-ingest-result", {"ok": True, "result": result})

    @Slot(str)
    def _on_upload_failed(self, message: str) -> None:
        self._js_dispatch("viola:knowledge-ingest-result", {"ok": False, "error": message})

    def _js_dispatch(self, event_name: str, detail: dict) -> None:
        import json as _json

        page = self.page()
        if page is None:
            return
        js = "window.dispatchEvent(new CustomEvent(%s, {detail: %s}))" % (
            _json.dumps(event_name),
            _json.dumps(detail, default=str),
        )
        page.runJavaScript(js)


def _filename_only(path: str) -> str:
    from pathlib import Path as _Path

    return _Path(path).name


class ViolaWebViewWindow(QMainWindow):
    """Main window using WebView to display React UI."""

    # Resize edge detection margin
    RESIZE_MARGIN = 8

    # Thread-safe bridge: the update scheduler fires its callback from a daemon
    # thread; this signal queues the event onto the Qt main-thread event loop so
    # the banner widget can be updated safely.  Qt::QueuedConnection is the
    # default for cross-thread signal-slot pairs, so no explicit connection type
    # is needed — emitting from any thread is safe.
    _update_event_received = Signal(dict)

    # Second half of the same bridge: native-apply STAGING (the Velopack
    # download + signature verify) runs on a worker thread because the package
    # is hundreds of megabytes, and its outcome has to come back to the main
    # thread before any widget is touched or any apply is attempted.
    _update_staged = Signal(dict)

    def __init__(self, port: int = DEFAULT_API_PORT, parent=None):
        super().__init__(parent)
        self.port = port
        self._coordinator = None
        self._bootstrap = None
        self._resize_edge: str | None = None
        self._resize_start_pos: QPoint | None = None
        self._resize_start_geometry: QRect | None = None
        self._force_quit = False
        self._react_ui_loaded = False
        self._react_ui_load_url: str | None = None
        self._react_ui_load_failed = False
        self._was_maximized_before_fullscreen = False
        self._geometry_before_fullscreen: QRect | None = None
        self._video_fullscreen_active = False
        self._video_fullscreen_owns_window = False
        self._fullscreen_hides_title_bar = False
        self._fullscreen_title_bar_revealed = False
        self._fullscreen_title_bar_hide_timer: QTimer | None = None
        self._fullscreen_hint: QLabel | None = None
        self._fullscreen_hint_opacity: QGraphicsOpacityEffect | None = None
        self._fullscreen_hint_fade_in: QPropertyAnimation | None = None
        self._fullscreen_hint_fade_out: QPropertyAnimation | None = None
        self._setup_fullscreen_title_bar_hide_timer()
        self._setup_window()
        self._setup_ui()
        # The startup maximized state was applied before the title bar existed,
        # so its state-change event could not update the maximize/restore glyph.
        self._sync_title_bar_window_state()
        self._setup_fullscreen_shortcuts()
        self._setup_tray_icon()
        self._setup_web_notification_presenter()
        # Wire the thread-safe update-event bridge to the banner handler.
        self._update_event_received.connect(self._on_update_event)
        self._update_staged.connect(self._on_update_staged)
        # Native-apply staging bookkeeping: which version is already downloaded
        # and verified on disk, and whether a staging worker is in flight (the
        # scheduler re-fires "available" every 4 hours and on every restart).
        self._native_staged_version: str = ""
        self._native_staging_in_flight: bool = False

    def _setup_fullscreen_title_bar_hide_timer(self) -> None:
        """Delay fullscreen chrome hiding to avoid flicker around the reveal edge."""
        timer = QTimer(self)
        timer.setSingleShot(True)
        timer.setInterval(_FULLSCREEN_TITLE_BAR_HIDE_DELAY_MS)
        timer.timeout.connect(self._hide_fullscreen_title_bar_if_needed)
        self._fullscreen_title_bar_hide_timer = timer

        # Cursor-position poll that replaces the removed app-wide mouse event
        # filter (which forced PySide to wrap every event receiver and UAF'd in
        # QtWebEngine teardown). Only runs while fullscreen hides the title bar.
        poll = QTimer(self)
        poll.setInterval(_FULLSCREEN_POINTER_POLL_MS)
        poll.timeout.connect(self._poll_fullscreen_pointer)
        self._fullscreen_pointer_poll_timer = poll

    def _setup_window(self):
        """Configure window properties."""
        self.setWindowTitle("Viola")
        # Frameless window
        self.setWindowFlags(Qt.WindowType.FramelessWindowHint)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, False)

        # Qt exposes logical screen coordinates, including display scaling and
        # reserved taskbar space. Keep the window within that work area, and
        # come back where the user left it (see resolve_window_placement).
        self._apply_startup_placement()

        # Dark background
        self.setStyleSheet("QMainWindow { background-color: #000000; }")

        # Enable mouse tracking for resize cursors
        self.setMouseTracking(True)

    def _available_screen_rects(self) -> list[Rect]:
        primary = QApplication.primaryScreen()
        screens = [primary] if primary is not None else []
        screens += [screen for screen in QApplication.screens() if screen is not primary]
        rects: list[Rect] = []
        for screen in screens:
            geo = screen.availableGeometry()
            rects.append((geo.x(), geo.y(), geo.width(), geo.height()))
        return rects

    def _apply_startup_placement(self) -> None:
        """Set the first-show geometry and maximized state (one rule, every launch)."""
        screens = self._available_screen_rects()
        (x, y, w, h), maximized = resolve_window_placement(load_window_state(), screens)
        self.setMinimumSize(*minimum_size_for(screens[0] if screens else None))
        self.setGeometry(x, y, max(w, self.minimumWidth()), max(h, self.minimumHeight()))
        if maximized:
            # Applied by the first show(), so there is no normal-size flash.
            self.setWindowState(self.windowState() | Qt.WindowState.WindowMaximized)
        logger.info("Main window placement: rect=%s maximized=%s", (x, y, w, h), maximized)
        # Only the real main window (built through _setup_window) remembers
        # its placement; test doubles and helper windows never write the file.
        self._window_state_tracking = True

    def _current_screen_rect(self) -> Rect | None:
        """The work area of the screen this window is on."""
        screen = self.screen()
        if screen is None:
            return None
        geo = screen.availableGeometry()
        return (geo.x(), geo.y(), geo.width(), geo.height())

    def _watch_screens(self) -> None:
        """Follow resolution, scaling and monitor changes while Viola runs."""
        handle = self.windowHandle()
        if handle is None or handle is getattr(self, "_watched_window_handle", None):
            return
        self._watched_window_handle = handle
        handle.screenChanged.connect(self._on_window_screen_changed)
        app = QApplication.instance()
        if getattr(self, "_screens_watched", False) or app is None:
            return
        self._screens_watched = True
        app.screenAdded.connect(self._watch_screen)
        for screen in app.screens():
            self._watch_screen(screen)

    def _watch_screen(self, screen) -> None:
        screen.availableGeometryChanged.connect(self._on_screen_geometry_changed)

    def _on_window_screen_changed(self, _screen=None) -> None:
        """Moved to another monitor: only the size limit follows (it may be mid-drag)."""
        self.setMinimumSize(*minimum_size_for(self._current_screen_rect()))

    def _on_screen_geometry_changed(self, _geometry=None) -> None:
        """The screen itself changed: keep the whole window, title bar buttons included, on it.

        The minimum size used to be fixed at launch, so after a switch to
        1024x768 (819 logical pixels wide at 125%) the window stayed 1024 wide
        and its Close button was past the edge with no way to shrink it.
        """
        screen = self._current_screen_rect()
        if screen is None or screen[2] <= 0 or screen[3] <= 0:
            return
        self.setMinimumSize(*minimum_size_for(screen))
        self._fit_window_to(screen)

    def _fit_window_to(self, screen: Rect) -> None:
        before_fullscreen = getattr(self, "_geometry_before_fullscreen", None)
        if before_fullscreen is not None:
            self._geometry_before_fullscreen = QRect(*_fit_into(before_fullscreen.getRect(), screen))
        if self.isFullScreen() or self.isMaximized() or self.isMinimized():
            return
        current = self.geometry().getRect()
        fitted = _fit_into(current, screen)
        if fitted != current:
            self.setGeometry(*fitted)

    def _fit_oversized_window(self) -> None:
        """Back to normal size on a screen the remembered rectangle no longer fits."""
        screen = self._current_screen_rect()
        if screen is not None and (self.width() >= screen[2] or self.height() >= screen[3]):
            self._fit_window_to(screen)

    def _remember_window_state(self) -> None:
        """Save the normal rectangle and maximized flag for the next launch."""
        if not getattr(self, "_window_state_tracking", False):
            return
        if self.isMinimized():
            return
        if self.isFullScreen():
            maximized = self._was_maximized_before_fullscreen
        else:
            maximized = self.isMaximized()
        geo = self.normalGeometry() if (maximized or self.isFullScreen()) else self.geometry()
        if not geo.isValid() or geo.width() <= 0 or geo.height() <= 0:
            geo = self.geometry()
        save_window_state((geo.x(), geo.y(), geo.width(), geo.height()), maximized)

    def restore_window(self) -> None:
        """Bring the window back (tray, second launch) without dropping maximized.

        A window coming back from the tray (hidden) or the taskbar (minimized)
        also gets its page surface refreshed shortly after it is on screen:
        1.0.5 build 7 showed an all-black window for 20+ s after a second
        launch brought it back from the tray, a click did not repaint it and
        only a size change (maximize) did. ``_refresh_page_surface`` makes that
        size change itself.
        """
        was_off_screen = not self.isVisible() or self.isMinimized()
        if self.windowState() & Qt.WindowState.WindowMaximized:
            self.showMaximized()
        else:
            self.showNormal()
        self.raise_()
        self.activateWindow()
        logger.info("Window restored: in_front=%s", force_foreground(int(self.winId())))
        if was_off_screen:
            QTimer.singleShot(_RESTORE_SURFACE_REFRESH_MS, self._refresh_page_surface)

    def _refresh_page_surface(self) -> None:
        """Make the web page draw a fresh frame, the way a resize does.

        The page view is shrunk by one pixel and handed straight back its
        layout geometry. Chromium treats that as a new surface size and sends
        a new frame, which replaces a black or stale picture left from while
        the window was hidden. Never raises.
        """
        view = getattr(self, "webview", None)
        if view is None or not self.isVisible() or self.isMinimized():
            return
        try:
            width, height = view.width(), view.height()
            if width < 2 or height < 2:
                return
            view.resize(width, height - 1)
            stack = getattr(self, "_content_stack", None)
            layout = stack.layout() if stack is not None else None
            if layout is not None:
                layout.setGeometry(stack.contentsRect())
            else:
                view.resize(width, height)
            view.update()
            logger.info("Window restored: page surface refreshed (%dx%d)", width, height)
        except RuntimeError:
            logger.debug("Page surface refresh skipped", exc_info=True)

    def _start_surface_watchdog(self) -> None:
        """Keep checking that the page really reaches the screen. Never raises."""
        try:
            if getattr(self, "_surface_watchdog", None) is None:
                from ui.qt_native.surface_watchdog import SurfaceWatchdog

                self._surface_watchdog = SurfaceWatchdog(
                    self,
                    recover=self._recover_surface,
                    probe_allowed=self._surface_probe_allowed,
                )
            self._surface_watchdog.start()
        except (ImportError, RuntimeError):
            logger.exception("Surface watchdog not started")

    def _surface_probe_allowed(self) -> bool:
        """True when the page's bottom-right corner should be on screen right now."""
        if not self.isVisible() or self.isMinimized():
            return False
        if getattr(self, "_browser_overlay_placed", False):
            return False  # the agent browser view may cover the corner
        native_video = getattr(self, "_native_video", None)
        if native_video is not None and native_video.is_on_screen:
            return False  # so may the native video player
        stack = getattr(self, "_content_stack", None)
        if stack is not None and stack.currentIndex() != 0:
            return False  # the video surface is showing instead of the page
        update_banner = getattr(self, "update_banner", None)
        return not (update_banner is not None and update_banner.isVisible())

    def _recover_surface(self, rung) -> None:
        """Run one step of the surface watchdog's recovery ladder."""
        from ui.qt_native.surface_watchdog import Rung

        if rung is Rung.REDRAW_VIEW:
            self._refresh_page_surface()
        elif rung is Rung.RESIZE_WINDOW:
            self._bounce_window_size()
        elif rung is Rung.REBUILD_WINDOW:
            self._rebuild_native_window()
        else:
            self.webview.reload()

    def _bounce_window_size(self) -> None:
        """Change the window's own size and back: a new swap chain size.

        This is what the maximize button did when it cured the black window in
        build 7, where a click did not.
        """
        if self.isFullScreen():
            self._refresh_page_surface()
        elif self.isMaximized():
            self.showNormal()
            QTimer.singleShot(_SURFACE_BOUNCE_MS, self.showMaximized)
        else:
            geometry = QRect(self.geometry())
            self.setGeometry(geometry.adjusted(0, 0, 0, -1))
            QTimer.singleShot(_SURFACE_BOUNCE_MS, lambda: self.setGeometry(geometry))

    def _rebuild_native_window(self) -> None:
        """Give the window a new native window and so a new swap chain.

        Changing a window flag makes Qt destroy and recreate the native window
        and hand every embedded view the new one, the same path Qt takes when
        it changes a window's surface type. The page and its audio keep running.
        """
        state = self.windowState()
        fullscreen = self.isFullScreen()
        self._snap_styles_applied = False
        self._touch_keyboard = None
        self.setWindowFlags(self.windowFlags() ^ Qt.WindowType.WindowContextHelpButtonHint)
        self.setWindowState(state)
        self.show()
        self.raise_()
        self.activateWindow()
        if fullscreen:
            mark_taskbar_fullscreen(int(self.winId()), True)
        QTimer.singleShot(_RESTORE_SURFACE_REFRESH_MS, self._refresh_page_surface)

    def _sync_title_bar_window_state(self) -> None:
        """Make the maximize/restore and fullscreen glyphs match the window now."""
        title_bar = getattr(self, "title_bar", None)
        if title_bar is None:
            return
        is_fullscreen = self.isFullScreen()
        title_bar.set_fullscreen_active(is_fullscreen)
        title_bar.set_maximized_active(self.isMaximized() and not is_fullscreen)

    def showEvent(self, event) -> None:
        """Give the native window the styles Windows Snap needs, once it exists."""
        super().showEvent(event)
        self._watch_screens()
        # Shown again from the tray or a second launch without a state change:
        # re-read the state so the glyph never says "maximize" while maximized.
        self._sync_title_bar_window_state()
        if sys.platform == "win32" and not self.isFullScreen():
            # Set first: SWP_FRAMECHANGED inside _apply_snap_styles sends
            # WM_NCCALCSIZE synchronously, and nativeEvent must already answer
            # it or Windows draws a caption strip until the next resize.
            already_applied = getattr(self, "_snap_styles_applied", False)
            self._snap_styles_applied = True
            try:
                if _apply_snap_styles(int(self.winId())):
                    logger.info("Main window: Windows Snap styles applied")
            except Exception as exc:  # noqa: BLE001, RUF100 - Snap is a nicety; never break showing the window
                self._snap_styles_applied = already_applied
                logger.warning("Could not enable Windows Snap for the main window: %s", exc)

    def nativeEvent(self, event_type, message):
        """Keep the frameless look after adding the Snap styles (Windows only)."""
        if getattr(self, "_snap_styles_applied", False) and sys.platform == "win32":
            try:
                from ctypes import wintypes

                msg = wintypes.MSG.from_address(int(message))
                if msg.message == _WM_NCCALCSIZE:
                    # Not gated on isFullScreen(): leaving full screen for a
                    # maximized window, Windows sends this while Qt still says
                    # full screen, and the page was laid out with the overhang,
                    # 14 px past the right edge. A full screen window is never
                    # zoomed, so _handle_nccalcsize leaves it alone by itself.
                    _handle_nccalcsize(int(msg.hWnd), int(msg.lParam))
                    return True, 0
            except Exception as exc:  # noqa: BLE001, RUF100 - fall back to Qt's own handling
                logger.debug("nativeEvent fallback: %s", exc)
        return super().nativeEvent(event_type, message)

    def _setup_ui(self):
        """Create the UI with custom title bar and webview."""
        # Central widget with vertical layout
        central = QWidget()
        central.setStyleSheet("background-color: #000000;")
        central.setMouseTracking(True)
        self.setCentralWidget(central)

        layout = QVBoxLayout(central)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        # Kept so a docked touch keyboard can lift the page above itself.
        self._central_layout = layout

        # Custom title bar
        self.title_bar = CustomTitleBar(self)
        self.title_bar.setMouseTracking(True)
        layout.addWidget(self.title_bar)

        # Update banner — hidden by default; shown by _on_update_event when the
        # scheduler emits an "available" event.  Lives below the title bar and
        # above the content area so it is always visible without covering content.
        from ui.qt_native.update_banner import UpdateBanner

        self.update_banner = UpdateBanner(self)
        self.update_banner.remind_later_requested.connect(self._on_update_remind_later)
        self.update_banner.install_now_requested.connect(self._on_update_download_requested)
        layout.addWidget(self.update_banner)

        # Content area: QStackedWidget with webview (index 0) and video (index 1)
        self._content_stack = QStackedWidget()
        self._content_stack.setStyleSheet("background-color: #000000;")
        self._content_stack.setMouseTracking(True)

        # WebView with custom page for console capture (stack index 0)
        # Knowledge-aware subclass routes file drops through /v1/knowledge instead of
        # letting Qt navigate to file:// (which used to open the OAuth Sign-In popup).
        self.webview = _KnowledgeAwareWebView(port=self.port)
        self.webview.setMouseTracking(True)
        self._console_page = ConsoleCapturePage(
            parent=self.webview,
            report_frontend_errors=True,
            allowed_local_ports={self.port},
            # Trusted main shell — the ONLY page that gets the native `viola`
            # bridge (issue #2748). The browser-overlay page below is left at the
            # default expose_bridge=False so untrusted third-party content it loads
            # cannot reach generateWsAuthToken()/openExternalUrl().
            expose_bridge=True,
        )
        self.webview.setPage(self._console_page)
        self._console_page.set_startup_retry_handler(self._retry_startup)
        # ``loadingChanged`` carries the URL for the completed navigation.  That
        # lets us ignore the local ``setHtml`` loading/error surfaces rather than
        # mistaking either one for a successfully loaded React shell.
        self._console_page.loadingChanged.connect(self._on_page_loading_changed)
        # Inject the desktop credential globals (API key / base+cloud URL /
        # short-lived WS auth token) at DocumentCreation so EVERY page load and
        # reload has them BEFORE any page script runs. A page reload closes the
        # /ws/events socket (code 1001) and destroys the JS realm; recovery is
        # 100% the reloaded page's mount-time connect, which needs these globals
        # present when React first renders. The prior post-loadFinished
        # runJavaScript one-shot RACED the reloaded React bundle -> BackendReadyGate
        # missed the API key and latched into the "Open Viola Desktop" wall -> no
        # /ws/events socket for the whole call. This mirrors the window.viola
        # placeholder that was moved onto the same DocumentCreation path for the
        # identical race reason.
        self._install_or_refresh_credentials_script()
        # Re-mint the short-lived WS token after each load so the NEXT navigation
        # carries a currently-valid (<30s TTL) token; api_key/base/cloud are
        # constant, so a signed-in reload always finds them present regardless.
        self.webview.loadFinished.connect(self._refresh_credentials_after_load)
        self.webview.loadFinished.connect(self._reconnect_bridge_after_reload)
        self.webview.loadFinished.connect(self._return_keyboard_to_page)
        self.webview.setStyleSheet("background-color: #000000;")
        self.webview.setHtml(_LOADING_HTML)  # breathing icon while backend starts
        self._content_stack.addWidget(self.webview)

        # Video overlay (stack index 1) — optional, requires QtMultimediaWidgets
        self._video_overlay = None
        try:
            from ui.qt_native.video_overlay import VideoOverlayWidget

            self._video_overlay = VideoOverlayWidget(parent=self)
            self._video_overlay.setMouseTracking(True)
            self._content_stack.addWidget(self._video_overlay)
            self._video_overlay.play_pause_requested.connect(self._on_video_play_pause)
            self._video_overlay.fullscreen_requested.connect(self._on_video_fullscreen)
            logger.info("VideoOverlayWidget created for local video playback")
        except ImportError:
            logger.debug("VideoOverlayWidget not available (QtMultimediaWidgets missing)")

        # Browser-native playback webview — floating overlay QWebEngineView
        # for browser-native music playback.  Shares the persistent cookie profile
        # with the main webview so YouTube Music / Spotify logins persist.
        # ProcTap captures audio from ALL QtWebEngineProcess instances at the OS
        # mixer level, so this webview produces audio even when not visible.
        #
        # This is NOT in the QStackedWidget — it's a child of _content_stack,
        # positioned absolutely over the media area via update_browser_overlay_bounds().
        self._browser_webview: QWebEngineView | None = None
        self._browser_overlay_rect: QRect | None = None
        self._browser_overlay_user_visible: bool = False
        self._browser_overlay_mode: str = ""
        # React's browser stage surface is on screen with nothing above it.
        self._browser_overlay_surface_active: bool = False
        # The view sits at the stage rect (not parked off screen).
        self._browser_overlay_placed: bool = False
        self._browser_overlay_shortcuts: tuple = ()
        try:
            # Desktop agentic browsing always uses the embedded CDP browser,
            # so the overlay webview is created unconditionally.
            self._browser_webview = QWebEngineView(self._content_stack)
            self._browser_webview.setMouseTracking(True)
            browser_page = ConsoleCapturePage(parent=self._browser_webview, report_frontend_errors=False)
            browser_page.set_new_window_policy(_NEW_WINDOW_POLICY_CURRENT_PAGE)
            self._browser_webview.setPage(browser_page)
            self._browser_webview.setStyleSheet("background-color: #000000;")

            # Same settings as main webview — JS, plugins, autoplay, etc.
            bsettings = self._browser_webview.settings()
            bsettings.setAttribute(QWebEngineSettings.WebAttribute.LocalStorageEnabled, True)
            bsettings.setAttribute(QWebEngineSettings.WebAttribute.JavascriptEnabled, True)
            bsettings.setAttribute(QWebEngineSettings.WebAttribute.PlaybackRequiresUserGesture, False)
            bsettings.setAttribute(
                QWebEngineSettings.WebAttribute.LocalContentCanAccessRemoteUrls,
                True,
            )
            bsettings.setAttribute(QWebEngineSettings.WebAttribute.PluginsEnabled, True)
            bsettings.setAttribute(QWebEngineSettings.WebAttribute.AllowRunningInsecureContent, True)
            bsettings.setAttribute(QWebEngineSettings.WebAttribute.FullScreenSupportEnabled, True)
            bsettings.setAttribute(QWebEngineSettings.WebAttribute.WebGLEnabled, True)
            bsettings.setAttribute(QWebEngineSettings.WebAttribute.Accelerated2dCanvasEnabled, True)

            self._browser_webview.page().setBackgroundColor(Qt.GlobalColor.black)
            # "Done" button in injected login chrome calls window.close()
            browser_page.windowCloseRequested.connect(self.request_browser_overlay_close)
            # Hidden by default — shown via show_browser_overlay()
            self._browser_webview.hide()
            self._install_browser_overlay_shortcuts()
            # STAGE-CDP-TARGET-ID: capture the overlay page's exact Chromium
            # target id so the Playwright CDP client can bind to THIS
            # overlay's target instead of guessing among non-local page targets. The
            # devToolsId is assigned when the page is constructed and is
            # stable for the page's lifetime (survives navigation, reload,
            # renderer crash). Robust against any future code that
            # re-introduces an in-process Chromium target.
            #
            # The data:text/html title marker is kept as a defense-in-depth
            # fallback in case devToolsId is unavailable on some Qt build:
            # target picker tries devToolsId first, then title.
            from PySide6.QtCore import QUrl

            _marker_html = (
                "data:text/html;charset=utf-8,"
                "<html><head><title>__viola_stage_overlay__</title></head>"
                "<body style='margin:0;background:#000;'></body></html>"
            )
            self._browser_webview.setUrl(QUrl(_marker_html))
            try:
                self._browser_webview_target_id = str(browser_page.devToolsId() or "")
            except (AttributeError, RuntimeError) as exc:
                self._browser_webview_target_id = ""
                logger.debug("Stage overlay devToolsId unavailable on this Qt build: %s", exc)
            # Publish so the Playwright CDP client can bind directly without guessing.
            try:
                from services.cdp_target import set_preferred_target_id

                set_preferred_target_id(self._browser_webview_target_id or None)
            except ImportError:
                logger.debug("cdp_target service not available; skipping preferred target registration")
                pass
            logger.info(
                "Browser-native QWebEngineView created as overlay child (hidden) "
                "with stage CDP marker + target_id=%s",
                (self._browser_webview_target_id[:8] if self._browser_webview_target_id else "?"),
            )
        except Exception as exc:
            logger.debug("Browser-native webview not created: %s", exc)

        # CEF YouTube video container — plain QWidget whose HWND is passed to
        # CefBrowserManager for windowed rendering.  Hidden by default.
        self._cef_widget: QWidget | None = None
        try:
            self._cef_widget = QWidget(self._content_stack)
            self._cef_widget.setStyleSheet("background-color: #000000;")
            self._cef_widget.setMouseTracking(True)
            self._cef_widget.hide()
            logger.info("CEF video container widget created (hidden)")
        except Exception as exc:
            logger.debug("CEF video container not created: %s", exc)

        self._content_stack.setCurrentIndex(0)
        layout.addWidget(self._content_stack)
        self.webview.setFocus()

        # Configure webview settings
        settings = self.webview.settings()
        settings.setAttribute(QWebEngineSettings.WebAttribute.LocalStorageEnabled, True)
        settings.setAttribute(QWebEngineSettings.WebAttribute.JavascriptEnabled, True)
        settings.setAttribute(QWebEngineSettings.WebAttribute.PlaybackRequiresUserGesture, False)
        settings.setAttribute(QWebEngineSettings.WebAttribute.LocalContentCanAccessRemoteUrls, True)
        # Additional settings for YouTube music video playback
        settings.setAttribute(QWebEngineSettings.WebAttribute.PluginsEnabled, True)
        settings.setAttribute(QWebEngineSettings.WebAttribute.AllowRunningInsecureContent, True)
        settings.setAttribute(QWebEngineSettings.WebAttribute.FullScreenSupportEnabled, True)
        settings.setAttribute(QWebEngineSettings.WebAttribute.WebGLEnabled, True)
        settings.setAttribute(QWebEngineSettings.WebAttribute.Accelerated2dCanvasEnabled, True)

        # Set background to black (prevents white flash while waiting)
        self.webview.page().setBackgroundColor(Qt.GlobalColor.black)

        # Wire ViolaBridge on the main webview page to this window
        # so setBrowserOverlayBounds() calls from React reach our overlay methods.
        self._install_native_video()
        if hasattr(self._console_page, "_bridge"):
            self._console_page._bridge.set_window(self)

        self._setup_fullscreen_hint()
        self._setup_fullscreen_exit_button()

    def _setup_fullscreen_shortcuts(self) -> None:
        """Install Qt-level fullscreen key handling for WebEngine focus cases.

        Scoped filters, NOT app.installEventFilter: an application-wide
        Python event filter wraps every event receiver in the process into a
        Python object (same crash + per-event-overhead mechanism as a Python
        notify override; see #1500/#1674 and CL-20260714-c6b9). WebEngine
        input lands on the view's focusProxy (Chromium's internal delegate
        widget), so filter the window, the view, and the focusProxy — and
        re-install on ChildAdded in eventFilter(), because Chromium recreates
        the delegate widget on render-process restart.
        """
        self.installEventFilter(self)
        webview = getattr(self, "webview", None)
        if webview is not None:
            webview.installEventFilter(self)
            proxy = webview.focusProxy()
            if proxy is not None:
                proxy.installEventFilter(self)

    # -- Windows touch keyboard ----------------------------------------------

    def show_touch_keyboard(self) -> bool:
        """Show the touch keyboard (tablet posture only) and track a docked one."""
        from ui.qt_native.touch_input import TouchKeyboard, is_touch_first

        if not is_touch_first():
            return False
        keyboard = getattr(self, "_touch_keyboard", None)
        if keyboard is None:
            keyboard = TouchKeyboard(int(self.winId()))
            self._touch_keyboard = keyboard
        shown = keyboard.try_show()
        self._start_touch_keyboard_poll()
        return shown

    def _start_touch_keyboard_poll(self) -> None:
        timer = getattr(self, "_touch_keyboard_timer", None)
        if timer is None:
            timer = QTimer(self)
            timer.setInterval(_TOUCH_KEYBOARD_POLL_MS)
            timer.timeout.connect(self._poll_touch_keyboard)
            self._touch_keyboard_timer = timer
        self._touch_keyboard_idle_polls = 0
        if not timer.isActive():
            timer.start()

    def _poll_touch_keyboard(self) -> None:
        """Lift the page above the touch keyboard; stop once it is gone."""
        from ui.qt_native.touch_input import Rect, bottom_inset_for, floating_inset_for, floating_keyboard_rect

        keyboard = getattr(self, "_touch_keyboard", None)
        occluded = keyboard.occluded_rect() if keyboard is not None else None
        inset = 0
        screen = self.screen()
        if occluded is not None and screen is not None:
            area = screen.geometry()
            geo = self.geometry()
            # A docked keyboard is anchored to the bottom of the screen; use
            # only its height so the rectangle's coordinate origin cannot matter.
            docked = Rect(area.x(), area.y() + area.height() - occluded.height, area.width(), occluded.height)
            inset = bottom_inset_for(Rect(geo.x(), geo.y(), geo.width(), geo.height()), docked)
        elif screen is not None:
            # Floating: Windows reports no covered area, so ask where it is.
            # Its window is in physical pixels, the Qt geometry is not.
            found = floating_keyboard_rect()
            if found is not None:
                scale = self.devicePixelRatioF() or 1.0
                geo = self.geometry()
                keyboard = Rect(found.x / scale, found.y / scale, found.width / scale, found.height / scale)
                inset = floating_inset_for(Rect(geo.x(), geo.y(), geo.width(), geo.height()), keyboard)
        self._apply_touch_keyboard_inset(inset)
        if inset:
            self._touch_keyboard_idle_polls = 0
            return
        self._touch_keyboard_idle_polls = getattr(self, "_touch_keyboard_idle_polls", 0) + 1
        if self._touch_keyboard_idle_polls >= _TOUCH_KEYBOARD_IDLE_POLLS:
            timer = getattr(self, "_touch_keyboard_timer", None)
            if timer is not None:
                timer.stop()

    def _apply_touch_keyboard_inset(self, inset: int) -> None:
        layout = getattr(self, "_central_layout", None)
        if layout is None or getattr(self, "_touch_keyboard_inset", 0) == inset:
            return
        self._touch_keyboard_inset = inset
        layout.setContentsMargins(0, 0, 0, inset)
        logger.info("Touch keyboard inset: %spx", inset)

    def _setup_fullscreen_hint(self) -> None:
        """Create the floating fullscreen-exit hint pill."""
        from ui.qt_native.touch_input import has_touch_screen

        hint = QLabel(_FULLSCREEN_HINT_TEXT_TOUCH if has_touch_screen() else _FULLSCREEN_HINT_TEXT, self)
        hint.setObjectName("fullscreenHintPill")
        hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        hint.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        hint.setStyleSheet("""
            QLabel#fullscreenHintPill {
                background-color: rgba(11, 9, 7, 238);
                color: #f8e6c6;
                border: 1px solid rgba(189, 139, 78, 210);
                border-radius: 16px;
                padding: 8px 16px;
                font-size: 13px;
                font-weight: 600;
            }
            """)
        opacity = QGraphicsOpacityEffect(hint)
        opacity.setOpacity(0.0)
        hint.setGraphicsEffect(opacity)
        hint.adjustSize()
        hint.hide()

        self._fullscreen_hint = hint
        self._fullscreen_hint_opacity = opacity

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        """Handle fullscreen keys before WebEngine/React only when needed."""
        # Chromium recreates the webview's internal delegate widget (the
        # focusProxy) on render-process restart; catch it at birth so key
        # events keep flowing to the scoped filter set (#1500/#1674 —
        # replaces the app-wide filter that wrapped every event receiver in
        # Python).
        if event.type() == QEvent.Type.ChildAdded and watched is getattr(self, "webview", None):
            child = event.child()
            if isinstance(child, QWidget):
                child.installEventFilter(self)
                # Not the page's input widget yet; it is once this event is done.
                QTimer.singleShot(0, self._return_keyboard_to_page)

        if event.type() == QEvent.Type.TouchBegin and self._handle_fullscreen_title_bar_touch(watched, event):
            event.accept()
            return True

        if event.type() in (
            QEvent.Type.MouseMove,
            QEvent.Type.MouseButtonPress,
        ) and isinstance(event, QMouseEvent):
            if self._handle_fullscreen_title_bar_pointer(watched, event):
                event.accept()
                return True

        if event.type() == QEvent.Type.KeyPress and isinstance(event, QKeyEvent):
            key = event.key()
            if key == Qt.Key.Key_F11:
                self.toggle_fullscreen()
                event.accept()
                return True
            if key == Qt.Key.Key_Escape and self.isFullScreen():
                self.exit_fullscreen()
                event.accept()
                return True
            # Ctrl+Q (Cmd+Q on macOS) quits for real, the same as the tray
            # menu's Quit and (by default) the window's X.
            if key == Qt.Key.Key_Q and event.modifiers() == Qt.KeyboardModifier.ControlModifier:
                self._quit_app()
                event.accept()
                return True
        return super().eventFilter(watched, event)

    def _return_keyboard_to_page(self, _ok: bool = True) -> None:
        """Give the page the keyboard when it is only the title bar that has it.

        Chromium swaps the page's input widget on the first real page load, and
        Qt then moves the focus on to the next widget, the full screen button:
        what was typed right after opening was lost and the first space went
        full screen. Focus the user put anywhere else is left alone.
        """
        focused = self.focusWidget()
        if focused is None or focused is self or self.title_bar.isAncestorOf(focused):
            self.webview.setFocus()

    def _window_pos_from_mouse_event(self, watched: QObject, event: QMouseEvent) -> QPoint | None:
        """Map mouse events from child widgets into this window's coordinate space."""
        local_pos = event.position().toPoint()
        if isinstance(watched, QWidget):
            if watched is self:
                return local_pos
            return watched.mapTo(self, local_pos)
        if hasattr(event, "globalPosition"):
            return self.mapFromGlobal(event.globalPosition().toPoint())
        return None

    def _handle_fullscreen_title_bar_pointer(self, watched: QObject, event: QMouseEvent) -> bool:
        """Reveal hidden fullscreen chrome near the top edge and hide it away from it."""
        if not self.isFullScreen() or not self._fullscreen_hides_title_bar:
            return False

        window_pos = self._window_pos_from_mouse_event(watched, event)
        if window_pos is None:
            return False

        if window_pos.y() <= _FULLSCREEN_TITLE_BAR_REVEAL_PX:
            was_hidden = self.title_bar.isHidden()
            self._show_fullscreen_title_bar()
            return event.type() == QEvent.Type.MouseButtonPress and was_hidden
        elif window_pos.y() > _FULLSCREEN_TITLE_BAR_HIDE_PX:
            self._schedule_fullscreen_title_bar_hide()
        else:
            hide_timer = getattr(self, "_fullscreen_title_bar_hide_timer", None)
            if hide_timer is not None:
                hide_timer.stop()
        return False

    def _handle_fullscreen_title_bar_touch(self, watched: QObject, event: QEvent) -> bool:
        """A finger tap at the top edge reveals the hidden fullscreen title bar.

        Returns True (consume the tap) only when it revealed a hidden bar, so
        the same tap does not also land on the video or page underneath.
        """
        if not self.isFullScreen() or not getattr(self, "_fullscreen_hides_title_bar", False):
            return False
        try:
            points = event.points()
            if not points:
                return False
            local = points[0].position().toPoint()
        except (AttributeError, RuntimeError, TypeError):
            return False
        if isinstance(watched, QWidget) and watched is not self:
            window_pos = watched.mapTo(self, local)
        else:
            window_pos = local
        if window_pos.y() > max(_FULLSCREEN_TOUCH_REVEAL_PX, _FULLSCREEN_TITLE_BAR_REVEAL_PX):
            return False
        was_hidden = self.title_bar.isHidden()
        self._fullscreen_touch_reveal_until = time.monotonic() + _FULLSCREEN_TOUCH_REVEAL_HOLD_S
        self._show_fullscreen_title_bar()
        # Hide again once the hold is over (unless a mouse is now near the top).
        QTimer.singleShot(int(_FULLSCREEN_TOUCH_REVEAL_HOLD_S * 1000) + 50, self._schedule_fullscreen_title_bar_hide)
        return was_hidden

    def _poll_fullscreen_pointer(self) -> None:
        """Reveal/hide fullscreen title-bar chrome from the polled cursor position.

        Replaces the app-wide mouse event filter. Uses the global cursor mapped
        into window coordinates so it works even when the QtWebEngine view has
        keyboard/mouse focus.
        """
        if not self.isFullScreen() or not self._fullscreen_hides_title_bar:
            return
        from PySide6.QtGui import QCursor

        try:
            y = self.mapFromGlobal(QCursor.pos()).y()
        except Exception:  # noqa: BLE001, RUF100 - best-effort platform guard; must not raise
            return
        if y <= _FULLSCREEN_TITLE_BAR_REVEAL_PX:
            self._show_fullscreen_title_bar()
        elif y > _FULLSCREEN_TITLE_BAR_HIDE_PX:
            self._schedule_fullscreen_title_bar_hide()

    def _setup_fullscreen_exit_button(self) -> None:
        """An Exit fullscreen control for screen readers while the title bar hides.

        A hidden widget is not in the accessibility tree, and only a pointer at
        the top edge brings the title bar back, so UI Automation and screen
        readers had no way out of fullscreen (1.0.5 build 9). This one pixel is
        invisible to the eye and is shown exactly while the bar is hidden.
        """
        button = QPushButton(self)
        button.setAccessibleName("Exit fullscreen")
        button.setStyleSheet("background: transparent; border: none;")
        button.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        button.setGeometry(0, 0, 1, 1)
        button.clicked.connect(self.exit_fullscreen)
        button.hide()
        self._fullscreen_exit_button = button

    def _sync_fullscreen_exit_button(self) -> None:
        button = getattr(self, "_fullscreen_exit_button", None)
        if button is None:
            return
        needed = self.isFullScreen() and self._fullscreen_hides_title_bar and self.title_bar.isHidden()
        button.setVisible(bool(needed))
        if needed:
            button.raise_()

    def _show_fullscreen_title_bar(self) -> None:
        """Show title-bar chrome while fullscreen auto-hide is active."""
        if not self.isFullScreen() or not self._fullscreen_hides_title_bar:
            return
        hide_timer = getattr(self, "_fullscreen_title_bar_hide_timer", None)
        if hide_timer is not None:
            hide_timer.stop()
        self._fullscreen_title_bar_revealed = True
        self.title_bar.show()
        self.title_bar.raise_()
        self._sync_fullscreen_exit_button()
        self._position_fullscreen_hint()

    def _schedule_fullscreen_title_bar_hide(self) -> None:
        """Start the delayed fullscreen chrome hide."""
        if not self.isFullScreen() or not self._fullscreen_hides_title_bar:
            return
        if time.monotonic() < getattr(self, "_fullscreen_touch_reveal_until", 0.0):
            return
        hide_timer = getattr(self, "_fullscreen_title_bar_hide_timer", None)
        if hide_timer is None:
            self._hide_fullscreen_title_bar_if_needed()
            return
        if not hide_timer.isActive():
            hide_timer.start()

    def _hide_fullscreen_title_bar_if_needed(self) -> None:
        """Hide title-bar chrome when fullscreen auto-hide is active."""
        if not self.isFullScreen() or not self._fullscreen_hides_title_bar:
            return
        hide_timer = getattr(self, "_fullscreen_title_bar_hide_timer", None)
        if hide_timer is not None:
            hide_timer.stop()
        self._fullscreen_title_bar_revealed = False
        self.title_bar.hide()
        self._sync_fullscreen_exit_button()
        self._position_fullscreen_hint()

    def _position_fullscreen_hint(self) -> None:
        """Keep the fullscreen hint centered on the active window."""
        if self._fullscreen_hint is None:
            return
        self._fullscreen_hint.adjustSize()
        x = max(0, (self.width() - self._fullscreen_hint.width()) // 2)
        title_offset = self.title_bar.height() if self.title_bar.isVisible() else 0
        y = title_offset + _FULLSCREEN_HINT_TOP_MARGIN
        self._fullscreen_hint.move(x, y)

    def _show_fullscreen_hint(self) -> None:
        """Show a brief non-blocking hint when fullscreen starts."""
        if self._fullscreen_hint is None or self._fullscreen_hint_opacity is None:
            return
        self._hide_fullscreen_hint(immediate=True)
        self._position_fullscreen_hint()
        self._fullscreen_hint.show()
        self._fullscreen_hint.raise_()
        self._fullscreen_hint_opacity.setOpacity(0.0)

        fade_in = QPropertyAnimation(self._fullscreen_hint_opacity, b"opacity", self)
        fade_in.setDuration(_FULLSCREEN_HINT_FADE_MS)
        fade_in.setStartValue(0.0)
        fade_in.setEndValue(1.0)
        fade_in.setEasingCurve(QEasingCurve.Type.OutCubic)
        fade_in.finished.connect(lambda: QTimer.singleShot(_FULLSCREEN_HINT_VISIBLE_MS, self._fade_out_fullscreen_hint))
        self._fullscreen_hint_fade_in = fade_in
        fade_in.start()

    def _fade_out_fullscreen_hint(self) -> None:
        """Fade the fullscreen hint away if fullscreen is still active."""
        if (
            self._fullscreen_hint is None
            or self._fullscreen_hint_opacity is None
            or not self._fullscreen_hint.isVisible()
            or not self.isFullScreen()
        ):
            return

        fade_out = QPropertyAnimation(self._fullscreen_hint_opacity, b"opacity", self)
        fade_out.setDuration(_FULLSCREEN_HINT_FADE_MS)
        fade_out.setStartValue(self._fullscreen_hint_opacity.opacity())
        fade_out.setEndValue(0.0)
        fade_out.setEasingCurve(QEasingCurve.Type.InCubic)
        fade_out.finished.connect(self._fullscreen_hint.hide)
        self._fullscreen_hint_fade_out = fade_out
        fade_out.start()

    def _hide_fullscreen_hint(self, *, immediate: bool = False) -> None:
        """Hide the fullscreen hint and stop in-flight animations."""
        if self._fullscreen_hint_fade_in is not None:
            self._fullscreen_hint_fade_in.stop()
        if self._fullscreen_hint_fade_out is not None:
            self._fullscreen_hint_fade_out.stop()
        if immediate and self._fullscreen_hint_opacity is not None:
            self._fullscreen_hint_opacity.setOpacity(0.0)
        if self._fullscreen_hint is not None:
            self._fullscreen_hint.hide()

    def _sync_video_overlay_fullscreen_state(self, is_fullscreen: bool) -> None:
        """Keep the video overlay's local toggle state aligned with window state."""
        video_overlay = getattr(self, "_video_overlay", None)
        if video_overlay is not None and hasattr(video_overlay, "set_fullscreen_state"):
            video_overlay.set_fullscreen_state(is_fullscreen)

    def _sync_fullscreen_controls(self) -> None:
        """Update chrome, icons, and transient hints for the current window state."""
        is_fullscreen = self.isFullScreen()
        if hasattr(self, "title_bar"):
            self.title_bar.set_fullscreen_active(is_fullscreen)
            self.title_bar.set_maximized_active(self.isMaximized() and not is_fullscreen)
            if is_fullscreen and self._fullscreen_hides_title_bar:
                if self._fullscreen_title_bar_revealed:
                    self.title_bar.show()
                    self.title_bar.raise_()
                else:
                    self.title_bar.hide()
                poll = getattr(self, "_fullscreen_pointer_poll_timer", None)
                if poll is not None and not poll.isActive():
                    poll.start()
            else:
                self._fullscreen_title_bar_revealed = False
                self.title_bar.show()
                poll = getattr(self, "_fullscreen_pointer_poll_timer", None)
                if poll is not None:
                    poll.stop()
        if not is_fullscreen:
            self._fullscreen_hides_title_bar = False
            hide_timer = getattr(self, "_fullscreen_title_bar_hide_timer", None)
            if hide_timer is not None:
                hide_timer.stop()
            poll = getattr(self, "_fullscreen_pointer_poll_timer", None)
            if poll is not None:
                poll.stop()
            self._sync_video_overlay_fullscreen_state(False)
            self._hide_fullscreen_hint(immediate=True)
            # Any way out of window fullscreen (F11, Esc, the title-bar
            # button, an OS shortcut) also ends the voice video mode, so React
            # never keeps a video laid over a normal-size window.
            self._video_fullscreen_active = False
            self._video_fullscreen_owns_window = False
        self._sync_fullscreen_exit_button()
        self._publish_window_fullscreen_state()

    def _publish_window_fullscreen_state(self) -> None:
        """Tell React when window fullscreen or the voice video mode changes."""
        state = (bool(self.isFullScreen()), bool(getattr(self, "_video_fullscreen_active", False)))
        if state == getattr(self, "_published_fullscreen_state", None):
            return
        webview = getattr(self, "webview", None)
        if webview is None:
            return
        self._published_fullscreen_state = state
        detail = json.dumps({"fullscreen": state[0], "video_fullscreen": state[1]})
        try:
            webview.page().runJavaScript(
                "window.dispatchEvent(new CustomEvent('viola:window-fullscreen', {detail: %s}))" % detail
            )
        except RuntimeError:
            logger.debug("Could not publish fullscreen state to React", exc_info=True)

    def set_video_fullscreen(self, enabled: bool) -> dict[str, object]:
        """Enter or leave the voice video full screen and report the result.

        Entering remembers whether the window was already fullscreen (F11): if
        it was, leaving only ends the video layout and the window stays
        fullscreen, because that is how it was before. Leaving when no video
        mode is active ("end full screen" after F11) exits window fullscreen.
        """
        was_active = bool(getattr(self, "_video_fullscreen_active", False))
        if enabled:
            if not was_active:
                owns_window = not self.isFullScreen()
                self._video_fullscreen_active = True
                self._video_fullscreen_owns_window = owns_window
                if owns_window:
                    self.enter_fullscreen(hide_title_bar=True)
        else:
            owns_window = bool(getattr(self, "_video_fullscreen_owns_window", False))
            self._video_fullscreen_active = False
            self._video_fullscreen_owns_window = False
            if self.isFullScreen() and (owns_window or not was_active):
                self.exit_fullscreen()
        self._publish_window_fullscreen_state()
        logger.info(
            "Video fullscreen %s: window fullscreen=%s maximized=%s geometry=%s",
            "on" if enabled else "off",
            self.isFullScreen(),
            self.isMaximized(),
            self.geometry().getRect(),
        )
        return {
            "ok": True,
            "video_fullscreen": bool(getattr(self, "_video_fullscreen_active", False)),
            "window_fullscreen": bool(self.isFullScreen()),
        }

    def enter_fullscreen(self, *, hide_title_bar: bool = True) -> None:
        """Enter fullscreen on the current screen and show the exit hint."""
        if self.isFullScreen():
            self._fullscreen_hides_title_bar = hide_title_bar
            self._fullscreen_title_bar_revealed = False
            self._sync_fullscreen_controls()
            return

        self._was_maximized_before_fullscreen = self.isMaximized()
        # Remember the normal-size rectangle too, so leaving fullscreen puts a
        # restored window back at its exact size and position.
        self._geometry_before_fullscreen = QRect(
            self.normalGeometry() if self._was_maximized_before_fullscreen else self.geometry()
        )
        self._fullscreen_hides_title_bar = hide_title_bar
        self._fullscreen_title_bar_revealed = False
        self._sync_video_overlay_fullscreen_state(True)
        if hide_title_bar:
            self.title_bar.hide()
        else:
            self.title_bar.show()
        self.showFullScreen()
        # Hide the taskbar now, not when the shell notices a few seconds later.
        self.raise_()
        self.activateWindow()
        if mark_taskbar_fullscreen(int(self.winId()), True):
            logger.info("Main window: marked full screen for the taskbar")
        self._sync_fullscreen_controls()
        QTimer.singleShot(0, self._position_fullscreen_hint)
        self._show_fullscreen_hint()

    def exit_fullscreen(self) -> None:
        """Exit fullscreen, restoring the previous maximized state when needed."""
        if not self.isFullScreen():
            return

        restore_maximized = self._was_maximized_before_fullscreen
        restore_geometry = getattr(self, "_geometry_before_fullscreen", None)
        self._geometry_before_fullscreen = None
        self._fullscreen_hides_title_bar = False
        self._fullscreen_title_bar_revealed = False
        self._was_maximized_before_fullscreen = False
        self._sync_video_overlay_fullscreen_state(False)
        hide_timer = getattr(self, "_fullscreen_title_bar_hide_timer", None)
        if hide_timer is not None:
            hide_timer.stop()
        self.title_bar.show()
        self._hide_fullscreen_hint(immediate=True)
        mark_taskbar_fullscreen(int(self.winId()), False)
        if restore_maximized:
            self.showMaximized()
        else:
            self.showNormal()
            if (
                restore_geometry is not None
                and restore_geometry.isValid()
                and self.geometry() != restore_geometry
            ):
                self.setGeometry(restore_geometry)
        self._sync_fullscreen_controls()

    def toggle_fullscreen(self) -> None:
        """Toggle app-level fullscreen from title bar or F11."""
        if self.isFullScreen():
            self.exit_fullscreen()
        else:
            self.enter_fullscreen()

    def changeEvent(self, event: QEvent) -> None:
        """Keep custom chrome in sync with window-state changes."""
        super().changeEvent(event)
        if event.type() == QEvent.Type.WindowStateChange:
            self._sync_fullscreen_controls()
            self._remember_window_state()
            if self.windowState() == Qt.WindowState.WindowNoState:
                # The new geometry is applied after this event.
                QTimer.singleShot(0, self._fit_oversized_window)
            # Back from the taskbar, which does not go through restore_window.
            old_state = event.oldState() if hasattr(event, "oldState") else Qt.WindowState.WindowNoState
            if old_state & Qt.WindowState.WindowMinimized and not self.isMinimized():
                QTimer.singleShot(_RESTORE_SURFACE_REFRESH_MS, self._refresh_page_surface)

    def resizeEvent(self, event: QEvent) -> None:
        """Reposition floating chrome when the window changes size."""
        super().resizeEvent(event)
        self._position_fullscreen_hint()

    def attach_startup_coordinator(self, coordinator):
        """Connect the startup signals while retaining Viola's local surface.

        The first request to the local HTTP UI must wait for the coordinator's
        verified readiness signal.  Navigating before that signal lets Chromium
        replace this branded surface with its own connection-refused document.
        """
        self._coordinator = coordinator
        coordinator.ready.connect(self._on_backend_ready)
        coordinator.failed.connect(self._on_backend_failed)
        coordinator.still_starting.connect(self._on_backend_still_starting)
        logger.info("Startup coordinator attached; waiting for verified backend readiness before UI navigation")

    # ------------------------------------------------------------------
    # Update banner integration
    # ------------------------------------------------------------------

    def set_update_scheduler(self, scheduler: object) -> None:
        """Wire the periodic update scheduler to drive the update banner.

        Called by viola_qt.py's _attach_update_scheduler after constructing the
        scheduler.  The scheduler fires its event_callback from a daemon thread;
        we use the _update_event_received signal (queued connection) to marshal
        the event onto the Qt main thread before touching any widget.

        The scheduler is also passed to the banner so "Later" can call
        scheduler.remind_later() directly.
        """
        self._update_scheduler = scheduler
        if hasattr(self, "update_banner"):
            from utils.update_checker import UpdateCheckScheduler

            if isinstance(scheduler, UpdateCheckScheduler):
                self.update_banner.set_scheduler(scheduler)

    def set_velopack_updater(self, updater: object | None) -> None:
        """Wire the VelopackUpdater to the banner so 'Restart now' can apply.

        Called by viola_qt.py's _attach_update_scheduler after constructing the
        VelopackUpdater (only when NATIVE_SELF_UPDATE_APPLY_SUPPORTED is True).
        While the flag is False this is never called and the banner's updater
        stays None, so "Restart now" is a safe no-op even if somehow shown.
        """
        if hasattr(self, "update_banner"):
            self.update_banner.set_velopack_updater(updater)

    def on_update_event(self, event: dict) -> None:
        """Thread-safe entry point: emit signal to process event on main thread.

        This is the event_callback passed to UpdateCheckScheduler.  It fires from
        a daemon thread; routing through the signal ensures the banner is only
        touched from the Qt main thread.
        """
        try:
            self._update_event_received.emit(dict(event))
        except Exception as exc:  # noqa: BLE001, RUF100
            logger.debug("UpdateBanner: could not emit update event: %s", exc)

    def _on_update_event(self, event: dict) -> None:
        """Handle a scheduler event on the Qt main thread.

        Routes the event type to the correct banner method.  The native-apply
        path is only reached when NATIVE_SELF_UPDATE_APPLY_SUPPORTED is True AND
        the banner has a wired apply client (VelopackUpdater on Windows,
        MacUpdater on macOS).

        Native apply is a TWO-STEP path and this method only ever starts step
        one.  Velopack applies a package that is already on disk: its Rust
        updater resolves ``<packages dir>/<asset filename>`` and fails with
        "Package does not exist on disk" when the download never happened.  So
        an available update must be downloaded + signature-verified
        (``VelopackUpdater.check_and_stage``) BEFORE anything may be offered or
        applied.  That download is hundreds of megabytes, so it runs on a worker
        thread and comes back through ``_update_staged`` -> ``_on_update_staged``,
        which is where the offered banner and the forced apply actually happen.

        Skipping the staging step is the bug this shape exists to prevent: until
        2026-08-04 this method called ``show_native_offered`` / ``apply_and_restart``
        directly, ``check_and_stage`` had zero production callers, and every
        "Restart now" click on a shipped install failed on a package that had
        never been downloaded.
        """
        if not hasattr(self, "update_banner"):
            return

        event_type = str(event.get("type") or "")
        banner = self.update_banner

        if event_type != "available":
            # Non-available events (remind_later, error, max_version_issue) do
            # not currently drive the banner.
            return

        # Determine whether the native-apply path is active for this event.
        native_active = banner._velopack_updater is not None and bool(event.get("native_apply_supported"))

        if not native_active:
            # Native-apply not active — show the manual-reinstall banner.
            banner.show_available(event)
            return

        from updates.update_policy import ApplyDisposition, classify_apply

        decision = classify_apply(event)
        forced = decision.disposition is ApplyDisposition.FORCED
        version = str(event.get("latest_version") or "")

        # Not every apply client separates staging from applying. Velopack does
        # (check_and_stage downloads, apply_updates_and_restart applies a file
        # that must already be on disk), which is why the staging hop exists at
        # all. utils.macos_updater.MacUpdater does NOT: it downloads, verifies
        # signature + notarization, and swaps inside apply_and_restart, and
        # exposes no check_and_stage. Staging a client that has nothing to stage
        # would fail on the missing method and drop the whole macOS apply leg
        # (#2634) into the manual-reinstall fallback, so route it straight to the
        # decision surface exactly as before.
        if not hasattr(banner._velopack_updater, "check_and_stage"):
            self._present_staged_update(event, forced=forced)
            return

        # Already downloaded + verified in this session: go straight to the
        # decision surface instead of re-staging on every 4-hourly re-fire.
        if version and version == getattr(self, "_native_staged_version", ""):
            self._present_staged_update(event, forced=forced)
            return

        if getattr(self, "_native_staging_in_flight", False):
            # A worker is already downloading this update; let it finish rather
            # than starting a second download of the same package.
            return

        if forced:
            # FORCED: the decision is already made, so say so immediately and
            # keep staging in the background — the apply happens the moment the
            # package is verified on disk.
            banner.show_native_forced_applying(event)
        else:
            # OFFERED: tell the user an update is coming down now.  "Restart
            # now" only appears once there is something real to restart into.
            banner.show_native_staging(event)

        self._native_staging_in_flight = True
        self._start_native_staging(event, forced=forced)

    def _start_native_staging(self, event: dict, *, forced: bool) -> None:
        """Download + signature-verify the update on a worker thread.

        Split out from ``_on_update_event`` so the threading is one seam: tests
        (and any future scheduler that already owns a thread) override this to
        run ``_run_native_staging`` inline.
        """
        threading.Thread(
            target=self._run_native_staging,
            args=(event,),
            kwargs={"forced": forced},
            name="update-stager",
            daemon=True,
        ).start()

    def _run_native_staging(self, event: dict, *, forced: bool) -> None:
        """Worker body: stage the update, then hand the outcome to the main thread.

        Never touches a widget — the only way back is the ``_update_staged``
        signal, which Qt queues onto the main thread.
        """
        outcome: dict[str, object] = {"event": dict(event), "forced": forced}
        try:
            updater = self.update_banner._velopack_updater
            if updater is None:
                raise RuntimeError("no apply client is wired")
            result = updater.check_and_stage()
            outcome["status"] = str(getattr(result, "status", "") or "")
            outcome["detail"] = str(getattr(result, "detail", "") or "")
            outcome["staged_version"] = str(getattr(result, "version", "") or "")
        except Exception as exc:  # noqa: BLE001, RUF100 - reported, never swallowed
            logger.error("Update staging failed: %s", exc)
            outcome["status"] = "failed"
            outcome["detail"] = str(exc)
            outcome["staged_version"] = ""
        try:
            self._update_staged.emit(outcome)
        except Exception as exc:  # noqa: BLE001, RUF100
            logger.debug("Could not emit staged-update outcome: %s", exc)

    def _on_update_staged(self, outcome: dict) -> None:
        """Handle a staging outcome on the Qt main thread.

        Only a package that is actually on disk AND is the version the manifest
        advertised may be offered or applied.  Everything else falls back to the
        manual-reinstall banner, which is honest and actionable, rather than
        leaving a "Restart now" button that can only ever fail.
        """
        self._native_staging_in_flight = False
        if not hasattr(self, "update_banner"):
            return

        event = dict(outcome.get("event") or {})
        forced = bool(outcome.get("forced"))
        status = str(outcome.get("status") or "")
        staged_version = str(outcome.get("staged_version") or "")
        wanted_version = str(event.get("latest_version") or "")

        if status != "staged":
            logger.warning(
                "Update %s could not be staged (status=%s, detail=%s); falling back to manual reinstall",
                wanted_version or "?",
                status or "unknown",
                outcome.get("detail"),
            )
            self.update_banner.show_available(event)
            return

        # The Velopack feed legitimately runs AHEAD of the manifest (the publish
        # chain uploads the feed before it flips the manifest, and a cohort ramp
        # holds users on the advertised version), so "staged" is not by itself
        # proof that what landed on disk is what the user was offered.
        # apply_and_restart pins the apply to the advertised version and refuses
        # a mismatch, so surface that here instead of at the click.
        if wanted_version and staged_version and staged_version != wanted_version:
            logger.warning(
                "Staged version %s does not match the advertised version %s; falling back to manual reinstall",
                staged_version,
                wanted_version,
            )
            self.update_banner.show_available(event)
            return

        self._native_staged_version = wanted_version or staged_version
        self._present_staged_update(event, forced=forced)

    def _present_staged_update(self, event: dict, *, forced: bool) -> None:
        """Offer (or, for a FORCED release, apply) an update already on disk."""
        banner = self.update_banner
        if not forced:
            # OFFERED: show the consent banner; apply only on "Restart now" click.
            banner.show_native_offered(event)
            return

        # FORCED: the package is verified on disk, so this apply is the fast
        # local swap + relaunch, not a download.
        banner.show_native_forced_applying(event)
        try:
            banner._velopack_updater.apply_and_restart(event, user_consent=False)  # type: ignore[union-attr] # VIOLA-000 _velopack_updater is object|None; the caller guards not-None but mypy cannot narrow through it
        except Exception as exc:  # noqa: BLE001, RUF100
            logger.error("Forced apply failed: %s", exc)
            banner._show_apply_failed_fallback(event, exc)

    def _on_update_download_requested(self) -> None:
        """Open the installer download in the user's browser.

        The manual-reinstall banner's primary button emitted
        ``install_now_requested`` into nothing: the signal had no production
        receiver anywhere in the repo, so "Download Update" was a button that did
        not do anything when clicked. That is the surface the native-apply path
        falls back to whenever staging cannot complete, so it has to work.
        """
        from PySide6.QtGui import QDesktopServices

        url = self.update_banner.download_url()
        try:
            QDesktopServices.openUrl(QUrl(url))
            logger.info("Opened the update download page: %s", url)
        except Exception as exc:  # noqa: BLE001, RUF100
            logger.error("Could not open the update download page %s: %s", url, exc)

    def _on_update_remind_later(self) -> None:
        """Forward 'Later' click to the scheduler's remind_later()."""
        scheduler = getattr(self, "_update_scheduler", None)
        if scheduler is not None and hasattr(scheduler, "remind_later"):
            try:
                scheduler.remind_later()
            except Exception as exc:  # noqa: BLE001, RUF100
                logger.debug("UpdateBanner: remind_later failed: %s", exc)
        if hasattr(self, "update_banner"):
            self.update_banner.hide()

    def _load_react_ui(self):
        """Navigate to the React shell after the backend is verified ready."""
        if self._react_ui_loaded or self._react_ui_load_url is not None:
            return
        url = self._build_shell_url()
        # Backend readiness can outlast the 30-second WS token minted for the
        # loading page. Refresh before navigation so the first shell connection
        # does not have to reject that stale token and recover on a retry.
        self._install_or_refresh_credentials_script()
        self._react_ui_load_url = url
        self._react_ui_load_failed = False
        logger.info("Backend verified ready; loading UI shell from: %s", url)
        self.webview.setUrl(QUrl(url))
        QTimer.singleShot(_SHELL_LOAD_RETRY_MS, lambda: self._retry_unopened_shell(url, _SHELL_LOAD_RETRY_MS))

    def _retry_unopened_shell(self, url: str, waited_ms: int) -> None:
        """Ask for the UI shell again until it has loaded.

        In a few percent of fresh starts Chromium drops this first request on
        its own and reports it a minute later or not at all, which left Viola
        on its start screen. A page that has begun to open is only slow and is
        left alone. The document itself says which of the two it is: the view's
        own ``url()`` already names the new page while nothing has opened.
        """
        if self._react_ui_load_url != url:
            return
        shown: list = []
        self.webview.page().runJavaScript("location.href", shown.append)

        def decide() -> None:
            if self._react_ui_load_url != url:
                return
            if self._react_ui_load_failed or shown != [url]:
                logger.warning("UI shell not opened after %d ms; asking for it again", waited_ms)
                self._react_ui_load_failed = False
                self._install_or_refresh_credentials_script()
                self.webview.setUrl(QUrl(url))
            wait_ms = min(waited_ms * 2, _SHELL_LOAD_RETRY_MAX_MS)
            QTimer.singleShot(wait_ms, lambda: self._retry_unopened_shell(url, wait_ms))

        QTimer.singleShot(_SHELL_ANSWER_MS, decide)

    def _on_backend_ready(self, bootstrap):
        """Advance from the local loading surface when health checks pass."""
        self._bootstrap = bootstrap
        self._load_react_ui()

    def _reconnect_bridge_after_reload(self, ok: bool) -> None:
        """A reload (render-crash recovery, the surface watchdog) needs the bridge too.

        Only the tracked first navigation installed it, so after any reload
        ``window.viola`` stayed a placeholder and every native action, Quit from
        Viola's menu included, silently did nothing. Found live, 1.0.5 build 10.
        """
        if ok and self._react_ui_loaded and self._react_ui_load_url is None:
            self._on_load_finished(ok=True)

    def _on_page_loading_changed(self, loading_info) -> None:
        """Route only the tracked React navigation into its completion handler."""
        expected_url = self._react_ui_load_url
        if not expected_url or loading_info.url().toString() != expected_url:
            return
        status = loading_info.status()
        from PySide6.QtWebEngineCore import QWebEngineLoadingInfo

        if status == QWebEngineLoadingInfo.LoadStatus.LoadSucceededStatus:
            self._react_ui_load_url = None
            self._on_load_finished(ok=True)
        elif status == QWebEngineLoadingInfo.LoadStatus.LoadFailedStatus:
            # Still tracked: _retry_unopened_shell asks for the page again. A
            # cancelled request (-3) is usually the one a newer request replaced.
            if loading_info.errorCode() != -3:
                self._react_ui_load_failed = True
            self._on_load_finished(ok=False)

    def _build_shell_url(self) -> str:
        """Return the preferred desktop UI URL.

        Prefer the built React shell when ``ui/static/react/index.html`` exists.
        Otherwise fall back to the root route, which the backend already serves
        with the bundled or legacy UI.
        """
        from config.settings import settings as _cfg

        scheme = "https" if _cfg.ssl_enabled else "http"
        base_url = f"{scheme}://{LOCALHOST_NAME}:{self.port}"
        react_index = Path(__file__).resolve().parents[1] / "static" / "react" / "index.html"
        if react_index.exists():
            return f"{base_url}/static/react/index.html"
        return f"{base_url}/"

    def _on_backend_still_starting(self, _payload: dict) -> None:
        """A very slow start: say so on the start screen instead of only an icon."""
        if not self._react_ui_loaded and self._react_ui_load_url is None:
            self.webview.setHtml(_SLOW_START_HTML)

    def _on_backend_failed(self, phase: str, payload: dict):
        """Handle backend startup failure."""
        error_msg = payload.get("detail") or payload.get("error") or "Unknown error"
        logger.error("Backend failed during %s: %s", phase, error_msg)
        # Show error in WebView. Escape the interpolated phase/error text before
        # it lands in setHtml (issue #2748, defense-in-depth): the error page runs
        # in the trusted main-shell origin that receives the __VIOLA_API_KEY__
        # DocumentCreation script, so unescaped HTML in a backend-derived error
        # string must never become live markup/script on that page.
        safe_phase = html.escape(str(phase or ""))
        safe_error_msg = html.escape(str(error_msg or ""))
        self.webview.setHtml(f"""
            <html>
            <head>
                <style>
                    body {{
                        background: #0d0d0d;
                        color: #fff;
                        font-family: 'Segoe UI', sans-serif;
                        display: flex;
                        align-items: center;
                        justify-content: center;
                        height: 100vh;
                        margin: 0;
                        flex-direction: column;
                        gap: 16px;
                    }}
                    h1 {{ color: #ef4444; margin: 0; }}
                    p {{ color: rgba(255,255,255,0.6); margin: 0; }}
                    a {{ background: #7c3aed; border-radius: 8px; color: #fff; margin-top: 16px;
                         padding: 10px 18px; text-decoration: none; }}
                    a:hover {{ background: #8b5cf6; }}
                </style>
            </head>
            <body>
                <h1>Backend Failed</h1>
                <p>Phase: {safe_phase}</p>
                <p>{safe_error_msg}</p>
                <p>Check the console for details, then retry once the problem is resolved.</p>
                <a href="{_STARTUP_RETRY_URL}">Try again</a>
            </body>
            </html>
        """)

    def _retry_startup(self) -> None:
        """Return the error surface to loading and ask the coordinator to retry."""
        coordinator = self._coordinator
        retry = getattr(coordinator, "retry", None)
        if not callable(retry):
            logger.warning("Startup retry requested but no coordinator retry action is available")
            return
        if not retry():
            logger.info("Startup retry ignored because the coordinator is not terminally failed")
            return
        self._react_ui_loaded = False
        self._react_ui_load_url = None
        self.webview.setHtml(_LOADING_HTML)

    # Name of the persistent DocumentCreation QWebEngineScript that carries the
    # desktop credential globals. Kept as an attribute so the refresh path can
    # find + replace exactly this script without disturbing the window.viola
    # placeholder or the frontend-error bridge scripts.
    _CREDENTIALS_SCRIPT_NAME = "viola_desktop_credentials"

    def _build_credentials_js(self) -> str:
        """Return the JS that sets the desktop credential globals on ``window``.

        The base + cloud URLs and the desktop API key are process-durable
        (constant for the life of the app); the WS auth token is short-lived
        (``WS_AUTH_TOKEN_TTL_SECONDS`` = 30s) and is minted fresh on every call,
        so each injection carries a currently-valid token. React reads the API
        key at first render (``BackendReadyGate`` / ``config.getClientApiKey``)
        and consumes the WS token once at socket connect (``lib/ws_auth`` +
        ``useWebSocket``); if the injected token is ever stale, React already
        falls back to ``POST /v1/ws/auth`` using the (always-present) API key.
        """
        from config.settings import settings as _cfg
        from ui.security.auth import AuthenticationPlugin
        from ui.security.config import get_security_config

        # IMPORTANT: use LOCALHOST_NAME (localhost) to match the page origin so
        # CORS + permission checks resolve against the same origin React runs on.
        scheme = "https" if _cfg.ssl_enabled else "http"
        base_url = f"{scheme}://{LOCALHOST_NAME}:{self.port}"
        # The phone call actually lives in the cloud container's CallManager
        # (cloud-only phone, PHONE-CLOUD-ONLY). The desktop's localhost backend
        # has no record of it, so the live-call data path (active call lookup +
        # call-event WS) targets the CLOUD, not localhost.
        cloud_url = (getattr(_cfg, "cloud_url", "") or "").rstrip("/")
        ws_auth_token = ""
        api_key = ""
        try:
            security_config = get_security_config()
            auth_plugin = AuthenticationPlugin(security_config)
            api_key = security_config.auth_api_key or ""
            ws_auth_token = auth_plugin.generate_ws_auth_token()
        except Exception:
            logger.exception("Failed to generate desktop WS auth token for credential injection")
        # Tablet posture for the page's touch sizing (utils/inputModality.js):
        # QtWebEngine's (pointer: coarse) never matches on Windows.
        from ui.qt_native.touch_input import is_touch_first

        return (
            f"window.__VIOLA_BASE_URL__ = {json.dumps(base_url)};\n"
            f"window.__VIOLA_CLOUD_URL__ = {json.dumps(cloud_url)};\n"
            f"window.__VIOLA_API_KEY__ = {json.dumps(api_key)};\n"
            f"window.__VIOLA_WS_AUTH_TOKEN__ = {json.dumps(ws_auth_token)};\n"
            f"window.__VIOLA_TOUCH_FIRST__ = {json.dumps(is_touch_first())};\n"
        )

    def _install_or_refresh_credentials_script(self) -> None:
        """Install (or replace) the DocumentCreation desktop-credentials script.

        A ``QWebEngineScript`` at ``InjectionPoint.DocumentCreation`` runs on
        EVERY navigation/reload before any page script, so the reloaded React
        bundle sees ``window.__VIOLA_API_KEY__`` (and friends) at first render
        instead of racing a post-``loadFinished`` ``runJavaScript`` one-shot.
        Replacing (remove-by-name + insert) re-mints the short-lived WS token.
        """
        page = getattr(self, "_console_page", None)
        if page is None:
            return
        try:
            from PySide6.QtWebEngineCore import QWebEngineScript

            collection = page.scripts()
            for existing in collection.find(self._CREDENTIALS_SCRIPT_NAME):
                collection.remove(existing)
            script = QWebEngineScript()
            script.setName(self._CREDENTIALS_SCRIPT_NAME)
            script.setInjectionPoint(QWebEngineScript.InjectionPoint.DocumentCreation)
            script.setWorldId(QWebEngineScript.ScriptWorldId.MainWorld)
            script.setRunsOnSubFrames(False)
            script.setSourceCode(self._build_credentials_js())
            collection.insert(script)
        except Exception:
            logger.exception("Failed to install desktop credential DocumentCreation script")

    def _refresh_credentials_after_load(self, ok: bool) -> None:
        """Re-mint the credential script's WS token for the NEXT navigation.

        Runs on ``loadFinished`` (between navigations, never concurrent with a
        load) so the replacement settles in the render process well before the
        next document is created — the next reload therefore carries a fresh,
        unexpired WS token rather than a stale one.
        """
        self._install_or_refresh_credentials_script()

    def _on_load_finished(self, ok: bool):
        """Called when page finishes loading."""
        if ok:
            self._react_ui_loaded = True
            self._start_surface_watchdog()
            # Credential globals (__VIOLA_API_KEY__ / __VIOLA_WS_AUTH_TOKEN__ /
            # __VIOLA_BASE_URL__ / __VIOLA_CLOUD_URL__) are NO LONGER set here.
            # They are injected at DocumentCreation via
            # _install_or_refresh_credentials_script() so a reloaded page has
            # them before React's first render; setting them again post-load
            # would race the reloaded bundle and could clobber the WS token
            # after React already consumed it. This handler now only loads the
            # QWebChannel bridge (needs qt.webChannelTransport, available after
            # load), which the DocumentCreation window.viola placeholder stands
            # in for until this async handshake completes.
            from config.settings import settings as _cfg

            scheme = "https" if _cfg.ssl_enabled else "http"
            js = """
                // Load QWebChannel bridge for system browser OAuth
                (function() {
                    if (window.__violaBridgeInstalling || (window.viola && !window.viola.__pending)) return;
                    window.__violaBridgeInstalling = true;
                    var script = document.createElement('script');
                    script.src = 'qrc:///qtwebchannel/qwebchannel.js';
                    script.onload = function() {
                        new QWebChannel(qt.webChannelTransport, function(channel) {
                            window.viola = channel.objects.viola;
                            console.log('[ViolaBridge] Connected - window.viola available');
                            if (window.__VIOLA_FLUSH_FRONTEND_ERRORS__) {
                                window.__VIOLA_FLUSH_FRONTEND_ERRORS__();
                            }
                            // Notify React that the bridge is ready
                            window.dispatchEvent(new Event('viola-bridge-ready'));
                        });
                    };
                    script.onerror = function() {
                        console.warn('[ViolaBridge] qwebchannel.js not available');
                    };
                    document.head.appendChild(script);
                })();
            """
            self.webview.page().runJavaScript(js)
            logger.info(
                "React UI loaded successfully with ViolaBridge (credentials injected at DocumentCreation, origin: %s://localhost)",
                scheme,
            )
        else:
            self._react_ui_loaded = False
            logger.error("Failed to load React UI; it will be asked for again")

    # ------------------------------------------------------------------
    # Video overlay control
    # ------------------------------------------------------------------

    def get_video_widget(self):
        """Return the QVideoWidget for backend dependency injection.

        Called by the startup wiring to connect the backend's video output
        to this window's video surface. Returns None if unavailable.
        """
        if self._video_overlay is not None:
            return self._video_overlay.video_widget
        return None

    def show_video_surface(self) -> None:
        """Switch the content stack to show the video overlay."""
        if self._video_overlay is not None and hasattr(self, "_content_stack"):
            self._content_stack.setCurrentIndex(1)
            self._video_overlay.setFocus()
            logger.info("Video surface activated — switching to QVideoWidget")

    def show_webview_surface(self) -> None:
        """Switch the content stack to show the React webview."""
        if hasattr(self, "_content_stack"):
            self._content_stack.setCurrentIndex(0)
            logger.info("Video surface deactivated — switching to WebView")

    @property
    def browser_webview(self) -> QWebEngineView | None:
        """Return the dedicated browser-native QWebEngineView, or None."""
        return self._browser_webview

    @property
    def cef_widget(self) -> QWidget | None:
        """Return the CEF video container widget, or None."""
        return self._cef_widget

    def show_cef_overlay(self) -> None:
        """Show CEF video container overlaid on the media area."""
        if self._cef_widget is not None and self._browser_overlay_rect is not None:
            self._cef_widget.setGeometry(self._browser_overlay_rect)
            self._cef_widget.show()
            self._cef_widget.raise_()
            logger.info("CEF overlay shown at %s", self._browser_overlay_rect)

    def hide_cef_overlay(self) -> None:
        """Hide CEF video container."""
        if self._cef_widget is not None:
            self._cef_widget.hide()
            logger.info("CEF overlay hidden")

    def show_browser_overlay(self, mode: str = "") -> None:
        """The overlay controller wants the browser view up (agent / login).

        The view is only placed on screen where React's browser stage says it
        may go (``set_browser_surface_active`` + ``update_browser_overlay_bounds``).
        Until then it is parked off screen: still shown, so the agent's page
        keeps rendering for automation, but never over the music stage, the
        Ctrl+K palette or a dialog. A native child view always paints above the
        React page, so this is the only way React UI can stay on top of it.
        """
        self._browser_overlay_user_visible = True
        self._browser_overlay_mode = mode or ""
        # Never call winId() on this view. It turned the view, every sibling
        # and every ancestor into native child windows, each with its own swap
        # chain on the laptop's GPU, and parking then pushed one off screen.
        # Left alone, Qt composes the whole window on one surface.
        self._apply_browser_overlay_geometry("show_browser_overlay")
        if self._browser_overlay_placed:
            logger.info("Browser overlay shown at %s (mode=%s)", self._browser_overlay_rect, self._browser_overlay_mode)
        else:
            logger.info(
                "Browser overlay parked until the browser stage is on screen (mode=%s)",
                self._browser_overlay_mode,
            )

    def _browser_overlay_rect_is_usable(self) -> bool:
        rect = self._browser_overlay_rect
        return rect is not None and rect.width() > 0 and rect.height() > 0

    def set_browser_surface_active(self, active: bool) -> None:
        """React: its browser stage surface is (not) on screen with nothing above it.

        False when another pill is active, or a dialog, the Ctrl+K palette or
        a menu is open. The view is parked then and placed again on True.
        """
        active = bool(active)
        changed = active != self._browser_overlay_surface_active
        self._browser_overlay_surface_active = active
        if changed:
            logger.info("Browser stage surface %s", "on screen" if active else "covered or gone")
        self._apply_browser_overlay_geometry("set_browser_surface_active")

    def _park_browser_overlay(self) -> None:
        """Keep the view alive but out of sight (left of the content area)."""
        browser = self._browser_webview
        if browser is None:
            return
        rect = self._browser_overlay_rect
        width = rect.width() if rect is not None and rect.width() > 0 else 1280
        height = rect.height() if rect is not None and rect.height() > 0 else 800
        browser.setGeometry(QRect(-width - 64, 0, width, height))
        if not browser.isVisible():
            browser.show()
        browser.lower()
        if browser.hasFocus() and getattr(self, "webview", None) is not None:
            self.webview.setFocus()
        self._browser_overlay_placed = False

    def _apply_browser_overlay_geometry(self, source: str) -> None:
        browser = self._browser_webview
        if browser is None or not self._browser_overlay_user_visible:
            return
        if not self._browser_overlay_surface_active or not self._browser_overlay_rect_is_usable():
            if not self._browser_overlay_rect_is_usable():
                logger.debug("Browser overlay show deferred until React publishes staging bounds")
            self._park_browser_overlay()
            return

        browser.setGeometry(self._browser_overlay_rect)
        if not browser.isVisible():
            browser.show()
        browser.raise_()
        if not self._browser_overlay_placed:
            browser.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
            browser.setFocus()
        self._browser_overlay_placed = True
        logger.debug("Browser overlay placed (%s) at %s", source, self._browser_overlay_rect)

    def _install_browser_overlay_shortcuts(self) -> None:
        """Esc closes the view; Ctrl+K still opens the palette from inside it.

        Keys pressed while the native view has focus never reach React, so the
        stage's own Esc / Ctrl+K handlers cannot see them (1.0.5 build 7, A5.2).
        """
        browser = self._browser_webview
        if browser is None:
            return
        esc = QShortcut(QKeySequence(Qt.Key.Key_Escape), browser)
        esc.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        esc.activated.connect(self.request_browser_overlay_close)
        palette = QShortcut(QKeySequence("Ctrl+K"), browser)
        palette.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        palette.activated.connect(self._open_command_palette_from_browser)
        self._browser_overlay_shortcuts = (esc, palette)

    def _install_native_video(self) -> None:
        """YouTube videos play in WebView2 on Windows (see ``webview2_player``)."""
        from ui.qt_native.native_video import NativeVideo

        self._native_video = NativeVideo(
            self,
            self.webview,
            origin=lambda: self._native_video_origin(),
            is_local_certificate_url=_is_local_viola_certificate_url,
            open_external=self._open_video_link,
            open_palette=self._open_command_palette_from_browser,
            set_fullscreen=self.set_video_fullscreen,
        )
        # The page that drives the player is gone or starting over.
        self.webview.loadStarted.connect(self._native_video.shutdown)
        self.webview.renderProcessTerminated.connect(lambda *_: self._native_video.shutdown())

    def _native_video_origin(self) -> str:
        parts = urlparse(self.webview.url().toString())
        return f"{parts.scheme}://{parts.netloc}"

    def _open_video_link(self, url: str) -> None:
        """A link the user clicked inside the video, such as the YouTube logo."""
        from PySide6.QtCore import QUrl
        from PySide6.QtGui import QDesktopServices

        validation = validate_external_url(url)
        if validation["ok"]:
            QDesktopServices.openUrl(QUrl(str(validation["url"])))
        else:
            logger.warning("Native video link not opened: %s", validation)

    def _open_command_palette_from_browser(self) -> None:
        webview = getattr(self, "webview", None)
        if webview is None:
            return
        webview.setFocus()
        webview.page().runJavaScript("window.dispatchEvent(new CustomEvent('viola:open-command-palette'));")

    def request_browser_overlay_close(self) -> None:
        """The user closed the view from Qt (Esc, or the page called window.close()).

        While the agent is still driving the page this leaves the browser stage
        instead (the same as the stage's Close button); otherwise it closes.

        Goes through the overlay controller so its state, React and the
        sign-in flow all hear it; hiding only the widget left the controller
        in "login"/"agentic" and React showing a stage for a view that was gone.
        """
        if not self._browser_overlay_user_visible:
            return
        overlay = getattr(self, "_overlay_controller", None)
        if overlay is not None and getattr(overlay, "agent_busy", False):
            # The agent is still working in this page: leave the browser stage
            # like the stage's Close button does (the page keeps running off
            # screen, the globe pill brings it back) instead of killing it.
            self.set_browser_surface_active(False)
            webview = getattr(self, "webview", None)
            if webview is not None:
                webview.page().runJavaScript("window.dispatchEvent(new CustomEvent('viola:browser-exit'));")
            return
        if overlay is not None and hasattr(overlay, "close_by_user"):
            try:
                overlay.close_by_user()
                return
            except Exception:
                logger.exception("Overlay controller close failed; hiding the view directly")
        self.hide_browser_overlay()

    def hide_browser_overlay(self) -> None:
        """Hide browser webview — React media area shows through."""
        self._browser_overlay_user_visible = False
        self._browser_overlay_mode = ""
        self._browser_overlay_placed = False
        browser = self._browser_webview
        if browser is not None:
            if browser.hasFocus() and getattr(self, "webview", None) is not None:
                self.webview.setFocus()
            browser.hide()
            logger.info("Browser overlay hidden")

    def update_browser_overlay_bounds(self, x: int, y: int, w: int, h: int) -> None:
        """Called from React via JS bridge when the browser stage surface moves.

        Coordinates are relative to the React webview (index 0 in the stack),
        which is the same coordinate space as _content_stack since the webview
        fills the entire stack area.
        """
        self._browser_overlay_rect = QRect(x, y, w, h)
        # Only reposition if overlay is intentionally visible to the user
        if self._browser_webview is not None and self._browser_overlay_user_visible:
            self._apply_browser_overlay_geometry("update_browser_overlay_bounds")
        # Also update CEF overlay if visible
        cef = getattr(self, "_cef_widget", None)
        if cef is not None and cef.isVisible():
            cef.setGeometry(self._browser_overlay_rect)

    @property
    def is_browser_overlay_visible(self) -> bool:
        """Whether the browser overlay is intentionally visible to the user."""
        return self._browser_overlay_user_visible

    def _on_video_play_pause(self) -> None:
        """Handle play/pause click from video overlay (non-blocking).

        Checks current state via /v1/state and calls /v1/pause or /v1/resume.
        Runs in a daemon thread to avoid blocking the Qt main thread.
        """
        import threading

        def _toggle() -> None:
            try:
                import httpx

                from config.settings import settings as _cfg

                _scheme = "https" if _cfg.ssl_enabled else "http"
                base = "%s://%s:%s" % (_scheme, LOCALHOST_NAME, self.port)
                with httpx.Client(timeout=2.0, verify=False) as client:  # nosec B501 - localhost self-signed
                    payload = client.get("%s/v1/state" % base).json()
                    # /v1/state returns a sanitized envelope: {ok, error, data:{...}}.
                    # is_playing lives under "data" — reading it off the top level
                    # (the previous code) always saw None -> False, so the toggle
                    # only ever resumed and could never pause. Unwrap like
                    # window_core.py does.
                    state = payload.get("data") if isinstance(payload, dict) else None
                    if not isinstance(state, dict):
                        state = payload if isinstance(payload, dict) else {}
                    is_playing = bool(state.get("is_playing", False))
                    if is_playing:
                        client.post("%s/v1/pause" % base)
                    else:
                        client.post("%s/v1/resume" % base)
            except Exception as e:
                logger.warning("Video play/pause toggle failed: %s", e)

        threading.Thread(target=_toggle, daemon=True).start()

    def _on_video_fullscreen(self, enter: bool) -> None:
        """Handle fullscreen toggle from video overlay."""
        if enter:
            self.enter_fullscreen(hide_title_bar=True)
        else:
            self.exit_fullscreen()

    def _get_resize_edge(self, pos: QPoint) -> str | None:
        """Determine which edge/corner the mouse is near for resizing."""
        if self.isFullScreen():
            return None
        rect = self.rect()
        m = self.RESIZE_MARGIN

        left = pos.x() < m
        right = pos.x() > rect.width() - m
        top = pos.y() < m
        bottom = pos.y() > rect.height() - m

        if top and left:
            return "top-left"
        elif top and right:
            return "top-right"
        elif bottom and left:
            return "bottom-left"
        elif bottom and right:
            return "bottom-right"
        elif left:
            return "left"
        elif right:
            return "right"
        elif top:
            return "top"
        elif bottom:
            return "bottom"
        return None

    def _start_system_resize(self, edge: str) -> bool:
        """Hand the resize to the OS so it behaves (and snaps) like any window.

        Returns False where the platform cannot (offscreen, some Wayland
        compositors); the manual resize below then takes over.
        """
        handle = self.windowHandle()
        if handle is None:
            return False
        edges = Qt.Edge(0)
        for name, flag in (
            ("left", Qt.Edge.LeftEdge),
            ("right", Qt.Edge.RightEdge),
            ("top", Qt.Edge.TopEdge),
            ("bottom", Qt.Edge.BottomEdge),
        ):
            if name in edge:
                edges |= flag
        try:
            return bool(handle.startSystemResize(edges))
        except (RuntimeError, TypeError):
            return False

    def _update_cursor(self, edge: str | None):
        """Update cursor based on resize edge."""
        cursors = {
            "left": Qt.CursorShape.SizeHorCursor,
            "right": Qt.CursorShape.SizeHorCursor,
            "top": Qt.CursorShape.SizeVerCursor,
            "bottom": Qt.CursorShape.SizeVerCursor,
            "top-left": Qt.CursorShape.SizeFDiagCursor,
            "bottom-right": Qt.CursorShape.SizeFDiagCursor,
            "top-right": Qt.CursorShape.SizeBDiagCursor,
            "bottom-left": Qt.CursorShape.SizeBDiagCursor,
        }
        if edge and edge in cursors:
            self.setCursor(cursors[edge])
        else:
            self.unsetCursor()

    def mousePressEvent(self, event: QMouseEvent):
        """Start resize if on edge."""
        if event.button() == Qt.MouseButton.LeftButton:
            edge = self._get_resize_edge(event.pos())
            if edge and not self.isMaximized() and self._start_system_resize(edge):
                event.accept()
                return
            if edge:
                self._resize_edge = edge
                self._resize_start_pos = event.globalPosition().toPoint()
                self._resize_start_geometry = self.geometry()
                event.accept()
                return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent):
        """Handle resize dragging or update cursor."""
        if self._resize_edge and self._resize_start_pos:
            # Perform resize
            delta = event.globalPosition().toPoint() - self._resize_start_pos
            geo = self._resize_start_geometry
            new_geo = self.geometry()

            min_w, min_h = self.minimumWidth(), self.minimumHeight()

            if "left" in self._resize_edge:
                new_left = geo.left() + delta.x()
                new_width = geo.right() - new_left + 1
                if new_width >= min_w:
                    new_geo.setLeft(new_left)
            if "right" in self._resize_edge:
                new_geo.setRight(geo.right() + delta.x())
            if "top" in self._resize_edge:
                new_top = geo.top() + delta.y()
                new_height = geo.bottom() - new_top + 1
                if new_height >= min_h:
                    new_geo.setTop(new_top)
            if "bottom" in self._resize_edge:
                new_geo.setBottom(geo.bottom() + delta.y())

            # Enforce minimum size
            if new_geo.width() >= min_w and new_geo.height() >= min_h:
                self.setGeometry(new_geo)
            event.accept()
        else:
            # Update cursor based on position
            edge = self._get_resize_edge(event.pos())
            self._update_cursor(edge)
            super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent):
        """End resize."""
        self._resize_edge = None
        self._resize_start_pos = None
        self._resize_start_geometry = None
        super().mouseReleaseEvent(event)

    # ------------------------------------------------------------------
    # System tray icon
    # ------------------------------------------------------------------

    @property
    def tray_icon(self) -> QSystemTrayIcon | None:
        """Public accessor for system tray icon (used by tests)."""
        return getattr(self, "_tray_icon", None)

    def _setup_tray_icon(self):
        """Create system tray icon with context menu.

        #1500: Qt's own docs for QSystemTrayIcon say to check
        isSystemTrayAvailable() before constructing one -- this code never
        did, unconditionally constructing AND .show()-ing a tray icon even
        with no tray host present at all (a bare Xvfb X server, as the Linux
        AppImage build/smoke CI runner uses, has no StatusNotifierWatcher/
        XEmbed tray implementation whatsoever). Traced as the leading
        candidate for a native segfault (rc=139) inside PySide6's own
        getWrapperForQObject binding, reached via QCoreApplication's posted-
        event delivery (QObject::doSetProperty) during the FIRST spin of the
        main event loop in app.exec() -- i.e. some event queued during
        widget setup (tray icon platform-integration negotiation is exactly
        the kind of thing that gets queued rather than handled synchronously)
        crashes only once the event loop actually processes it, matching a
        gdb backtrace captured on this exact runner. A SIGSEGV cannot be
        caught by any Python try/except, so the correct fix is not
        constructing the tray icon at all when Qt itself reports no tray is
        available, matching Qt's documented usage pattern.
        """
        if not QSystemTrayIcon.isSystemTrayAvailable():
            logger.info("No system tray available on this platform/session; skipping tray icon setup")
            return

        icon_path = Path(__file__).parent.parent.parent / "viola_icon.ico"
        if not icon_path.exists():
            logger.warning("Tray icon not found at %s", icon_path)
            return

        self._tray_icon = QSystemTrayIcon(QIcon(str(icon_path)), self)

        # Context menu
        tray_menu = QMenu()
        show_action = QAction("Show Viola", self)
        show_action.triggered.connect(self._restore_from_tray)
        tray_menu.addAction(show_action)

        tray_menu.addSeparator()

        mute_action = QAction("Mute Microphone", self)
        mute_action.setCheckable(True)
        mute_action.triggered.connect(self._toggle_mic_muted_from_tray)
        tray_menu.addAction(mute_action)
        self._tray_mute_action = mute_action
        # Read mic_muted fresh right before the menu is shown rather than
        # polling — cheap and correct even when the mute hotkey (a separate
        # in-process caller of the same settings store) flipped it since the
        # menu was last opened.
        tray_menu.aboutToShow.connect(self._refresh_tray_mute_state)

        tray_menu.addSeparator()

        quit_action = QAction("Quit", self)
        quit_action.triggered.connect(self._quit_app)
        tray_menu.addAction(quit_action)

        self._tray_icon.setContextMenu(tray_menu)
        self._tray_icon.activated.connect(self._on_tray_activated)
        self._tray_icon.setToolTip("Viola")
        self._tray_icon.show()
        logger.info("System tray icon created")

    def _setup_web_notification_presenter(self) -> None:
        """Show Viola's own Web Notifications as desktop pop-ups via the tray.

        Granting the notification permission alone shows nothing: QtWebEngine
        drops every ``new Notification(...)`` unless the profile has a
        presenter. Viola's UI uses notifications for "Now playing" and the
        mic mute/unmute confirmation, so route them through the tray icon's
        native balloon/toast. Timers and reminders do not depend on this; they
        speak, show in the app, and use the backend's OS toast path.
        """
        try:
            profile = _get_viola_profile()
        except Exception:
            logger.debug("No Viola profile for the notification presenter", exc_info=True)
            return
        setter = getattr(profile, "setNotificationPresenter", None)
        if not callable(setter):
            logger.debug("QWebEngineProfile.setNotificationPresenter is not available")
            return
        setter(self._present_web_notification)
        tray = self.tray_icon
        if tray is not None:
            tray.messageClicked.connect(self._restore_from_tray)
        logger.info("Web notification presenter installed (tray=%s)", tray is not None)

    def _present_web_notification(self, notification) -> None:
        """Present one Web Notification from Viola's own local page only."""
        try:
            origin = notification.origin().toString()
            title = str(notification.title() or "").strip() or "Viola"
            message = str(notification.message() or "").strip()
        except (AttributeError, RuntimeError, TypeError):
            logger.debug("Unreadable web notification", exc_info=True)
            return
        # Defense in depth: the permission handlers only grant notifications
        # to Viola's exact local origin, and this re-checks it so a page in the
        # browser overlay can never raise a desktop pop-up.
        if not _is_local_viola_webview_url(origin, extra_ports={int(getattr(self, "port", DEFAULT_API_PORT))}):
            logger.warning("Dropped a web notification from a non-Viola origin")
            return
        tray = self.tray_icon
        if tray is None or not QSystemTrayIcon.supportsMessages():
            logger.info("Web notification not shown: no system tray to show it")
            return
        tray.showMessage(title[:120], message[:400], QSystemTrayIcon.MessageIcon.Information, 5000)
        try:
            notification.show()
        except (AttributeError, RuntimeError):
            logger.debug("Could not report the notification as shown", exc_info=True)

    def _refresh_tray_mute_state(self):
        """Sync the tray's checkable mute action to the live mic_muted setting."""
        try:
            from ui.settings_manager import get_settings_manager

            muted = bool(get_settings_manager().get("mic_muted", False))
        except Exception:
            logger.exception("Failed to read mic_muted for tray menu")
            return
        if hasattr(self, "_tray_mute_action"):
            self._tray_mute_action.setChecked(muted)

    def _toggle_mic_muted_from_tray(self, checked: bool):
        """Handle the tray "Mute Microphone" action -- the tray half of the
        website's "Mute mic / pause wake word (hotkey, tray)" off switch.
        """
        try:
            from voice.mic_mute_controller import set_mic_muted

            set_mic_muted(bool(checked))
            logger.info("Mic mute toggled from tray: %s", checked)
        except Exception:
            logger.exception("Failed to toggle mic mute from tray")

    def _restore_from_tray(self):
        """Restore window from system tray (a maximized window stays maximized)."""
        self.restore_window()

    def _quit_app(self):
        """Quit Viola completely.

        One shutdown for every way out: the window's X (unless the user chose
        to keep Viola in the tray), the tray menu's Quit, Ctrl+Q, and the
        in-app "Quit Viola". The window leaves the screen at once, speech is
        cut mid-sentence, and the wake detector and microphone stop before the
        event loop ends, so Viola never keeps talking or listening while the
        process exits.
        """
        self._remember_window_state()
        self._force_quit = True
        # From here the process must be gone within a few seconds, whatever
        # is stuck: a Windows passkey dialog opened by the agent browser kept a
        # quit hanging for over a minute (1.0.5 build-5 laptop report).
        _arm_quit_watchdog()
        native_video = getattr(self, "_native_video", None)
        if native_video is not None:
            native_video.shutdown()
        watchdog = getattr(self, "_surface_watchdog", None)
        if watchdog is not None:
            watchdog.stop()
        if hasattr(self, "_tray_icon"):
            self._tray_icon.hide()
        hide_window = getattr(self, "hide", None)
        if callable(hide_window):
            hide_window()
        silence_voice_for_quit(getattr(self, "_bootstrap", None))
        _protect_desktop_sessions_for_quit()
        from PySide6.QtWidgets import QApplication

        QApplication.instance().quit()

    def _on_tray_activated(self, reason):
        """Handle tray icon activation.

        A single left click (``Trigger``) or a double-click restores the
        window, the standard Windows tray behavior; touch users on a tablet
        cannot easily right-click. Right-click (``Context``) still opens the
        tray menu through ``setContextMenu``.
        """
        if reason in (
            QSystemTrayIcon.ActivationReason.Trigger,
            QSystemTrayIcon.ActivationReason.DoubleClick,
        ):
            self._restore_from_tray()

    def closeEvent(self, event):
        """The window's X, Alt+F4, or the taskbar's "Close window".

        By default this quits Viola completely through ``_quit_app``. Viola
        stays running in the tray (and keeps listening for its wake word) only
        when the user turned on "Keep Viola running in the tray when the window
        is closed" (``minimize_to_tray``, off by default) and the tray icon is
        actually showing. A setting that cannot be read means quit, never a
        hidden window that is still listening.
        """
        if self._force_quit:
            # Quit is already under way (tray menu, Ctrl+Q, in-app Quit, or X).
            self._remember_window_state()
            logger.info("Window closing (force quit)")
            if hasattr(self, "_tray_icon"):
                self._tray_icon.hide()
            super().closeEvent(event)
            return

        keep_in_tray = False
        # Say which rule decided, so a log never leaves "quit while the tray
        # was on" open to guessing. The tray icon itself always shows (the
        # settings.json ``features.tray_icon.enabled`` flag is that icon, not
        # this choice); only ``minimize_to_tray`` keeps Viola running.
        reason = "no tray icon is showing"
        if hasattr(self, "_tray_icon") and self._tray_icon.isVisible():
            try:
                from ui.settings_manager import get_settings_manager

                keep_in_tray = get_settings_manager().get("minimize_to_tray", False) is True
                reason = "Keep Viola running in the tray is off (minimize_to_tray is not true)"
            except Exception:
                reason = "the keep-in-tray setting could not be read"
                logger.warning("Could not read the keep-in-tray setting; closing quits Viola", exc_info=True)

        if keep_in_tray:
            self._remember_window_state()
            event.ignore()
            self.hide()
            logger.info("Window hidden to the tray (the user chose to keep Viola running there)")
            return

        logger.info("Window closed: quitting Viola (%s)", reason)
        self._quit_app()
        super().closeEvent(event)


def _protect_desktop_sessions_for_quit() -> None:
    """From here no refresh starts and no stored session is deleted. Never raises.

    Quitting used to delete the session: a thread pool closing under a request
    failed validation, and validation deleted on any failure (1.0.5 build 9,
    11-01 15:29 and 11-04).
    """
    try:
        from auth.desktop_session import begin_desktop_session_shutdown

        begin_desktop_session_shutdown()
    except Exception:  # noqa: BLE001, RUF100 - a quit must never fail on this
        logger.debug("Desktop session shutdown guard not set", exc_info=True)


def _arm_quit_watchdog() -> None:
    """Start the exit deadline (core.crash_forensics.arm_exit_watchdog). Never raises."""
    try:
        from core.crash_forensics import arm_exit_watchdog

        arm_exit_watchdog()
    except Exception:  # noqa: BLE001, RUF100 - a quit must never fail on its watchdog
        logger.debug("Exit watchdog not armed", exc_info=True)


# How long quitting waits for the wake detector and microphone to stop before
# letting the event loop end anyway. Speech is cut first, so this bound only
# limits how long a slow audio device can hold up the exit.
_QUIT_VOICE_STOP_TIMEOUT_S = 1.5


def _speech_engines_to_stop(bootstrap: object | None) -> list[object]:
    """Return the speech engines that may be talking right now.

    Never builds an engine just to stop it: a lazy TTS proxy that has not
    loaded its engine yet has nothing playing, and loading Kokoro on the way
    out would delay the quit by seconds.
    """
    candidates: list[object | None] = []
    tts = getattr(bootstrap, "tts", None) if bootstrap is not None else None
    lazy_cls = getattr(sys.modules.get("bootstrap.lazy_tts"), "LazyTTSEngine", None)
    if lazy_cls is not None and isinstance(tts, lazy_cls):
        tts = object.__getattribute__(tts, "_instance")
    candidates.append(tts)
    # The one process-wide Kokoro engine, also used by first-run narration.
    candidates.append(getattr(sys.modules.get("voice.synthesis.factory"), "_shared_kokoro", None))
    engines: list[object] = []
    for engine in candidates:
        if engine is None or any(engine is seen for seen in engines):
            continue
        # Look ``stop`` up on the class so a lazy wrapper's __getattr__ cannot
        # load an engine here.
        if callable(getattr(type(engine), "stop", None)):
            engines.append(engine)
    return engines


def _stop_voice_for_quit(bootstrap: object | None, report: dict[str, object]) -> None:
    for engine in _speech_engines_to_stop(bootstrap):
        try:
            engine.stop()  # type: ignore[attr-defined]
            report.setdefault("speech_stopped", []).append(type(engine).__name__)  # type: ignore[union-attr]
        except Exception:  # noqa: BLE001, RUF100 - a failed cut must not stop the quit
            logger.warning("Could not cut speech while quitting", exc_info=True)
    try:
        # Callers can be waiting on an engine the cut above never reached; a quit
        # must not wait for its sentence to finish.
        from voice.synthesis.engine import release_speech_waiters

        report["speech_waiters_released"] = release_speech_waiters()
    except Exception:  # noqa: BLE001, RUF100 - a failed release must not stop the quit
        logger.warning("Could not release speech waiters while quitting", exc_info=True)
    voice = getattr(bootstrap, "voice", None) if bootstrap is not None else None
    stop_voice = getattr(voice, "stop", None)
    if callable(stop_voice):
        try:
            stop_voice()
            report["voice_stopped"] = True
        except Exception:  # noqa: BLE001, RUF100 - a failed stop must not stop the quit
            logger.warning("Could not stop the wake detector while quitting", exc_info=True)


def silence_voice_for_quit(bootstrap: object | None) -> None:
    """Cut speech now and stop the wake detector and microphone, for quitting.

    Speech is stopped first, so a reply in progress ends mid-sentence instead
    of finishing while the process tears down; then the voice orchestrator
    stops wake detection and closes the microphone. The work runs on a helper
    thread that quitting waits on for at most ``_QUIT_VOICE_STOP_TIMEOUT_S``,
    so a stuck audio device cannot keep Viola open. Never raises.
    """
    if bootstrap is None:
        return
    report: dict[str, object] = {}
    worker = threading.Thread(
        target=_stop_voice_for_quit,
        args=(bootstrap, report),
        name="quit-voice-stop",
        daemon=True,
    )
    worker.start()
    worker.join(_QUIT_VOICE_STOP_TIMEOUT_S)
    if worker.is_alive():
        logger.warning(
            "Voice stop still running after %.1fs while quitting; exiting anyway",
            _QUIT_VOICE_STOP_TIMEOUT_S,
        )
    else:
        logger.info(
            "Quitting: speech cut (%s), wake detection and microphone stopped=%s",
            ", ".join(report.get("speech_stopped", [])) or "nothing playing",  # type: ignore[arg-type]
            bool(report.get("voice_stopped")),
        )
