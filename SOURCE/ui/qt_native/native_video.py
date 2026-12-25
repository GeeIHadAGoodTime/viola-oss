"""Keep the WebView2 video player lined up with Viola's window (Windows only).

React owns where the video goes and when it may be seen; ``ViolaBridge`` passes
that on. This class owns the player's lifetime: it is created for the first
video, reused for the next ones, and closed when the page that drives it goes
away, so music never plays on without anything able to stop it.
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from urllib.parse import urlparse

from PySide6.QtCore import QEvent, QObject, QPoint, QRect, QTimer, Signal

from core.logging_config import get_logger
from core.platform import get_data_dir

logger = get_logger(__name__)

PLAYER_PATH = "/static/webviews/youtube_iframe_v3.html"
# A new song remounts React's player: keep the control for a moment, not a restart.
_IDLE_CLOSE_MS = 20_000
# In full screen this strip stays the window's, so moving the mouse to the top
# edge still brings the title bar back.
_FULLSCREEN_TOP_STRIP_PX = 3


def is_player_url(url: str, origin: str) -> bool:
    """True only for Viola's own player page on Viola's own local address."""
    try:
        wanted, parts = urlparse(origin), urlparse(url)
        return (parts.scheme, parts.netloc, parts.path) == (wanted.scheme, wanted.netloc, PLAYER_PATH)
    except ValueError:
        return False


def _tell_capture(pid: int | None) -> None:
    """Music for other rooms is captured from the player's own process."""
    from audio_core.capture.source_audio_controller import set_embedded_player_pid

    set_embedded_player_pid(pid)


class NativeVideo(QObject):
    """The one native video player of the main window."""

    message = Signal(str)
    failed = Signal(str)
    # WebView2 was missing and Viola has added it: the next video can play here.
    added = Signal()
    _runtime_installed = Signal()  # from the installer's thread to this one

    def __init__(
        self,
        window: QObject,
        webview: QObject,
        *,
        origin: Callable[[], str],
        is_local_certificate_url: Callable[[str], bool],
        open_external: Callable[[str], None],
        open_palette: Callable[[], None],
        set_fullscreen: Callable[[bool], object],
    ) -> None:
        super().__init__(window)
        self._window = window
        self._webview = webview
        self._origin = origin
        self._is_local_certificate_url = is_local_certificate_url
        self._open_external = open_external
        self._open_palette = open_palette
        self._set_fullscreen = set_fullscreen
        self._player = None
        self._available: bool | None = None
        self._runtime_installed.connect(self._on_runtime_installed)
        self._open = False
        self._visible = False
        self._css_rect: QRect | None = None
        self._fullscreen = False
        self._idle = QTimer(self)
        self._idle.setSingleShot(True)
        self._idle.setInterval(_IDLE_CLOSE_MS)
        self._idle.timeout.connect(self.shutdown)
        webview.installEventFilter(self)
        window.installEventFilter(self)

    # ---- from React ----

    def available(self) -> bool:
        """Whether this PC can play here. Once it failed, no for the session."""
        if self._available is None:
            self._available = False
            if sys.platform == "win32":
                from ui.qt_native import webview2_install
                from ui.qt_native.webview2_player import runtime_problem, runtime_version

                version = runtime_version()
                self._available = version is not None
                logger.info("Native video player: %s", f"WebView2 {version}" if version else "not available")
                if version is None and runtime_problem():
                    webview2_install.ensure_installed(self._runtime_installed.emit)
        return self._available

    def _on_runtime_installed(self) -> None:
        self._available = None
        if self.available():
            self.added.emit()

    def runtime_problem(self) -> str:
        """Why Windows' WebView2 stops us from playing here, or ``""`` when it does not.

        ``"missing"`` or ``"outdated"``: the user has to install it.
        ``"installing"``: Viola is adding it right now.
        """
        if self.available():
            return ""
        from ui.qt_native.webview2_player import runtime_problem

        try:
            from ui.qt_native import webview2_install
        except ImportError:
            return runtime_problem()
        # Asked first: Windows already lists the runtime while Microsoft's
        # installer is still at work, and until that ends we cannot play here.
        if webview2_install.state() == "installing":
            return "installing"
        return runtime_problem()

    def open(self, path: str) -> bool:
        """Load the player page. ``path`` must be Viola's own player page."""
        origin = self._origin()
        url = origin + path if path.startswith("/") else path
        if not is_player_url(url, origin):
            logger.warning("Native video player: refused a page that is not the player")
            return False
        if not self.available():
            return False
        self._idle.stop()
        if self._player is None and not self._create():
            return False
        self._open = True
        self._leave_fullscreen()
        self._player.navigate(url)
        self._place()
        logger.info("Native video player: video opened")
        return True

    def post(self, message: str) -> None:
        if self._player is not None and self._open:
            self._player.post_json(message)

    def set_bounds(self, x: int, y: int, width: int, height: int, visible: bool) -> None:
        self._css_rect = QRect(x, y, width, height)
        self._visible = bool(visible)
        self._place()

    def close(self) -> None:
        """React's player is gone: stop the sound now, the control a little later."""
        self._open = False
        self._leave_fullscreen()
        if self._player is not None:
            self._player.navigate("about:blank")
            self._place()
            self._idle.start()

    # ---- from the window ----

    def shutdown(self) -> None:
        """Close the control and its processes (idle, page reload, quit)."""
        self._idle.stop()
        self._open = False
        self._leave_fullscreen()
        player, self._player = self._player, None
        if player is not None:
            _tell_capture(None)
            player.close()
            player.deleteLater()

    @property
    def is_on_screen(self) -> bool:
        """The control covers part of the page right now."""
        return self._player is not None and self._shown()

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        kind = event.type()
        # Qt can still deliver events while Python is taking this object apart.
        if getattr(self, "_player", None) is not None:
            if kind in (QEvent.Type.Move, QEvent.Type.Resize, QEvent.Type.DevicePixelRatioChange):
                self._place()
                if watched is self._window:
                    self._player.parent_moved()
            elif kind == QEvent.Type.WinIdChange and watched is self._window:
                # Qt rebuilt the native window; the control moves to the new one.
                self._player.set_parent_window(int(self._window.winId()))
                self._place()
        return super().eventFilter(watched, event)

    # ---- internals ----

    def _create(self) -> bool:
        from ui.qt_native.webview2_player import WebView2Player

        player = WebView2Player(
            int(self._window.winId()),
            get_data_dir() / "webview2",
            is_allowed_url=lambda url: is_player_url(url, self._origin()),
            is_local_certificate_url=self._is_local_certificate_url,
            open_external=self._open_external,
            parent=self,
        )
        player.ready.connect(self._on_ready)
        player.message.connect(self._on_message)
        player.failed.connect(self._on_failed)
        player.fullscreen_changed.connect(self._on_fullscreen)
        player.escape_pressed.connect(lambda: self._set_fullscreen(False))
        player.palette_requested.connect(self._open_palette)
        self._player = player
        player.start()
        return self._player is not None

    def _shown(self) -> bool:
        rect = self._css_rect
        return self._open and (
            self._fullscreen or (self._visible and rect is not None and rect.width() > 0 and rect.height() > 0)
        )

    def _place(self) -> None:
        """React's CSS pixels -> physical pixels inside the native window."""
        if self._player is None:
            return
        area = QRect(QPoint(0, 0), self._webview.size())
        rect = area if self._fullscreen else (self._css_rect or area)
        # Never past the page's own edges: a scrolled video must not cover the title bar.
        shown = self._shown() and rect.intersects(area)
        if shown:
            rect = rect.intersected(area)
            if self._window.isFullScreen() and rect.top() < _FULLSCREEN_TOP_STRIP_PX:
                rect.setTop(_FULLSCREEN_TOP_STRIP_PX)
        origin = self._webview.mapTo(self._window, QPoint(0, 0))
        ratio = float(self._window.devicePixelRatioF())
        left, top = round((origin.x() + rect.x()) * ratio), round((origin.y() + rect.y()) * ratio)
        self._player.set_rect(
            QRect(left, top, round(rect.width() * ratio), round(rect.height() * ratio)),
            shown,
        )

    def _on_ready(self) -> None:
        if self._player is not None:
            _tell_capture(self._player.browser_process_id())

    def _on_message(self, text: str) -> None:
        if self._open:
            self.message.emit(text)

    def _on_failed(self, reason: str) -> None:
        self._available = False
        self.shutdown()
        self.failed.emit(reason)

    def _on_fullscreen(self, active: bool) -> None:
        """The video's own full screen button."""
        if active == self._fullscreen or (active and not self._open):
            return
        self._fullscreen = active
        self._set_fullscreen(active)
        self._place()

    def _leave_fullscreen(self) -> None:
        if self._fullscreen:
            self._fullscreen = False
            self._set_fullscreen(False)
