"""The real main window: keyboard focus, full screen and small screens.

Each case builds the real ViolaWebViewWindow (no backend, no audio) in its own
process. On Windows that process moves to a private desktop first, so the real
Windows window code runs without showing anything or taking the focus from
whoever is using the PC.
"""

from __future__ import annotations

import importlib.util
import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[2]
WINDOWS = sys.platform == "win32"


def _run(case: str) -> str:
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as data:
        env = {
            **os.environ,
            "VIOLA_DATA_DIR": data,
            "VIOLA_TEMP_DIR": data,
            "QTWEBENGINE_CHROMIUM_FLAGS": "--disable-gpu",
            "QT_QPA_PLATFORM": "windows" if WINDOWS else "offscreen",
            "PYTHONPATH": str(SOURCE),
            "PYTHONIOENCODING": "utf-8",
        }
        done = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--worker", case],
            cwd=SOURCE,
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=120,
        )
    if f"OK {case}" not in done.stdout:
        raise AssertionError(f"{case}: exit {done.returncode}\n{done.stdout[-2000:]}\n{done.stderr[-3000:]}")
    return done.stdout


@unittest.skipIf(importlib.util.find_spec("PySide6") is None, "PySide6 unavailable")
@unittest.skipUnless(WINDOWS, "the main window's native behaviour is Windows-only")
class MainWindowBehaviourTests(unittest.TestCase):
    def test_typing_right_after_opening_reaches_the_page(self):
        _run("typing")

    def test_leaving_full_screen_puts_the_page_back_inside_the_screen(self):
        _run("fullscreen")

    def test_window_follows_a_change_to_a_small_screen(self):
        _run("small_screen")

    def test_a_page_that_never_opened_is_asked_for_again(self):
        _run("lost_page")

    def test_slow_start_keeps_waiting_and_opens_by_itself(self):
        _run("slow_start")

    def test_stuck_start_is_reported_and_still_recovers(self):
        _run("stuck_start")


def _use_private_desktop() -> None:
    import ctypes

    user32 = ctypes.WinDLL("user32", use_last_error=True)
    user32.CreateDesktopW.restype = ctypes.c_void_p
    user32.CreateDesktopW.argtypes = [ctypes.c_wchar_p, *[ctypes.c_void_p] * 2, *[ctypes.c_uint32] * 2, ctypes.c_void_p]
    user32.SetThreadDesktop.argtypes = [ctypes.c_void_p]
    generic_all = 0x10000000
    desktop = user32.CreateDesktopW(f"viola-test-{os.getpid()}", None, None, 0, generic_all, None)
    if not desktop or not user32.SetThreadDesktop(desktop):
        raise OSError(ctypes.get_last_error(), "no private desktop")


def _worker(case: str) -> None:
    if WINDOWS:
        _use_private_desktop()
    from PySide6.QtCore import QEventLoop, QTimer
    from PySide6.QtWidgets import QApplication

    app = QApplication([sys.argv[0]])
    from ui.qt_native import webview_window

    def spin(ms: int) -> None:
        loop = QEventLoop()
        QTimer.singleShot(ms, loop.quit)
        loop.exec()

    globals()[f"_case_{case}"](app, webview_window, spin)
    print(f"OK {case}", flush=True)
    os.kill(os.getpid(), signal.SIGTERM)  # no teardown: QtWebEngine's can hang and is not under test


def _case_typing(app, module, spin) -> None:
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    from PySide6.QtCore import Qt, QUrl
    from PySide6.QtTest import QTest

    class Page(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.end_headers()
            self.wfile.write(
                b"<body>x<script>window.typed='';document.addEventListener('keydown',"
                b"e=>{if(e.key.length===1)window.typed+=e.key})</script>"
            )

        def log_message(self, *args):
            pass

    # Threading: Chromium also opens a spare connection that would block a plain HTTPServer.
    server = ThreadingHTTPServer(("127.0.0.1", 0), Page)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    # The start screen, then the app's own page over HTTP, as at a real start.
    # The second load must be a real navigation: that is what swaps Chromium's
    # input widget and used to drop the focus on the title bar.
    window = module.ViolaWebViewWindow(port=server.server_port)
    window.show()
    spin(500)
    loaded = []
    window.webview.loadFinished.connect(loaded.append)
    window.webview.load(QUrl(f"http://localhost:{server.server_port}/"))
    for _ in range(200):
        if loaded:
            break
        spin(50)
    assert loaded == [True], loaded

    # Keys go to whatever the window itself gave the focus.
    for key in "play a":
        QTest.keyClick(app.focusWidget(), key)
        spin(30)
    assert not window.isFullScreen(), "the space bar pressed the full screen button"
    typed = []
    window.webview.page().runJavaScript("window.typed", typed.append)
    for _ in range(50):
        if typed:
            break
        spin(100)
    assert typed == ["play a"], f"the page received {typed!r}"

    # The title bar buttons do not keep the keyboard after a click either.
    QTest.mouseClick(window.title_bar.btn_fullscreen, Qt.MouseButton.LeftButton)
    spin(400)
    window.exit_fullscreen()
    spin(400)
    QTest.keyClick(app.focusWidget(), " ")
    spin(200)
    assert not window.isFullScreen(), "the space bar pressed the full screen button again"


def _case_fullscreen(app, module, spin) -> None:
    screen = app.primaryScreen().availableGeometry()
    # Never smaller than the window may be: it would grow past the edge of a 1024 pixel wide screen.
    smallest = module.minimum_size_for(screen.getRect())
    width, height = max(smallest[0], screen.width() - 200), max(smallest[1], screen.height() - 150)
    normal = (screen.right() + 1 - width, screen.bottom() + 1 - height, width, height)
    for maximized in (True, False):
        module.save_window_state(normal, maximized)
        window = module.ViolaWebViewWindow(port=59999)
        window.show()
        spin(500)
        before = window.geometry().getRect()
        for _ in range(2):
            window.enter_fullscreen()
            spin(500)
            assert window.geometry() == app.primaryScreen().geometry(), window.geometry()
            window.exit_fullscreen()
            spin(700)
            after = window.geometry().getRect()
            assert after == before, f"maximized={maximized}: {before} became {after}"
            close = window.title_bar.btn_close
            right = close.mapToGlobal(close.rect().topRight()).x()
            assert right <= screen.right(), f"Close button ends at {right}, screen at {screen.right()}"
        window.hide()


def _case_small_screen(app, module, spin) -> None:
    screen = app.primaryScreen()
    full = screen.availableGeometry()
    module.save_window_state((full.x(), full.y(), min(1100, full.width()), min(650, full.height())), False)
    window = module.ViolaWebViewWindow(port=59999)
    window.show()
    spin(500)

    # A test cannot change the real resolution, so the window is told that its
    # screen is now 1024x768 at 125% (819x576 after the taskbar) and Qt's own
    # signal for a changed screen is sent.
    small = (full.x(), full.y(), 819, 576)
    window._current_screen_rect = lambda: small
    window.enter_fullscreen()
    spin(300)
    screen.availableGeometryChanged.emit(full)
    window.exit_fullscreen()
    spin(500)
    assert window.geometry().getRect() == small, f"after full screen: {window.geometry().getRect()}"

    window.showMaximized()
    spin(300)
    window.showNormal()
    spin(500)
    assert window.geometry().getRect() == small, f"after maximize: {window.geometry().getRect()}"

    # Back on a large screen the usual minimum returns.
    del window._current_screen_rect
    screen.availableGeometryChanged.emit(full)
    spin(200)
    assert window.minimumSize().toTuple() == module.minimum_size_for(full.getRect())


def _case_lost_page(app, module, spin) -> None:
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    asked = []
    slow = threading.Event()

    class Page(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path != "/favicon.ico":
                asked.append(self.path)
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(b"<body>opened" + b" " * 70000)
            self.wfile.flush()
            if slow.is_set():
                time.sleep(3)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Page)
    module._SHELL_LOAD_RETRY_MS = 1000

    def opened(window) -> bool:
        for _ in range(200):
            if window._react_ui_loaded:
                return True
            spin(50)
        return False

    # Dropped before it reached the server, with no failure to react to. The view
    # still names the new page, as it does when Chromium drops the request itself.
    threading.Thread(target=server.serve_forever, daemon=True).start()
    window = module.ViolaWebViewWindow(port=server.server_port)
    window.show()
    spin(300)
    window._load_react_ui()
    window.webview.stop()
    real_url = window.webview.url
    window.webview.url = lambda: module.QUrl(window._react_ui_load_url or real_url())
    assert opened(window), "a dropped first request left the start screen up"
    spin(2500)
    assert len(asked) == 1, f"asked {len(asked)} times for a page that had opened"

    # Refused, then available.
    window._react_ui_loaded = False
    window._react_ui_load_url = None
    window.webview.setHtml("start screen")
    spin(300)
    with socket.socket() as unused:  # a new port: Chromium keeps a spare connection to the old one
        unused.bind(("127.0.0.1", 0))
        window.port = unused.getsockname()[1]
    window._load_react_ui()
    for _ in range(300):
        if window._react_ui_load_failed:
            break
        spin(50)
    assert window._react_ui_load_failed, "the refused request was not reported"
    server = ThreadingHTTPServer(("127.0.0.1", window.port), Page)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    assert opened(window), "a refused first request left the start screen up"

    # Opened but slow to finish: not asked for a second time.
    window._react_ui_loaded = False
    window._react_ui_load_url = None
    window.webview.setHtml("start screen")
    spin(300)
    asked.clear()
    slow.set()
    window._load_react_ui()
    assert opened(window), "the slow page never finished"
    assert len(asked) == 1, f"a slow page was asked for {len(asked)} times"


def _start_with_backend(module, start_backend, **policy):
    """The real window and the real coordinator around a stand-in backend boot."""
    from types import SimpleNamespace

    from ui.qt_native import startup_controller
    from ui.qt_native.startup_types import HealthStatus, StartupPolicy

    booted = []

    def boot(host, port, _policy):
        start_backend()
        booted.append(True)
        return startup_controller.BackendStartupResult(boot=SimpleNamespace(music=None))

    startup_controller._start_backend = boot
    window = module.ViolaWebViewWindow(port=59999)
    window.opened, window.failures, window.pages = [], [], []
    window._load_react_ui = lambda: window.opened.append(True)
    real_set_html = window.webview.setHtml
    window.webview.setHtml = lambda text, *a: (window.pages.append(text), real_set_html(text, *a))
    coordinator = startup_controller.StartupCoordinator(
        api_client=SimpleNamespace(backend_ready=False, base_url="http://localhost:59999"),
        host="127.0.0.1",
        port=59999,
        policy=StartupPolicy(initial_probe_delay_ms=20, readiness_backoff_ms=(50,), **policy),
        health_probe=lambda: HealthStatus(ready=bool(booted), status="ok" if booted else "starting"),
    )
    window.attach_startup_coordinator(coordinator)
    coordinator.failed.connect(lambda phase, _payload: window.failures.append(phase))
    window.show()
    coordinator.start()
    return window, coordinator


def _case_slow_start(app, module, spin) -> None:
    import ast
    import time

    text = Path(__file__).read_text(encoding="utf-8")

    def slow_but_working():
        until = time.monotonic() + 3.0
        while time.monotonic() < until:
            ast.unparse(ast.parse(text))  # real work, spread over much code, as loading modules is

    window, _ = _start_with_backend(module, slow_but_working, readiness_timeout_s=1.0, slow_start_notice_s=0.5)
    spin(2000)
    assert window.failures == [], f"a start that was still working was called failed: {window.failures}"
    assert not window.opened
    assert "still starting" in window.pages[-1], "the user was not told that Viola is still starting"
    spin(2500)
    assert window.opened == [True] and window.failures == []


def _case_stuck_start(app, module, spin) -> None:
    import threading

    release = threading.Event()
    window, coordinator = _start_with_backend(module, release.wait, readiness_timeout_s=1.0, slow_start_notice_s=0.5)
    spin(2500)
    assert window.failures == ["readiness_timeout"], window.failures
    assert "Backend Failed" in window.pages[-1]
    # "Try again" while the first boot is still running waits for it again.
    window._retry_startup()
    assert coordinator.state().value != "failed"
    spin(2000)
    assert window.failures == ["readiness_timeout"] * 2, window.failures
    # And without any click the window opens once the backend does come up.
    release.set()
    spin(1500)
    assert window.opened == [True]


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--worker":
        _worker(sys.argv[2])
    else:
        unittest.main()
