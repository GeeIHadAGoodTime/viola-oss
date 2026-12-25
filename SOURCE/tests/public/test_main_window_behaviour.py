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
import subprocess
import sys
import tempfile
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
    from http.server import BaseHTTPRequestHandler, HTTPServer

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

    server = HTTPServer(("127.0.0.1", 0), Page)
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
    normal = (screen.x() + 40, screen.y() + 40, screen.width() - 200, screen.height() - 150)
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


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--worker":
        _worker(sys.argv[2])
    else:
        unittest.main()
