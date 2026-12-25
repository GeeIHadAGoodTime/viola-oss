"""Only a missing or too old WebView2 runtime is reported as one."""

from __future__ import annotations

import ctypes
import importlib.util
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch


@unittest.skipIf(importlib.util.find_spec("PySide6") is None, "PySide6 unavailable")
@unittest.skipUnless(sys.platform == "win32", "WebView2 is part of Windows")
class RuntimeProblemTests(unittest.TestCase):
    def problem(self, result: int, version: str = "") -> tuple[str | None, str]:
        from ui.qt_native import webview2_player

        def query(_folder, _out):
            return result

        library = SimpleNamespace(GetAvailableCoreWebView2BrowserVersionString=query)
        with (
            patch.object(webview2_player.ctypes, "WinDLL", lambda _path: library),
            patch.object(webview2_player, "_take_string", lambda _out: version),
        ):
            return webview2_player.runtime_version(), webview2_player.runtime_problem()

    def test_each_answer_from_windows(self):
        self.assertEqual(self.problem(0, "159.0.4402.78"), ("159.0.4402.78", ""))
        self.assertEqual(self.problem(0, "90.0.818.66"), (None, "outdated"))
        self.assertEqual(self.problem(0x80070002), (None, "missing"))
        self.assertEqual(self.problem(0x80070005), (None, ""), "access denied is not a missing runtime")

    def test_the_real_loader_answers_not_installed_with_the_code_used_here(self):
        from ui.qt_native import webview2_player

        query = ctypes.WinDLL(str(webview2_player.loader_path())).GetAvailableCoreWebView2BrowserVersionString
        query.argtypes = [ctypes.c_wchar_p, ctypes.c_void_p]
        query.restype = ctypes.c_uint32
        out = ctypes.c_void_p()
        # A folder without a runtime in it is the same question as a PC without one.
        self.assertEqual(query("Z:\\no-webview2-here", ctypes.addressof(out)), webview2_player._NOT_INSTALLED)

    def test_a_player_that_failed_for_another_reason_does_not_blame_the_runtime(self):
        from ui.qt_native import native_video, webview2_player

        player = SimpleNamespace(available=lambda: False)
        with patch.object(webview2_player, "runtime_problem", lambda: ""):
            self.assertEqual(native_video.NativeVideo.runtime_problem(player), "")
        with patch.object(webview2_player, "runtime_problem", lambda: "missing"):
            self.assertEqual(native_video.NativeVideo.runtime_problem(player), "missing")

    def test_it_says_when_viola_is_adding_the_runtime(self):
        from ui.qt_native import native_video, webview2_player

        player = SimpleNamespace(available=lambda: False)

        def answer(problem: str, installer) -> str:
            with (
                patch.object(webview2_player, "runtime_problem", lambda: problem),
                patch.dict(sys.modules, {"ui.qt_native.webview2_install": installer}),
                patch.dict(vars(sys.modules["ui.qt_native"])),
            ):
                # An import takes the package's attribute before sys.modules.
                vars(sys.modules["ui.qt_native"]).pop("webview2_install", None)
                return native_video.NativeVideo.runtime_problem(player)

        for state, expected in (("installing", "installing"), ("failed", "missing"), ("idle", "missing")):
            with self.subTest(state=state):
                self.assertEqual(answer("missing", SimpleNamespace(state=lambda state=state: state)), expected)
        # Windows lists the runtime a little before its installer is done.
        self.assertEqual(answer("", SimpleNamespace(state=lambda: "installing")), "installing")
        self.assertEqual(answer("", SimpleNamespace(state=lambda: "installed")), "")
        self.assertEqual(answer("missing", None), "missing", "without the installer the user has to do it")


if __name__ == "__main__":
    unittest.main()
