"""Viola adds WebView2 itself, and never runs a file Microsoft did not sign."""

from __future__ import annotations

import importlib.util
import os
import sys
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@unittest.skipIf(importlib.util.find_spec("PySide6") is None, "PySide6 unavailable")
@unittest.skipUnless(sys.platform == "win32", "WebView2 is part of Windows")
class WebView2InstallTests(unittest.TestCase):
    def setUp(self):
        from ui.qt_native import webview2_install, webview2_player

        self.install, self.player = webview2_install, webview2_player
        self.installed = False
        self.runs: list[list[str]] = []
        self.signature = SimpleNamespace(status="Valid", subject="CN=Microsoft Corporation, O=Microsoft Corporation")
        self.works = True

        def run(command, **_kwargs):
            self.runs.append(command)
            self.installed = self.works
            return SimpleNamespace(returncode=0)

        for target, name, value in (
            (webview2_install, "_state", "idle"),
            (webview2_install, "_download", lambda path: Path(path).write_bytes(b"MZ")),
            (webview2_install.subprocess, "run", run),
            (webview2_player, "runtime_version", lambda: "159.0.4402.78" if self.installed else None),
            (webview2_player, "runtime_problem", lambda: "" if self.installed else "missing"),
        ):
            patcher = patch.object(target, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        patcher = patch("utils.desktop_updater._read_authenticode_signature", lambda _path: self.signature)
        patcher.start()
        self.addCleanup(patcher.stop)

    def video(self):
        from PySide6.QtWidgets import QApplication, QWidget
        from ui.qt_native.native_video import NativeVideo

        self.app = QApplication.instance() or QApplication([])
        self.window = QWidget()
        video = NativeVideo(
            self.window,
            QWidget(self.window),
            origin=lambda: "http://127.0.0.1:1",
            is_local_certificate_url=lambda _url: False,
            open_external=lambda _url: None,
            open_palette=lambda: None,
            set_fullscreen=lambda _on: None,
        )
        self.added: list[bool] = []
        video.added.connect(lambda: self.added.append(True))
        return video

    def wait(self, done):
        end = time.monotonic() + 10
        while not done() and time.monotonic() < end:
            self.app.processEvents()
            time.sleep(0.01)
        self.assertTrue(done())

    def test_a_missing_runtime_is_added_and_the_player_becomes_available(self):
        video = self.video()
        self.assertFalse(video.available())
        self.wait(lambda: self.added)
        self.assertTrue(video.available())
        self.assertEqual(self.install.state(), "installed")
        self.assertEqual([command[1:] for command in self.runs], [["/silent", "/install"]])
        self.assertFalse(Path(self.runs[0][0]).exists(), "the downloaded installer is removed again")

    def test_a_file_microsoft_did_not_sign_is_never_run(self):
        for status, subject in (("NotSigned", ""), ("Valid", "CN=Someone, O=Someone"), ("HashMismatch", "O=Microsoft Corporation")):
            self.install._state = "idle"
            self.signature = SimpleNamespace(status=status, subject=subject)
            video = self.video()
            self.assertFalse(video.available())
            self.wait(lambda: self.install.state() == "failed")
            self.assertEqual((self.runs, self.added), ([], []))

    def test_an_installer_that_changes_nothing_is_a_failure_and_is_not_repeated(self):
        self.works = False
        video = self.video()
        self.assertFalse(video.available())
        self.wait(lambda: self.install.state() == "failed")
        self.install.ensure_installed(lambda: None)
        self.assertFalse(video.available())
        self.assertEqual((len(self.runs), self.added), (1, []))

    def test_a_pc_that_has_webview2_downloads_nothing(self):
        self.installed = True
        self.assertTrue(self.video().available())
        self.assertEqual((self.install.state(), self.runs), ("idle", []))


if __name__ == "__main__":
    unittest.main()
