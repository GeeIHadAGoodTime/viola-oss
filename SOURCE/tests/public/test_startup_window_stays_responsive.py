"""The window must not wait for the music player while Viola starts.

1.0.5 froze its window for about 8 s on a clean, slow PC: the ``ready`` slots
read ``bootstrap.music.player`` on the Qt main thread and waited for the lazy
controller to be built. These run the real methods with inert Qt seams.
"""
import ast
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

ROOT = Path(__file__).resolve().parents[2]
CONTROLLER = ROOT / "ui/qt_native/startup_controller.py"
WIRING = {
    "_wire_video_widget",
    "_wire_browser_webview",
    "_wire_browser_overlay_controller",
    "_wire_frame_streamer",
    "_wire_cdp_browser_server",
    "_attach_update_scheduler",
}
# Small helpers that are already loaded long before the backend is ready.
ALREADY_LOADED = {"PySide6", "asyncio", "sys", "config.settings", "core.asyncio_safe", "core.user_context"}


class SignalSeam:
    def __init__(self):
        self.events = []
        self.fired = threading.Event()

    def emit(self, value):
        self.events.append((value, threading.get_ident()))
        self.fired.set()


def load_controller():
    tree = ast.parse(CONTROLLER.read_text(encoding="utf-8"))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "StartupCoordinator")
    names = {"_announce_ready", "_handle_ready_prepared"}
    body = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in names]
    body += [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_prepare_ready_slots"]
    modules = next(
        n for n in tree.body if isinstance(n, ast.AnnAssign) and getattr(n.target, "id", "") == "_READY_SLOT_MODULES"
    )
    importer = Mock()
    namespace = {"threading": threading, "logger": Mock(), "importlib": importer, "Any": object}
    future = ast.parse("from __future__ import annotations").body
    exec(compile(ast.Module(body=[*future, modules, *body], type_ignores=[]), str(CONTROLLER), "exec"), namespace)
    return namespace, importer


class StartupWindowTests(unittest.TestCase):
    def setUp(self):
        self.ns, self.importer = load_controller()

    def coordinator(self, backend):
        item = SimpleNamespace(ready=SignalSeam(), ready_prepared=SignalSeam(), _backend=backend)
        self.ns["_announce_ready"](item, backend)
        return item

    def test_slow_music_player_is_built_off_the_calling_thread(self):
        release, built_on = threading.Event(), []

        def materialize():
            built_on.append(threading.get_ident())
            release.wait(10)

        backend = SimpleNamespace(music=SimpleNamespace(materialize=materialize))
        item = self.coordinator(backend)  # returns while the player is still being built
        assert item.ready.events == [] and item.ready_prepared.events == []
        release.set()
        assert item.ready_prepared.fired.wait(10)
        assert built_on and built_on[0] != threading.get_ident()
        self.ns["_handle_ready_prepared"](item, backend)
        assert [e[0] for e in item.ready.events] == [backend]

    def test_failed_preparation_still_opens_the_window(self):
        self.importer.import_module.side_effect = ImportError("synthetic")
        backend = SimpleNamespace(music=SimpleNamespace(materialize=Mock(side_effect=RuntimeError("synthetic"))))
        item = self.coordinator(backend)
        assert item.ready_prepared.fired.wait(10)

    def test_preparation_for_a_replaced_backend_is_ignored(self):
        item = SimpleNamespace(ready=SignalSeam(), _backend=object())
        self.ns["_handle_ready_prepared"](item, object())
        assert item.ready.events == []

    def test_every_module_the_window_steps_load_is_loaded_first(self):
        tree = ast.parse((ROOT / "viola_qt.py").read_text(encoding="utf-8"))
        used = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name in WIRING:
                for inner in ast.walk(node):
                    if isinstance(inner, ast.ImportFrom):
                        used.add(inner.module)
                    elif isinstance(inner, ast.Import):
                        used.update(a.name for a in inner.names)
        missing = {m for m in used if m not in ALREADY_LOADED and m.split(".")[0] != "PySide6"}
        missing -= set(self.ns["_READY_SLOT_MODULES"]) | {"utils.macos_updater"}
        assert not missing, "the window would wait while loading: %s" % sorted(missing)


if __name__ == "__main__":
    unittest.main()
