"""The update button is built with the real Velopack library, not a stand-in.

Up to 1.0.5 "Restart now" always failed: ``UpdateOptions()`` needs values and got
none. Every other updater test injects a fake manager, so none of them ran it.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

try:
    import velopack
except ImportError:
    velopack = None

from utils import velopack_updater
from utils.velopack_updater import VelopackApplyError, VelopackNotInstalled, VelopackUpdater

FEED = "https://updates.example/win"
MANIFEST = """<?xml version="1.0" encoding="utf-8"?>
<package xmlns="http://schemas.microsoft.com/packaging/2010/07/nuspec.xsd"><metadata>
<id>com.example.App</id><title>App</title><description>App</description><authors>App</authors>
<version>1.0.4</version><channel>win</channel><mainExe>App.exe</mainExe><os>win</os><rid>win-x64</rid>
</metadata></package>
"""


@unittest.skipIf(velopack is None, "velopack is not installed here")
class RealLibraryTests(unittest.TestCase):
    def test_outside_an_install_it_says_not_installed(self) -> None:
        with self.assertRaises(VelopackNotInstalled):
            VelopackUpdater(FEED)._build_manager()

    def test_the_options_hold_our_values(self) -> None:
        made = []
        library = SimpleNamespace(
            UpdateOptions=velopack.UpdateOptions, UpdateManager=lambda url, options: made.append((url, options)) or "m"
        )
        with mock.patch.object(velopack_updater, "_import_velopack", return_value=library):
            self.assertEqual(VelopackUpdater(FEED)._build_manager(), "m")
        (url, options) = made[0]
        self.assertEqual(url, FEED)
        self.assertIs(options.AllowVersionDowngrade, False)
        self.assertEqual(options.ExplicitChannel, "win")

    @unittest.skipUnless(velopack_updater.sys.platform == "win32", "Windows install layout")
    def test_an_installed_copy_gets_a_working_manager(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for name in ("current", "packages"):
                (root / name).mkdir()
            (root / "Update.exe").write_bytes(b"")
            (root / "current" / "sq.version").write_text(MANIFEST, encoding="utf-8")
            where = velopack.VelopackLocatorConfig(
                RootAppDir=str(root),
                UpdateExePath=str(root / "Update.exe"),
                PackagesDir=str(root / "packages"),
                ManifestPath=str(root / "current" / "sq.version"),
                CurrentBinaryDir=str(root / "current"),
                IsPortable=False,
            )
            library = SimpleNamespace(
                UpdateOptions=velopack.UpdateOptions,
                UpdateManager=lambda url, options: velopack.UpdateManager(url, options, where),
            )
            with mock.patch.object(velopack_updater, "_import_velopack", return_value=library):
                manager = VelopackUpdater(FEED)._build_manager()
            self.assertEqual(manager.get_current_version(), "1.0.4")


class UnknownLibraryTests(unittest.TestCase):
    def test_a_library_that_refuses_our_values_stops_the_update(self) -> None:
        library = SimpleNamespace(UpdateOptions=lambda: None, UpdateManager=lambda *a: "permissive")
        with mock.patch.object(velopack_updater, "_import_velopack", return_value=library):
            with self.assertRaises(VelopackApplyError):
                VelopackUpdater(FEED)._build_manager()


if __name__ == "__main__":
    unittest.main()
