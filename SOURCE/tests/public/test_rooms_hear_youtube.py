"""Music for other rooms follows the YouTube player.

YouTube plays in WebView2 on Windows. ProcTap records a process with its
children, but Viola's own process does not cover WebView2, so 1.0.5 sent the
other rooms silence. The capture has to record the player's own process, which
appears after the play command and changes when the player reopens.
"""

import os
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from audio_core.capture import _proctap_subprocess, hub_audio_controller, source_audio_controller
from audio_core.capture.proctap_provider import ProcTapProvider
from audio_core.streaming import pipeline_wiring


class FakeCapture:
    """Stands in for the capture worker process."""

    pids: list[int] = []
    sample_width, sample_rate, last_start_failure = 4, 44100, None

    def set_callback(self, fn):
        self.alive = True

    def start(self, pid, *, use_system_loopback=False):
        FakeCapture.pids.append(pid)
        return True

    def is_alive(self):
        return self.alive

    def get_rms(self):
        return 0.0

    def stop(self):
        self.alive = False


class RoomsHearYouTube(unittest.TestCase):
    def setUp(self):
        FakeCapture.pids = []
        self.addCleanup(source_audio_controller.set_embedded_player_pid, None)
        self.addCleanup(pipeline_wiring.set_embedded_source, False)
        for patcher in (
            patch("audio_core.capture.proctap_provider.find_audio_child_pid", return_value=None),
            patch.object(_proctap_subprocess, "SubprocessProcTap", FakeCapture),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def wait_for(self, pids):
        end = time.monotonic() + 10
        while FakeCapture.pids != pids and time.monotonic() < end:
            time.sleep(0.01)
        self.assertEqual(FakeCapture.pids, pids)

    def test_capture_follows_the_player(self):
        me = os.getpid()
        provider = ProcTapProvider()
        self.addCleanup(provider.stop)
        pipeline_wiring.set_embedded_source(True)
        provider.start()
        provider.notify_pid(me)
        self.wait_for([me])
        source_audio_controller.set_embedded_player_pid(4242)
        self.wait_for([me, 4242])
        # The next song in the same player must not restart the capture.
        provider.notify_pid(4242)
        provider.request_rescan()
        time.sleep(0.3)
        self.wait_for([me, 4242])
        # Closed and reopened: a new process.
        source_audio_controller.set_embedded_player_pid(None)
        time.sleep(0.1)
        source_audio_controller.set_embedded_player_pid(5353)
        self.wait_for([me, 4242, 5353])

    def test_a_player_left_open_does_not_take_over_other_music(self):
        me = os.getpid()
        provider = ProcTapProvider()
        self.addCleanup(provider.stop)
        source_audio_controller.set_embedded_player_pid(4242)
        provider.start()
        provider.notify_pid(me)
        self.wait_for([me])
        time.sleep(0.3)
        self.wait_for([me])

    def test_the_players_sound_is_recorded_from_its_browser_process(self):
        sound = SimpleNamespace(ProcessId=222, Process=SimpleNamespace(name=lambda: "msedgewebview2.exe"))
        source_audio_controller.set_embedded_player_pid(200)
        self.assertEqual(hub_audio_controller._capture_target(sound), 200)
        source_audio_controller.set_embedded_player_pid(None)
        self.assertEqual(hub_audio_controller._capture_target(sound), 222)

    def test_two_stops_at_once_are_safe(self):
        real = REAL_CAPTURE()
        entered = threading.Event()

        class Process:
            def join(self, timeout=None):
                entered.set()
                time.sleep(0.1)

            def is_alive(self):
                return False

            def close(self):
                pass

        real._process = Process()
        first = threading.Thread(target=real.stop)
        first.start()
        entered.wait(5)
        real.stop()
        first.join(5)
        self.assertFalse(real.is_alive())


REAL_CAPTURE = _proctap_subprocess.SubprocessProcTap

if __name__ == "__main__":
    unittest.main()
