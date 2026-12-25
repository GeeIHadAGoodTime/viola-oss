"""
Audio ducking - automatically reduce music volume during speech recognition and TTS.

This helps Viola hear you better by reducing background music volume when:
1. Listening for a command (STT active)
2. Speaking a response (TTS active)
"""

from __future__ import annotations

import threading
import time
from typing import Any, Literal

from core.constants import TIMEOUT_MEDIUM
from core.logging_config import get_logger

logger = get_logger(__name__)

# How often a restore fade looks for a new duck that cancels it.
_FADE_CANCEL_POLL_S = 0.005


class AudioDucker:
    """
    Manages automatic audio ducking (volume reduction) during voice interaction.

    Features:
    - Smooth volume transitions (fade in/out)
    - Nested ducking support (multiple concurrent duck requests)
    - Automatic restoration when all requests complete
    - Thread-safe operation
    - Timeout safety net (auto-unduck after max duration)
    """

    # Maximum time audio can stay ducked before auto-restoring (safety net)
    MAX_DUCK_DURATION = 60.0  # 60 seconds

    def __init__(self, music_player: Any, duck_level: int = 20, fade_duration: float = 0.3):
        """
        Initialize audio ducker.

        Args:
            music_player: MusicPlayer instance with volume control
            duck_level: Target volume level when ducked (0-100)
            fade_duration: Time in seconds for fade transitions
        """
        self.music_player = music_player
        self.duck_level = max(0, min(100, duck_level))
        self.fade_duration = max(0.1, fade_duration)

        self._lock = threading.Lock()
        self._original_volume: int | None = None
        self._active_duck_level = self.duck_level
        self._duck_count = 0  # Number of active duck requests
        self._fade_thread: threading.Thread | None = None
        self._fade_cancel = threading.Event()
        self._timeout_timer: threading.Timer | None = None
        # Volume an in-flight un-duck fade is restoring to. A duck that starts
        # during that fade must restore to it, not to the half-faded level.
        self._restore_target: int | None = None
        # The current duck session actually lowered the volume. False while
        # nothing was playing when it began: that duck is a no-op (it used to
        # set the idle player to 20 and back, 1.0.5 build-7 laptop report),
        # and a nested duck applies it once music has started.
        self._duck_applied = False

        logger.info(
            "AudioDucker initialized: duck_level=%s, fade_duration=%ss",
            self.duck_level,
            self.fade_duration,
        )

    @staticmethod
    def _reported_playing(state: Any) -> bool | None:
        """The player's own is_playing (None when it does not say)."""
        value = getattr(state, "is_playing", None)
        if value is None and isinstance(state, dict):
            value = state.get("is_playing")
        return None if value is None else bool(value)

    def _player_detail(self) -> str:
        """What the player says, for DUCK_SKIPPED.

        Build 10 on the laptop: four DUCK_SKIPPED lines while Spotify played,
        and nothing saying which state the player was in or which backend it held.
        """
        try:
            player = getattr(self.music_player, "player", self.music_player)
            phase = getattr(getattr(getattr(player, "_playback_sm", None), "phase", None), "name", None)
            state = getattr(player, "_state", None)
            now = getattr(state, "now_playing", None)
            backend = getattr(player, "_backend", None)
            handle = getattr(backend, "_handle", None)
            active = getattr(handle, "is_active", None)
            return "phase=%s track=%s provider=%s backend=%s handle_active=%s" % (
                phase,
                "yes" if now is not None else "no",
                getattr(now, "provider", None),
                type(backend).__name__ if backend is not None else None,
                active() if callable(active) else None,
            )
        except Exception as exc:  # a log detail must never break ducking
            return "detail_unavailable=%s" % type(exc).__name__

    def duck(self) -> None:
        """
        Duck (lower) the audio volume.
        Can be called multiple times (nested) - volume restored only when all ducks end.
        A duck that starts while the player reports nothing playing changes
        nothing; a nested duck after music started applies it then.
        """
        import threading as th

        with self._lock:
            self._duck_count += 1

            if self._duck_count > 1 and not self._duck_applied:
                # The session began with nothing playing; music may have
                # started since (e.g. "Viola, play jazz" then the spoken reply).
                try:
                    if self._reported_playing(self.music_player.state()) is False:
                        logger.debug("🔉 Nested duck: still nothing playing (count: %s)", self._duck_count)
                        return
                except Exception as e:
                    logger.debug("Nested duck could not read the player state: %s", e)
                    return
                self._apply_duck_locked(th.current_thread().name)
                return

            if self._duck_count == 1:
                state = None
                try:
                    # One read of the player state serves both the "is anything
                    # playing" check and the level to restore (it was read twice).
                    state = self.music_player.state()
                    if self._reported_playing(state) is False and not (
                        self._fade_thread is not None and self._fade_thread.is_alive()
                    ):
                        self._duck_applied = False
                        self._start_timeout_timer()
                        logger.info(
                            "🔉 DUCK_SKIPPED: nothing is playing, volume left as it is (%s)",
                            self._player_detail(),
                        )
                        return
                except Exception as e:
                    logger.debug("Duck could not read the player state: %s", e)
                self._apply_duck_locked(th.current_thread().name, state)
            else:
                logger.debug("🔉 Nested duck request (count: %s)", self._duck_count)

    def user_volume(self) -> int | None:
        """The level the user chose while the player sits at the duck level, else None.

        While Viola talks the player really is at the duck level, and the
        embedded player follows the broadcast ``volume``. So that value cannot
        also be what the slider shows: on the laptop the slider sat at the duck
        level through every change. This is what the slider and any relative
        "volume up" must use instead.
        """
        with self._lock:
            if self._duck_applied and self._original_volume is not None:
                return self._original_volume
            if self._restore_target is not None and self._fade_thread is not None and self._fade_thread.is_alive():
                return self._restore_target
            return None

    def user_volume_to_save(self) -> int | None:
        """Like ``user_volume``, but never waits for the lock.

        The player saves its state from inside ``set_volume``, and this class
        calls ``set_volume`` while holding the lock (``_on_timeout``): waiting
        here would hang both for good. ``_original_volume`` is cleared only
        after ``_restore_target`` is set, so reading them in this order never
        misses the user's level.
        """
        original = self._original_volume
        if original is not None:
            return original
        target, fade = self._restore_target, self._fade_thread
        return target if fade is not None and fade.is_alive() else None

    def adopt_user_volume(self, level: int) -> int:
        """Take a volume the user just chose; return the level the player must go to now.

        A change made while ducked used to be set on the player and then wiped
        by the un-duck, which restored the old level ("set the volume to 30" by
        voice ended back at 80). Now it becomes the level to come back to, and
        the music stays ducked (never above the new level) until Viola stops.
        """
        level = max(0, min(100, int(level)))
        with self._lock:
            if self._duck_applied and self._original_volume is not None:
                self._original_volume = level
                self._active_duck_level = min(level, self.duck_level)
                return self._active_duck_level
            if self._restore_target is not None and self._fade_thread is not None and self._fade_thread.is_alive():
                self._fade_cancel.set()
                self._restore_target = None
            return level

    def _apply_duck_locked(self, thread_name: str, state: Any = None) -> None:
        """Save the current volume and drop to the duck level (caller holds the lock)."""
        # First applied duck - save current volume and drop
        try:
            if state is None:
                state = self.music_player.state()
            if hasattr(state, "volume"):
                current_volume = state.volume
            elif isinstance(state, dict):
                current_volume = state.get("volume", 50)
            else:
                current_volume = 50
            restoring = self._restore_target is not None and (
                self._fade_thread is not None and self._fade_thread.is_alive()
            )
            # Back-to-back replies duck again while the previous
            # un-duck is still fading up. Reading the live volume then
            # saved a half-faded level (e.g. 26) as the "original" and
            # every later un-duck restored to it: music sank from 80 to
            # ~22-30 over a few replies (1.0.5 laptop test, item 10).
            self._original_volume = self._restore_target if restoring else current_volume
            self._restore_target = None
            # Ducking is attenuation, never amplification.  A user
            # already listening below the configured duck level must
            # stay at that quieter volume during voice activity.
            self._active_duck_level = min(self._original_volume, self.duck_level)

            # Detailed logging for debugging
            player_type = type(self.music_player).__name__
            has_set_volume = hasattr(self.music_player, "set_volume")
            is_playing = self._reported_playing(state)

            logger.info(
                "🔉 DUCK_START: %d → %d (player=%s, has_set_volume=%s, " "is_playing=%s, thread=%s)",
                self._original_volume,
                self._active_duck_level,
                player_type,
                has_set_volume,
                is_playing,
                thread_name,
            )

            # Cancel any ongoing fade. The duck-down thread waits for it to stop,
            # not the wake path: the wake thread returns at once.
            previous = self._fade_thread if self._fade_thread and self._fade_thread.is_alive() else None
            if previous is not None:
                self._fade_cancel.set()

            # Drop straight to the duck level: no fade down. Wake
            # feedback is the chime, and the music has to dip at the
            # same moment. A 300 ms fade down was ~7 volume steps, and
            # each one is a player state change the UI's 200 ms
            # broadcast debounce coalesces, so the final duck level
            # reached the YouTube player only with the next position
            # tick, about 1 s after the chime (1.0.5 build-4 laptop
            # test). The restore still fades up.
            if previous is None:
                self._fade_cancel.clear()
            self._fade_thread = threading.Thread(
                target=self._duck_down,
                args=(self._active_duck_level, previous),
                daemon=True,
                name="audio-duck-down",
            )
            self._fade_thread.start()

            self._duck_applied = True
            # Start timeout safety net
            self._start_timeout_timer()

        except Exception as e:
            logger.warning("Failed to duck audio: %s", e)

    def unduck(self) -> None:
        """
        Un-duck (restore) the audio volume.
        Volume only restored when all duck requests have been un-ducked.
        """
        with self._lock:
            if self._duck_count <= 0:
                logger.warning("Un-duck called without matching duck")
                return

            self._duck_count -= 1

            if self._duck_count == 0:
                # Cancel timeout timer since we're properly undocking
                self._cancel_timeout_timer()
                applied = self._duck_applied
                self._duck_applied = False
                if not applied:
                    self._original_volume = None  # left behind only by a duck that failed half-way
                    logger.debug("🔊 Un-duck: the duck was a no-op (nothing was playing)")
                    return

                # Last duck request ended - restore original volume
                if self._original_volume is not None:
                    logger.info(
                        "🔊 Un-ducking audio: %s → %s",
                        self._active_duck_level,
                        self._original_volume,
                    )

                    # Cancel any ongoing fade
                    if self._fade_thread and self._fade_thread.is_alive():
                        self._fade_cancel.set()
                        self._fade_thread.join(timeout=TIMEOUT_MEDIUM)

                    # Start fade up
                    self._fade_cancel.clear()
                    self._fade_thread = threading.Thread(
                        target=self._fade_to_volume,
                        args=(self._active_duck_level, self._original_volume),
                        daemon=True,
                        name="audio-duck-up",
                    )
                    self._restore_target = self._original_volume
                    self._fade_thread.start()

                    self._original_volume = None
                    self._active_duck_level = self.duck_level
            else:
                logger.debug("🔊 Nested un-duck (remaining: %s)", self._duck_count)

    def _fade_to_volume(self, start_vol: int, end_vol: int) -> None:
        """
        Smoothly fade volume from start_vol to end_vol over fade_duration.
        Can be cancelled by setting _fade_cancel event.
        """
        if start_vol == end_vol:
            logger.debug("Fade skipped - same volume")
            return

        if self._volume_change_is_slow():
            # One volume change on this player is a slow page action (Spotify):
            # seven of them took about 4 s on the build-11 laptop for a fade meant
            # to take 0.3 s. Restore in one step, as the duck goes down in one.
            logger.info("FADE_ONE_STEP: %d → %d (a volume change on this player is slow)", start_vol, end_vol)
            if not self._fade_cancel.is_set():
                self._set_final_volume(end_vol)
            return

        steps = max(5, int(self.fade_duration * 20))  # 20 steps per second
        step_duration = self.fade_duration / steps
        start = float(start_vol)
        end = float(end_vol)
        volume_step = (end - start) / steps
        current_vol = start

        # Log player type information for debugging
        player_type = type(self.music_player).__name__
        inner_player = getattr(self.music_player, "player", None)
        inner_type = type(inner_player).__name__ if inner_player else "None"
        backend = getattr(inner_player, "_backend", None) if inner_player else None
        backend_type = type(backend).__name__ if backend else "None"

        logger.debug(
            "FADE_START: %d → %d (steps=%d, step_duration=%.3fs) " "player=%s, inner=%s, backend=%s",
            start_vol,
            end_vol,
            steps,
            step_duration,
            player_type,
            inner_type,
            backend_type,
        )

        for i in range(steps):
            if self._fade_cancel.is_set():
                logger.debug("Fade cancelled at step %d", i)
                return

            current_vol += volume_step
            try:
                target_vol = round(current_vol)
                self.music_player.set_volume(target_vol)

                # Log every few steps to track progress
                if i == 0 or i == steps - 1 or i % 5 == 0:
                    logger.debug("FADE_STEP: %d/%d → volume=%d", i + 1, steps, target_vol)
            except Exception as e:
                logger.warning("Failed to set volume during fade step %s: %s", i, e)
                break

            # Wait in short slices so a new duck that cancels this fade is not
            # held back for a whole step; a cancel during the last step used to
            # fall through and set the restore level after the duck.
            step_end = time.monotonic() + step_duration
            while (remaining := step_end - time.monotonic()) > 0:
                if self._fade_cancel.is_set():
                    logger.debug("Fade cancelled after step %d", i)
                    return
                time.sleep(min(_FADE_CANCEL_POLL_S, remaining))
            if self._fade_cancel.is_set():
                return

        # Ensure we reach exact target volume
        self._set_final_volume(end_vol)

    def _volume_change_is_slow(self) -> bool:
        """What the player's current backend declares; False when it does not say."""
        try:
            declared = getattr(self.music_player, "volume_change_is_slow", None)
            # Only a real True counts (a stand-in player answers anything).
            return callable(declared) and declared() is True
        except Exception as exc:  # a missing declaration keeps the smooth fade
            logger.debug("Volume speed declaration unavailable: %s", exc)
            return False

    def _duck_down(self, end_vol: int, previous: threading.Thread | None) -> None:
        """Let a restore fade that was still running stop, then set the duck level."""
        if previous is not None:
            previous.join(timeout=TIMEOUT_MEDIUM)
            self._fade_cancel.clear()
        self._set_final_volume(end_vol)

    def _set_final_volume(self, end_vol: int) -> None:
        """Set ``end_vol`` in one step and verify the player took it."""
        try:
            self.music_player.set_volume(end_vol)

            # Verify the volume was actually set
            try:
                state = self.music_player.state()
                actual_vol = (
                    state.volume
                    if hasattr(state, "volume")
                    else state.get("volume") if isinstance(state, dict) else None
                )
                # Check if playback is active
                is_playing = (
                    state.is_playing
                    if hasattr(state, "is_playing")
                    else (state.get("is_playing", False) if isinstance(state, dict) else False)
                )
                if actual_vol is not None and actual_vol != end_vol:
                    # Only warn if playback is active - when not playing, volume state may not update
                    if is_playing:
                        logger.warning(
                            "DUCK_VERIFY_MISMATCH: Requested volume=%d but player reports volume=%d",
                            end_vol,
                            actual_vol,
                        )
                    else:
                        logger.debug(
                            "DUCK_VERIFY_SKIPPED: Volume=%d (player reports %d, but not playing)",
                            end_vol,
                            actual_vol,
                        )
                        logger.info("DUCK_COMPLETE: Volume set to %d (not playing)", end_vol)
                else:
                    logger.info("DUCK_COMPLETE: Volume set to %d (verified)", end_vol)
            except Exception as e:
                logger.debug("Failed to verify final volume: %s", e, exc_info=True)
                logger.info("DUCK_COMPLETE: Volume set to %d (unverified)", end_vol)

        except Exception as e:
            logger.warning("Failed to set final volume: %s", e)

    def keep_alive(self) -> bool:
        """Speech is still going on: re-arm the safety timer of an active duck.

        The safety net is meant for a duck nobody ends (a stuck voice turn),
        not for a long reading: it counts MAX_DUCK_DURATION with no speech
        activity, not since the duck began. A reading of more than 60 s used to
        bring the music back to full volume while she was still reading, and
        the reading's own un-duck then logged "Un-duck called without matching
        duck". Does nothing when no duck is active. Returns True when re-armed.
        """
        with self._lock:
            if self._duck_count <= 0:
                return False
            self._start_timeout_timer(quiet=True)
            return True

    def _start_timeout_timer(self, *, quiet: bool = False) -> None:
        """Start a safety timeout that auto-unducks if ducking persists too long."""
        self._cancel_timeout_timer()
        timer = threading.Timer(self.MAX_DUCK_DURATION, lambda: self._on_timeout(timer))
        timer.daemon = True
        self._timeout_timer = timer
        timer.start()
        if not quiet:
            logger.debug("Duck timeout safety net started (%ss)", self.MAX_DUCK_DURATION)

    def _cancel_timeout_timer(self) -> None:
        """Cancel the safety timeout timer."""
        if self._timeout_timer is not None:
            self._timeout_timer.cancel()
            self._timeout_timer = None

    def _on_timeout(self, timer: threading.Timer | None = None) -> None:
        """Handle ducking timeout - force restore audio."""
        with self._lock:
            if timer is not None and timer is not self._timeout_timer:
                # Re-armed (keep_alive) or cancelled while this one was firing.
                return
            self._timeout_timer = None
            logger.warning(
                "⚠️ Audio ducking timeout (%ss) - forcing audio restore. "
                "This may indicate a bug in voice command processing.",
                self.MAX_DUCK_DURATION,
            )
            # Force reset duck count and restore volume
            if self._duck_count > 0:
                self._duck_count = 0
                self._duck_applied = False
                if self._original_volume is not None:
                    try:
                        self.music_player.set_volume(self._original_volume)
                        logger.info("🔊 Audio force-restored to %s", self._original_volume)
                    except Exception as e:
                        logger.warning("Failed to force-restore volume: %s", e)
                    self._original_volume = None

    def is_ducked(self) -> bool:
        """Check if audio is currently ducked."""
        with self._lock:
            return self._duck_count > 0


class DuckingContext:
    """
    Context manager for automatic audio ducking.

    Usage:
        with DuckingContext(audio_ducker):
            # Audio is ducked here
            transcribe_audio()
        # Audio restored automatically
    """

    def __init__(self, ducker: AudioDucker | None):
        self.ducker = ducker

    def __enter__(self) -> DuckingContext:
        if self.ducker:
            self.ducker.duck()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: Any | None,
    ) -> Literal[False]:
        if self.ducker:
            self.ducker.unduck()
        return False  # Don't suppress exceptions


# Global singleton instance (initialized by backend runtime)
_global_ducker: AudioDucker | None = None


def set_global_ducker(ducker: AudioDucker) -> None:
    """Set the global audio ducker instance."""
    global _global_ducker
    _global_ducker = ducker
    logger.info("Global audio ducker configured")


def user_volume_while_ducked() -> int | None:
    """The user's chosen level while the global ducker holds the music down, else None."""
    ducker = _global_ducker
    return ducker.user_volume() if ducker is not None else None


def user_volume_to_save() -> int | None:
    """The user's level while the player is turned down or on its way back, else None. Never waits."""
    ducker = _global_ducker
    return ducker.user_volume_to_save() if ducker is not None else None


def player_level_for_user_volume(level: int) -> int:
    """Record ``level`` as the user's volume; return what the player should be set to now."""
    ducker = _global_ducker
    return ducker.adopt_user_volume(level) if ducker is not None else level


def get_global_ducker() -> AudioDucker | None:
    """Get the global audio ducker instance."""
    return _global_ducker


def keep_duck_alive() -> None:
    """Speech is still going on: re-arm the global ducker's safety timer. Never raises."""
    try:
        ducker = get_global_ducker()
        keep_alive = getattr(ducker, "keep_alive", None)
        if callable(keep_alive):
            keep_alive()
    except Exception as exc:  # noqa: BLE001, RUF100 - the safety timer must never break speech
        logger.debug("Duck keep-alive failed: %s", exc)


def duck_context() -> DuckingContext:
    """
    Get a ducking context manager using the global ducker.

    Usage:
        with duck_context():
            # Audio is automatically ducked
            do_voice_stuff()
        # Audio automatically restored
    """
    return DuckingContext(_global_ducker)
