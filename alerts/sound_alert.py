"""Non-blocking pygame sound alerts with cooldown and two severity levels."""

from __future__ import annotations

import logging
import threading
import time
from pathlib import Path
from types import TracebackType
from typing import Final, Optional, Type

from config import (
    ALERT_SOUND_PATH,
    SOUND_ALERT_ALERT_BEEPS,
    SOUND_ALERT_BEEP_GAP_SEC,
    SOUND_ALERT_COOLDOWN_SEC,
    SOUND_ALERT_LEVEL_ALERT,
    SOUND_ALERT_LEVEL_WARNING,
    SOUND_ALERT_VOLUME,
    SOUND_ALERT_WARNING_BEEPS,
    SOUND_ALERT_WARNING_VOLUME,
    SOUND_MIXER_BUFFER,
    SOUND_MIXER_CHANNELS,
    SOUND_MIXER_FREQUENCY,
    SOUND_MIXER_SAMPLE_SIZE,
    STATE_ALERT,
    STATE_WARNING,
)

logger: Final[logging.Logger] = logging.getLogger(__name__)


class SoundAlertError(Exception):
    """Raised when the sound alert system cannot initialize."""


class SoundAlert:
    """Play alert sounds on a background thread with per-level cooldown."""

    def __init__(self, sound_path: Optional[Path] = None) -> None:
        """Initialize sound alert handler.

        Args:
            sound_path: Path to alert WAV file; uses config default if None.
        """
        self._sound_path = sound_path or ALERT_SOUND_PATH
        self._available = False
        self._mixer = None
        self._sound = None
        self._lock = threading.Lock()
        self._last_play_time: dict[int, float] = {
            SOUND_ALERT_LEVEL_WARNING: 0.0,
            SOUND_ALERT_LEVEL_ALERT: 0.0,
        }
        self._shutdown = threading.Event()

    def __enter__(self) -> "SoundAlert":
        """Initialize pygame mixer.

        Returns:
            Self reference.

        Raises:
            SoundAlertError: If pygame init fails.
        """
        self.initialize()
        return self

    def __exit__(
        self,
        exc_type: Optional[Type[BaseException]],
        exc_val: Optional[BaseException],
        exc_tb: Optional[TracebackType],
    ) -> None:
        """Shutdown mixer and worker thread."""
        self.close()

    def initialize(self) -> None:
        """Load pygame mixer and sound file if available.

        Raises:
            SoundAlertError: On fatal initialization failure.
        """
        if self._available:
            return
        try:
            import pygame
        except ImportError as exc:
            logger.warning("pygame not installed; sound alerts disabled: %s", exc)
            return

        if not self._sound_path.is_file():
            logger.warning("Alert sound missing: %s", self._sound_path)
            return

        try:
            if not pygame.mixer.get_init():
                pygame.mixer.init(
                    frequency=SOUND_MIXER_FREQUENCY,
                    size=SOUND_MIXER_SAMPLE_SIZE,
                    channels=SOUND_MIXER_CHANNELS,
                    buffer=SOUND_MIXER_BUFFER,
                )
            self._sound = pygame.mixer.Sound(str(self._sound_path))
            self._mixer = pygame.mixer
            self._available = True
            logger.info("Sound alert initialized: %s", self._sound_path)
        except pygame.error as exc:
            raise SoundAlertError(f"pygame mixer init failed: {exc}") from exc

    def close(self) -> None:
        """Stop worker and release pygame resources."""
        self._shutdown.set()

        if self._mixer is not None:
            try:
                if self._mixer.get_init():
                    self._mixer.quit()
            except (RuntimeError, OSError, AttributeError) as exc:
                logger.debug("mixer quit: %s", exc)
        self._available = False
        self._sound = None
        self._mixer = None
        logger.debug("Sound alert closed")

    @property
    def is_available(self) -> bool:
        """Return True if sound playback is available."""
        return self._available

    def trigger_for_state(self, state: str) -> None:
        """Play sound matching drowsiness state.

        Args:
            state: AWAKE, WARNING, or ALERT.
        """
        if state == STATE_ALERT:
            self.play(SOUND_ALERT_LEVEL_ALERT)
        elif state == STATE_WARNING:
            self.play(SOUND_ALERT_LEVEL_WARNING)

    def play(self, level: int) -> None:
        """Queue a non-blocking alert sound if cooldown allows.

        Args:
            level: SOUND_ALERT_LEVEL_WARNING or SOUND_ALERT_LEVEL_ALERT.
        """
        if not self._available or self._sound is None:
            return
        if level not in (
            SOUND_ALERT_LEVEL_WARNING,
            SOUND_ALERT_LEVEL_ALERT,
        ):
            logger.warning("Unknown sound alert level: %d", level)
            return

        now = time.monotonic()
        with self._lock:
            elapsed = now - self._last_play_time.get(level, 0.0)
            if elapsed < SOUND_ALERT_COOLDOWN_SEC:
                logger.debug("Sound cooldown active for level %d", level)
                return
            self._last_play_time[level] = now

        thread = threading.Thread(
            target=self._play_level,
            args=(level,),
            name=f"sound-alert-{level}",
            daemon=True,
        )
        thread.start()

    def _play_level(self, level: int) -> None:
        """Play beeps for the given level on the current thread.

        Args:
            level: Alert level constant.
        """
        if self._sound is None:
            return
        beeps = (
            SOUND_ALERT_ALERT_BEEPS
            if level == SOUND_ALERT_LEVEL_ALERT
            else SOUND_ALERT_WARNING_BEEPS
        )
        volume = (
            SOUND_ALERT_VOLUME
            if level == SOUND_ALERT_LEVEL_ALERT
            else SOUND_ALERT_WARNING_VOLUME
        )
        try:
            self._sound.set_volume(volume)
            for index in range(beeps):
                if self._shutdown.is_set():
                    break
                self._sound.play()
                if self._mixer is not None:
                    while self._mixer.get_busy():
                        time.sleep(SOUND_ALERT_BEEP_GAP_SEC)
                if index < beeps - 1:
                    time.sleep(SOUND_ALERT_BEEP_GAP_SEC)
        except (RuntimeError, OSError) as exc:
            logger.error("Sound playback failed: %s", exc)
