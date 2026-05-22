"""Driver-specific EAR baseline calibration and profile persistence."""

from __future__ import annotations

import json
import logging
import re
import threading
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from types import TracebackType
from typing import TYPE_CHECKING, Final, List, Optional, Type

if TYPE_CHECKING:
    from utils.landmark_detector import LandmarkDetector

import numpy as np

from config import (
    CALIBRATION_DRIVER_NAME_MAX_LENGTH,
    CALIBRATION_DURATION_SEC,
    CALIBRATION_FILENAME_SAFE_REPLACEMENT,
    CALIBRATION_JSON_INDENT,
    CALIBRATION_MIN_SAMPLES,
    CALIBRATION_PROFILE_SUFFIX,
    CALIBRATION_PROFILE_VERSION,
    CALIBRATION_READ_FAIL_DELAY_SEC,
    CALIBRATION_THRESHOLD_FACTOR,
    DEFAULT_MAR_THRESHOLD,
    PROFILES_DIR,
)
from utils.ear_calculator import InvalidLandmarksError, compute_ear
logger: Final[logging.Logger] = logging.getLogger(__name__)


class CalibrationError(Exception):
    """Raised when calibration cannot complete or profile I/O fails."""


@dataclass(frozen=True)
class DriverProfile:
    """Persisted driver calibration data."""

    driver_name: str
    baseline_ear: float
    ear_threshold: float
    mar_threshold: float
    calibrated_at: str
    sample_count: int
    profile_version: str = CALIBRATION_PROFILE_VERSION


@dataclass(frozen=True)
class CalibrationProgress:
    """Progress snapshot during an active calibration capture."""

    elapsed_sec: float
    target_sec: float
    sample_count: int
    min_samples: int
    is_complete: bool
    baseline_ear: Optional[float] = None


class Calibrator:
    """Capture open-eye frames, compute baseline EAR, and save driver profiles."""

    def __init__(self, profiles_dir: Optional[Path] = None) -> None:
        """Initialize calibrator.

        Args:
            profiles_dir: Directory for JSON driver profiles.
        """
        self._profiles_dir = profiles_dir or PROFILES_DIR
        self._profiles_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._ear_samples: List[float] = []
        self._started_at: Optional[float] = None

    def __enter__(self) -> "Calibrator":
        """Enter context manager.

        Returns:
            Self reference.
        """
        return self

    def __exit__(
        self,
        exc_type: Optional[Type[BaseException]],
        exc_val: Optional[BaseException],
        exc_tb: Optional[TracebackType],
    ) -> None:
        """Reset in-progress calibration on exit."""
        self.reset()

    def reset(self) -> None:
        """Clear collected samples and timer."""
        with self._lock:
            self._ear_samples = []
            self._started_at = None
        logger.debug("Calibration reset")

    @property
    def sample_count(self) -> int:
        """Number of EAR samples collected in the current run."""
        with self._lock:
            return len(self._ear_samples)

    def start(self) -> None:
        """Begin a new calibration capture window."""
        with self._lock:
            self._ear_samples = []
            self._started_at = time.monotonic()
        logger.info("Calibration started (%.1fs window)", CALIBRATION_DURATION_SEC)

    def add_ear_sample(self, ear: float) -> CalibrationProgress:
        """Record one EAR measurement.

        Args:
            ear: Eye aspect ratio for the current frame.

        Returns:
            CalibrationProgress for UI or control flow.
        """
        with self._lock:
            if self._started_at is None:
                self._started_at = time.monotonic()
            self._ear_samples.append(ear)
            return self._build_progress_locked()

    def add_frame(
        self,
        frame: np.ndarray,
        landmark_detector: "LandmarkDetector",
    ) -> CalibrationProgress:
        """Detect landmarks and append EAR sample from one frame.

        Args:
            frame: BGR video frame.
            landmark_detector: Initialized landmark detector.

        Returns:
            CalibrationProgress snapshot.
        """
        landmarks = landmark_detector.detect_landmarks(frame)
        if landmarks is None:
            return self.get_progress()
        try:
            ear = compute_ear(landmarks)
        except (InvalidLandmarksError, ValueError) as exc:
            logger.debug("Skipping frame for calibration: %s", exc)
            return self.get_progress()
        return self.add_ear_sample(ear)

    def get_progress(self) -> CalibrationProgress:
        """Return current calibration progress.

        Returns:
            CalibrationProgress instance.
        """
        with self._lock:
            return self._build_progress_locked()

    def is_capture_complete(self) -> bool:
        """Return True if capture duration elapsed.

        Returns:
            True when elapsed time >= configured duration.
        """
        with self._lock:
            if self._started_at is None:
                return False
            elapsed = time.monotonic() - self._started_at
            return elapsed >= CALIBRATION_DURATION_SEC

    def run_calibration(
        self,
        capture: object,
        landmark_detector: "LandmarkDetector",
        driver_name: str,
    ) -> DriverProfile:
        """Capture frames from a video source for the full calibration window.

        Args:
            capture: OpenCV VideoCapture or compatible object with read().
            landmark_detector: Landmark detector instance.
            driver_name: Driver name for the profile.

        Returns:
            Completed DriverProfile.

        Raises:
            CalibrationError: On insufficient samples or capture failure.
        """
        self.start()
        frames_read = 0
        while not self.is_capture_complete():
            try:
                success, frame = capture.read()
            except AttributeError as exc:
                raise CalibrationError(f"Capture read failed: {exc}") from exc
            if not success or frame is None:
                logger.warning("Calibration frame read failed")
                time.sleep(CALIBRATION_READ_FAIL_DELAY_SEC)
                continue
            frames_read += 1
            self.add_frame(frame, landmark_detector)

        if self.sample_count < CALIBRATION_MIN_SAMPLES:
            raise CalibrationError(
                f"Insufficient calibration samples: {self.sample_count} "
                f"(minimum {CALIBRATION_MIN_SAMPLES})"
            )
        logger.info("Calibration captured %d samples from %d frames", self.sample_count, frames_read)
        return self.finalize(driver_name)

    def finalize(self, driver_name: str) -> DriverProfile:
        """Build profile from collected samples.

        Args:
            driver_name: Driver identifier.

        Returns:
            DriverProfile ready to save.

        Raises:
            CalibrationError: If too few samples were collected.
        """
        with self._lock:
            samples = list(self._ear_samples)
        if len(samples) < CALIBRATION_MIN_SAMPLES:
            raise CalibrationError(
                f"Need at least {CALIBRATION_MIN_SAMPLES} samples, got {len(samples)}"
            )
        return self.compute_profile(driver_name, samples)

    def compute_profile(
        self,
        driver_name: str,
        ear_samples: List[float],
    ) -> DriverProfile:
        """Compute driver profile from EAR sample list.

        Args:
            driver_name: Driver identifier.
            ear_samples: EAR values from open-eye frames.

        Returns:
            DriverProfile with threshold = baseline * CALIBRATION_THRESHOLD_FACTOR.

        Raises:
            CalibrationError: If samples are empty or invalid.
        """
        if not ear_samples:
            raise CalibrationError("No EAR samples provided")
        baseline = float(sum(ear_samples) / len(ear_samples))
        threshold = baseline * CALIBRATION_THRESHOLD_FACTOR
        safe_name = self.sanitize_driver_name(driver_name)
        return DriverProfile(
            driver_name=safe_name,
            baseline_ear=baseline,
            ear_threshold=threshold,
            mar_threshold=DEFAULT_MAR_THRESHOLD,
            calibrated_at=datetime.now().isoformat(),
            sample_count=len(ear_samples),
        )

    def save_profile(self, profile: DriverProfile) -> Path:
        """Save driver profile to JSON.

        Args:
            profile: Profile to persist.

        Returns:
            Path to written file.
        """
        path = self.profile_path(profile.driver_name)
        with path.open("w", encoding="utf-8") as handle:
            json.dump(asdict(profile), handle, indent=CALIBRATION_JSON_INDENT)
        logger.info("Profile saved: %s", path)
        return path

    def load_profile(self, driver_name: str) -> DriverProfile:
        """Load driver profile from JSON.

        Args:
            driver_name: Driver identifier.

        Returns:
            Parsed DriverProfile.

        Raises:
            CalibrationError: If profile is missing or invalid.
        """
        path = self.profile_path(driver_name)
        if not path.is_file():
            raise CalibrationError(f"Profile not found: {path}")
        try:
            with path.open(encoding="utf-8") as handle:
                data = json.load(handle)
            return DriverProfile(**data)
        except (json.JSONDecodeError, TypeError, ValueError) as exc:
            raise CalibrationError(f"Invalid profile file: {path}") from exc

    def profile_exists(self, driver_name: str) -> bool:
        """Check whether a profile file exists.

        Args:
            driver_name: Driver identifier.

        Returns:
            True if profile JSON exists.
        """
        return self.profile_path(driver_name).is_file()

    def profile_path(self, driver_name: str) -> Path:
        """Resolve JSON path for a driver.

        Args:
            driver_name: Driver identifier.

        Returns:
            Path to profile file.
        """
        safe_name = self.sanitize_driver_name(driver_name)
        return self._profiles_dir / f"{safe_name}{CALIBRATION_PROFILE_SUFFIX}"

    def list_profiles(self) -> List[Path]:
        """List all saved profile files (newest first).

        Returns:
            Sorted profile paths.
        """
        return sorted(
            self._profiles_dir.glob(f"*{CALIBRATION_PROFILE_SUFFIX}"),
            key=lambda item: item.stat().st_mtime,
            reverse=True,
        )

    @staticmethod
    def sanitize_driver_name(driver_name: str) -> str:
        """Sanitize driver name for safe filesystem use.

        Args:
            driver_name: Raw driver name.

        Returns:
            Sanitized name.

        Raises:
            CalibrationError: If name is empty after sanitization.
        """
        trimmed = driver_name.strip()[:CALIBRATION_DRIVER_NAME_MAX_LENGTH]
        safe = re.sub(
            r"[^\w\-]",
            CALIBRATION_FILENAME_SAFE_REPLACEMENT,
            trimmed,
        )
        if not safe:
            raise CalibrationError("Driver name is empty or invalid")
        return safe

    def _build_progress_locked(self) -> CalibrationProgress:
        """Build progress object (caller must hold lock).

        Returns:
            CalibrationProgress snapshot.
        """
        started = self._started_at or time.monotonic()
        elapsed = time.monotonic() - started
        count = len(self._ear_samples)
        complete = elapsed >= CALIBRATION_DURATION_SEC
        baseline: Optional[float] = None
        if count >= CALIBRATION_MIN_SAMPLES:
            baseline = float(sum(self._ear_samples) / count)
        return CalibrationProgress(
            elapsed_sec=elapsed,
            target_sec=CALIBRATION_DURATION_SEC,
            sample_count=count,
            min_samples=CALIBRATION_MIN_SAMPLES,
            is_complete=complete,
            baseline_ear=baseline,
        )
