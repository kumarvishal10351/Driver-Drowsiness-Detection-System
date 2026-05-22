"""Main entry: CLI, headless monitoring, and GUI launcher."""

from __future__ import annotations

import argparse
import logging
import signal
import sys
import time
from collections import deque
from pathlib import Path
from typing import Deque, Final, Optional

from calibration.calibrator import Calibrator, CalibrationError
from config import (
    ADAPTIVE_FPS_MIN,
    ADAPTIVE_FPS_SAMPLE_FRAMES,
    ADAPTIVE_FPS_TARGET,
    ADAPTIVE_FRAME_SKIP_DIVISOR,
    CAMERA_HEIGHT,
    CAMERA_WIDTH,
    DEFAULT_CAMERA_INDEX,
    DEFAULT_EAR_THRESHOLD,
    DEFAULT_MAR_THRESHOLD,
    DLIB_MODEL_PATH,
    FPS_CALC_BASE,
    GLASSES_EAR_HISTORY_LEN,
    GLASSES_EAR_VARIANCE_THRESHOLD,
    GUI_VIDEO_HEIGHT,
    GUI_VIDEO_WIDTH,
    HEADLESS_QUIT_KEY_CHAR,
    HEADLESS_WAITKEY_DELAY_MS,
    HEADLESS_WINDOW_TITLE,
    LOW_LIGHT_MEAN_THRESHOLD,
    LOW_LIGHT_WARN_INTERVAL_SEC,
    MAIN_EXIT_FAILURE,
    MAIN_EXIT_SUCCESS,
    MAIN_PROGRAM_NAME,
    MULTIPLE_FACE_WARN_INTERVAL_SEC,
    configure_logging,
)

logger: Final[logging.Logger] = logging.getLogger(__name__)


class MonitoringApplication:
    """Headless monitoring loop with adaptive FPS and edge-case handling."""

    def __init__(
        self,
        driver_name: str,
        camera_index: int,
        test_video: Optional[Path],
        ear_threshold: float,
        mar_threshold: float,
        show_window: bool,
    ) -> None:
        """Initialize application state.

        Args:
            driver_name: Driver profile name.
            camera_index: Camera device index.
            test_video: Optional video file path.
            ear_threshold: Initial EAR threshold.
            mar_threshold: Initial MAR threshold.
            show_window: Whether to show OpenCV preview window.
        """
        self._driver_name = driver_name
        self._camera_index = camera_index
        self._test_video = test_video
        self._ear_threshold = ear_threshold
        self._mar_threshold = mar_threshold
        self._show_window = show_window
        self._shutdown = False
        self._frame_skip_counter = 0
        self._loop_durations: Deque[float] = deque(maxlen=ADAPTIVE_FPS_SAMPLE_FRAMES)
        self._ear_history: Deque[float] = deque(maxlen=GLASSES_EAR_HISTORY_LEN)
        self._last_low_light_warn = 0.0
        self._last_multi_face_warn = 0.0
        self._last_glasses_warn = 0.0

        self._detector: Optional[object] = None
        self._event_logger: Optional[object] = None
        self._session_manager: Optional[object] = None
        self._sound_alert: Optional[object] = None
        self._notification: Optional[object] = None
        self._visual_alert: Optional[object] = None
        self._last_state: str = ""

    def request_shutdown(self) -> None:
        """Signal graceful shutdown (Ctrl+C or quit key)."""
        self._shutdown = True
        logger.info("Shutdown requested")

    def run(self) -> int:
        """Run headless monitoring loop.

        Returns:
            Process exit code.
        """
        if not self._validate_model():
            return MAIN_EXIT_FAILURE

        self._load_profile_thresholds()

        try:
            import cv2
            from alerts.notification_alert import NotificationAlert
            from core.drowsiness_detector import DrowsinessDetector
            from logger.event_logger import EventLogger
            from logger.session_manager import SessionManager
            from utils.landmark_detector import LandmarkDetector
        except ImportError as exc:
            logger.error("Required dependency missing: %s", exc)
            return MAIN_EXIT_FAILURE

        capture = self._open_capture(cv2)
        if capture is None:
            logger.error("Camera or test video not available")
            return MAIN_EXIT_FAILURE

        self._detector = DrowsinessDetector(
            ear_threshold=self._ear_threshold,
            mar_threshold=self._mar_threshold,
            frame_size=(GUI_VIDEO_WIDTH, GUI_VIDEO_HEIGHT),
        )
        self._event_logger = EventLogger()
        self._session_manager = SessionManager()
        self._session_manager.start_session(self._driver_name)
        self._notification = NotificationAlert()

        try:
            from alerts.sound_alert import SoundAlert, SoundAlertError

            self._sound_alert = SoundAlert()
            self._sound_alert.initialize()
            if not self._sound_alert.is_available:
                logger.warning("Audio alerts unavailable; continuing without sound")
        except (SoundAlertError, OSError, RuntimeError) as exc:
            logger.warning("Audio alerts disabled: %s", exc)
            self._sound_alert = None

        quit_key = ord(HEADLESS_QUIT_KEY_CHAR)
        last_state = ""

        try:
            with LandmarkDetector() as landmark_detector:
                while not self._shutdown:
                    loop_start = time.perf_counter()

                    if self._should_skip_frame():
                        capture.grab()
                        continue

                    success, frame = capture.read()
                    if not success or frame is None:
                        logger.warning("Frame read failed")
                        continue

                    frame = cv2.resize(frame, (GUI_VIDEO_WIDTH, GUI_VIDEO_HEIGHT))
                    self._check_low_light(frame, cv2)

                    face_count = landmark_detector.face_count(frame)
                    self._check_multiple_faces(face_count)

                    landmarks = landmark_detector.detect_landmarks(frame)
                    result = self._detector.analyze(
                        landmarks,
                        (GUI_VIDEO_WIDTH, GUI_VIDEO_HEIGHT),
                    )

                    if landmarks is not None and result.landmarks_valid:
                        self._check_glasses_hint(result.ear)

                    self._event_logger.log_frame_result(result)
                    self._session_manager.record_frame_result(result)

                    if result.state != last_state:
                        self._trigger_alerts(result.state, result.ear, result.mar)
                        last_state = result.state

                    if self._show_window:
                        annotated = self._get_visual_alert().render(
                            frame, result, landmarks
                        )
                        cv2.imshow(HEADLESS_WINDOW_TITLE, annotated)
                        key = cv2.waitKey(HEADLESS_WAITKEY_DELAY_MS) & 0xFF
                        if key == quit_key:
                            self.request_shutdown()

                    self._record_loop_duration(time.perf_counter() - loop_start)

        except (OSError, RuntimeError, ValueError) as exc:
            logger.exception("Monitoring loop failed: %s", exc)
            self._event_logger.log_error("Monitoring loop failure", exc)
            return MAIN_EXIT_FAILURE
        finally:
            capture.release()
            if self._show_window:
                cv2.destroyAllWindows()
            self._release_resources()

        return MAIN_EXIT_SUCCESS

    def _validate_model(self) -> bool:
        """Verify dlib landmark model exists.

        Returns:
            True if model file is present.
        """
        if DLIB_MODEL_PATH.is_file():
            return True
        logger.error("Landmark model missing: %s — run setup_env.py", DLIB_MODEL_PATH)
        return False

    def _load_profile_thresholds(self) -> None:
        """Load EAR/MAR thresholds from driver profile if available."""
        calibrator = Calibrator()
        try:
            if calibrator.profile_exists(self._driver_name):
                profile = calibrator.load_profile(self._driver_name)
                self._ear_threshold = profile.ear_threshold
                self._mar_threshold = profile.mar_threshold
                logger.info(
                    "Loaded profile %s EAR=%.4f MAR=%.4f",
                    self._driver_name,
                    self._ear_threshold,
                    self._mar_threshold,
                )
        except CalibrationError as exc:
            logger.warning("Could not load profile: %s", exc)

    def _open_capture(self, cv2: object) -> Optional[object]:
        """Open camera or video file.

        Args:
            cv2: OpenCV module.

        Returns:
            VideoCapture or None.
        """
        if self._test_video is not None:
            if not self._test_video.is_file():
                logger.error("Test video not found: %s", self._test_video)
                return None
            capture = cv2.VideoCapture(str(self._test_video))
        else:
            capture = cv2.VideoCapture(self._camera_index)

        if capture is None or not capture.isOpened():
            if capture is not None:
                capture.release()
            return None

        capture.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
        return capture

    def _check_low_light(self, frame: object, cv2: object) -> None:
        """Log warning when frame brightness is low.

        Args:
            frame: BGR frame.
            cv2: OpenCV module.
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        mean_brightness = float(gray.mean())
        now = time.monotonic()
        if mean_brightness < LOW_LIGHT_MEAN_THRESHOLD:
            if now - self._last_low_light_warn >= LOW_LIGHT_WARN_INTERVAL_SEC:
                logger.warning(
                    "Low light detected (mean=%.1f); improve lighting",
                    mean_brightness,
                )
                self._last_low_light_warn = now

    def _check_multiple_faces(self, face_count: int) -> None:
        """Log warning when more than one face is detected.

        Args:
            face_count: Number of detected faces.
        """
        if face_count <= 1:
            return
        now = time.monotonic()
        if now - self._last_multi_face_warn >= MULTIPLE_FACE_WARN_INTERVAL_SEC:
            logger.warning(
                "Multiple faces detected (%d); monitoring largest face only",
                face_count,
            )
            self._last_multi_face_warn = now

    def _check_glasses_hint(self, ear: float) -> None:
        """Log hint when EAR variance suggests glasses or partial occlusion.

        Args:
            ear: Current eye aspect ratio.
        """
        self._ear_history.append(ear)
        if len(self._ear_history) < GLASSES_EAR_HISTORY_LEN:
            return
        mean_ear = sum(self._ear_history) / len(self._ear_history)
        variance = sum((value - mean_ear) ** 2 for value in self._ear_history) / len(
            self._ear_history
        )
        now = time.monotonic()
        if (
            variance > GLASSES_EAR_VARIANCE_THRESHOLD
            and now - self._last_glasses_warn >= LOW_LIGHT_WARN_INTERVAL_SEC
        ):
            logger.warning(
                "Unstable EAR readings (var=%.6f); glasses or occlusion may affect accuracy",
                variance,
            )
            self._last_glasses_warn = now

    def _should_skip_frame(self) -> bool:
        """Skip frames when hardware cannot sustain minimum FPS.

        Returns:
            True if this iteration should skip processing.
        """
        if len(self._loop_durations) < ADAPTIVE_FPS_SAMPLE_FRAMES:
            return False
        avg_duration = sum(self._loop_durations) / len(self._loop_durations)
        max_duration = FPS_CALC_BASE / ADAPTIVE_FPS_MIN
        if avg_duration <= max_duration:
            self._frame_skip_counter = 0
            return False
        self._frame_skip_counter += 1
        return self._frame_skip_counter % ADAPTIVE_FRAME_SKIP_DIVISOR != 0

    def _record_loop_duration(self, duration_sec: float) -> None:
        """Track loop timing for adaptive FPS.

        Args:
            duration_sec: Last loop duration in seconds.
        """
        self._loop_durations.append(duration_sec)
        if len(self._loop_durations) >= ADAPTIVE_FPS_SAMPLE_FRAMES:
            avg_duration = sum(self._loop_durations) / len(self._loop_durations)
            fps = FPS_CALC_BASE / avg_duration if avg_duration > 0 else 0.0
            if fps < ADAPTIVE_FPS_TARGET:
                logger.debug(
                    "Adaptive FPS: %.1f (target %.1f)",
                    fps,
                    ADAPTIVE_FPS_TARGET,
                )

    def _trigger_alerts(self, state: str, ear: float, mar: float) -> None:
        """Fire sound and email alerts on state change.

        Args:
            state: New drowsiness state.
            ear: Current EAR.
            mar: Current MAR.
        """
        if self._sound_alert is not None:
            self._sound_alert.trigger_for_state(state)
        if self._notification is not None:
            self._notification.notify_for_state(
                state, ear, mar, self._driver_name
            )

    def _get_visual_alert(self) -> object:
        """Lazy-load visual alert renderer.

        Returns:
            VisualAlert instance.
        """
        if self._visual_alert is None:
            from alerts.visual_alert import VisualAlert

            self._visual_alert = VisualAlert()
        return self._visual_alert

    def _release_resources(self) -> None:
        """Close session, logs, and alerts."""
        if self._session_manager is not None and self._session_manager.is_active:
            path = self._session_manager.end_session()
            if path is not None:
                logger.info("Session saved: %s", path)
        if self._event_logger is not None:
            self._event_logger.close()
        if self._sound_alert is not None:
            self._sound_alert.close()
        if self._notification is not None:
            self._notification.close()


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    """Parse command-line arguments.

    Args:
        argv: Argument list; uses sys.argv if None.

    Returns:
        Parsed namespace.
    """
    parser = argparse.ArgumentParser(description=MAIN_PROGRAM_NAME)
    parser.add_argument(
        "--driver",
        type=str,
        default="default",
        help="Driver profile name for calibration and logs",
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=DEFAULT_CAMERA_INDEX,
        help="Camera device index",
    )
    parser.add_argument(
        "--no-gui",
        action="store_true",
        help="Run without Tkinter GUI (console logging; optional OpenCV if display available)",
    )
    parser.add_argument(
        "--test-video",
        type=Path,
        default=None,
        help="Path to test video file instead of webcam",
    )
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    """Application entry point.

    Args:
        argv: Optional CLI argument list.

    Returns:
        Exit code.
    """
    configure_logging()
    args = parse_args(argv)
    logger.info("Starting %s driver=%s", MAIN_PROGRAM_NAME, args.driver)

    app: Optional[MonitoringApplication] = None

    def _signal_handler(_signum: int, _frame: object) -> None:
        if app is not None:
            app.request_shutdown()
        else:
            sys.exit(MAIN_EXIT_SUCCESS)

    signal.signal(signal.SIGINT, _signal_handler)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _signal_handler)

    if args.no_gui:
        app = MonitoringApplication(
            driver_name=args.driver,
            camera_index=args.camera,
            test_video=args.test_video,
            ear_threshold=DEFAULT_EAR_THRESHOLD,
            mar_threshold=DEFAULT_MAR_THRESHOLD,
            show_window=False,
        )
        return app.run()

    try:
        from gui.dashboard import Dashboard
    except ImportError as exc:
        logger.error("GUI dependencies missing: %s", exc)
        return MAIN_EXIT_FAILURE

    dashboard = Dashboard(
        driver_name=args.driver,
        camera_index=args.camera,
        test_video=args.test_video,
    )
    try:
        dashboard.run()
    except KeyboardInterrupt:
        logger.info("Interrupted by user")
    return MAIN_EXIT_SUCCESS


if __name__ == "__main__":
    sys.exit(main())
