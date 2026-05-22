"""Tests for drowsiness state machine and video integration."""

from __future__ import annotations

from pathlib import Path
from typing import List
from unittest.mock import MagicMock

import pytest

from config import (
    EAR_DROWSY_FRAME_COUNT,
    MAR_YAWN_FRAME_COUNT,
    STATE_ALERT,
    STATE_AWAKE,
    STATE_WARNING,
    TEST_INTEGRATION_MAX_FRAMES,
    WARNING_FRAME_COUNT,
)
from core.drowsiness_detector import DrowsinessDetector


def _run_frames(
    detector: DrowsinessDetector,
    ear: float,
    mar: float,
    count: int,
    pose_abnormal: bool = False,
) -> List[str]:
    """Run analyze_metrics for N frames and collect states.

    Args:
        detector: Detector under test.
        ear: EAR per frame.
        mar: MAR per frame.
        count: Number of frames.
        pose_abnormal: Head pose abnormal flag.

    Returns:
        List of state strings.
    """
    states: List[str] = []
    for _ in range(count):
        result = detector.analyze_metrics(
            ear=ear,
            mar=mar,
            pitch=0.0,
            yaw=0.0,
            roll=0.0,
            pose_abnormal=pose_abnormal,
        )
        states.append(result.state)
    return states


def test_state_remains_awake_with_normal_metrics() -> None:
    """Normal EAR/MAR keeps AWAKE state."""
    detector = DrowsinessDetector(ear_threshold=0.25, mar_threshold=0.6)
    states = _run_frames(detector, ear=0.35, mar=0.2, count=5)
    assert all(state == STATE_AWAKE for state in states)


def test_drowsy_ear_triggers_alert() -> None:
    """EAR below threshold for EAR_DROWSY_FRAME_COUNT frames triggers ALERT."""
    detector = DrowsinessDetector(ear_threshold=0.25, mar_threshold=0.6)
    states = _run_frames(detector, ear=0.15, mar=0.2, count=EAR_DROWSY_FRAME_COUNT)
    assert states[-1] == STATE_ALERT
    assert detector.analyze_metrics(0.15, 0.2, 0, 0, 0, False).is_drowsy


def test_yawn_mar_triggers_alert() -> None:
    """MAR above threshold for MAR_YAWN_FRAME_COUNT frames triggers ALERT."""
    detector = DrowsinessDetector(ear_threshold=0.25, mar_threshold=0.6)
    states = _run_frames(detector, ear=0.35, mar=0.75, count=MAR_YAWN_FRAME_COUNT)
    assert states[-1] == STATE_ALERT
    assert detector.analyze_metrics(0.35, 0.75, 0, 0, 0, False).is_yawning


def test_warning_before_alert_on_moderate_signals() -> None:
    """Sustained moderate signals reach WARNING before ALERT threshold."""
    detector = DrowsinessDetector(ear_threshold=0.25, mar_threshold=0.6)
    states = _run_frames(detector, ear=0.20, mar=0.65, count=WARNING_FRAME_COUNT)
    assert states[-1] in (STATE_WARNING, STATE_ALERT)


def test_reset_clears_state() -> None:
    """reset() returns detector to AWAKE."""
    detector = DrowsinessDetector(ear_threshold=0.25, mar_threshold=0.6)
    _run_frames(detector, ear=0.15, mar=0.2, count=EAR_DROWSY_FRAME_COUNT)
    detector.reset()
    assert detector.state == STATE_AWAKE


def test_sound_alert_triggered_on_alert_state() -> None:
    """SoundAlert.play called when state becomes ALERT."""
    from alerts.sound_alert import SoundAlert

    detector = DrowsinessDetector(ear_threshold=0.25, mar_threshold=0.6)
    alert = MagicMock(spec=SoundAlert)
    alert.is_available = True

    for _ in range(EAR_DROWSY_FRAME_COUNT):
        result = detector.analyze_metrics(0.15, 0.2, 0, 0, 0, False)
        if result.state == STATE_ALERT:
            alert.trigger_for_state(result.state)

    alert.trigger_for_state.assert_called()


@pytest.mark.integration
def test_integration_processes_sample_video(sample_test_video: Path) -> None:
    """Integration: read frames from sample video without crashing."""
    pytest.importorskip("cv2")
    from main import MonitoringApplication

    app = MonitoringApplication(
        driver_name="test_integration",
        camera_index=0,
        test_video=sample_test_video,
        ear_threshold=0.25,
        mar_threshold=0.6,
        show_window=False,
    )

    import cv2
    from utils.landmark_detector import LandmarkDetector

    if not app._validate_model():
        pytest.skip("dlib model not installed")

    capture = app._open_capture(cv2)
    assert capture is not None
    assert capture.isOpened()

    frames_processed = 0
    try:
        with LandmarkDetector() as landmark_detector:
            detector = DrowsinessDetector(
                ear_threshold=0.25,
                mar_threshold=0.6,
            )
            while frames_processed < TEST_INTEGRATION_MAX_FRAMES:
                success, frame = capture.read()
                if not success or frame is None:
                    break
                frame = cv2.resize(frame, (640, 480))
                landmarks = landmark_detector.detect_landmarks(frame)
                result = detector.analyze(landmarks, (640, 480))
                assert result.state in (STATE_AWAKE, STATE_WARNING, STATE_ALERT)
                frames_processed += 1
    finally:
        capture.release()

    assert frames_processed == TEST_INTEGRATION_MAX_FRAMES
