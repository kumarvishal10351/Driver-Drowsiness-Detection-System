"""Unified drowsiness scoring and AWAKE / WARNING / ALERT state machine."""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from typing import Final, Optional, Tuple

import numpy as np

from config import (
    ALERT_FRAME_COUNT,
    CONFIDENCE_INVALID_LANDMARKS,
    DEFAULT_EAR_THRESHOLD,
    DEFAULT_MAR_THRESHOLD,
    DROWSINESS_SCORE_ALERT,
    DROWSINESS_SCORE_WARNING,
    EAR_DROWSY_FRAME_COUNT,
    EAR_SCORE_EPSILON,
    HEAD_POSE_ABNORMAL_FRAME_COUNT,
    HEAD_POSE_PITCH_THRESHOLD,
    HEAD_POSE_ROLL_THRESHOLD,
    HEAD_POSE_YAW_THRESHOLD,
    MAR_SCORE_EPSILON,
    MAR_SCORE_RANGE_MAX,
    MAR_YAWN_FRAME_COUNT,
    POSE_SCORE_COMPONENT_COUNT,
    SCORE_CLAMP_MAX,
    SCORE_CLAMP_MIN,
    STATE_ALERT,
    STATE_AWAKE,
    STATE_WARNING,
    WARNING_FRAME_COUNT,
    WEIGHT_EAR,
    WEIGHT_HEAD_POSE,
    WEIGHT_MAR,
)
from utils.ear_calculator import InvalidLandmarksError, compute_ear
from utils.mar_calculator import compute_mar

logger: Final[logging.Logger] = logging.getLogger(__name__)


@dataclass(frozen=True)
class FrameAnalysisResult:
    """Per-frame drowsiness analysis output."""

    state: str
    confidence: float
    ear: float
    mar: float
    pitch: float
    yaw: float
    roll: float
    drowsiness_score: float
    is_drowsy: bool
    is_yawning: bool
    pose_abnormal: bool
    landmarks_valid: bool


class DrowsinessDetector:
    """Combines EAR, MAR, and head pose into a state machine-driven alert level."""

    def __init__(
        self,
        ear_threshold: float = DEFAULT_EAR_THRESHOLD,
        mar_threshold: float = DEFAULT_MAR_THRESHOLD,
        frame_size: Optional[Tuple[int, int]] = None,
    ) -> None:
        """Initialize detector with thresholds and optional frame dimensions.

        Args:
            ear_threshold: EAR below this value counts toward drowsiness.
            mar_threshold: MAR above this value counts toward yawning.
            frame_size: Optional (width, height) for head pose estimation.
        """
        self._ear_threshold = ear_threshold
        self._mar_threshold = mar_threshold
        self._frame_size = frame_size
        self._pose_estimator: Optional[object] = None

        self._state: str = STATE_AWAKE
        self._ear_low_frames: int = 0
        self._mar_high_frames: int = 0
        self._pose_abnormal_frames: int = 0
        self._warning_streak: int = 0
        self._alert_streak: int = 0
        self._lock = threading.Lock()

    def set_thresholds(self, ear_threshold: float, mar_threshold: float) -> None:
        """Update EAR and MAR thresholds at runtime (thread-safe).

        Args:
            ear_threshold: New EAR threshold.
            mar_threshold: New MAR threshold.
        """
        with self._lock:
            self._ear_threshold = ear_threshold
            self._mar_threshold = mar_threshold
            logger.info(
                "Thresholds updated: EAR=%.4f MAR=%.4f",
                ear_threshold,
                mar_threshold,
            )

    def reset(self) -> None:
        """Reset state machine and frame counters."""
        with self._lock:
            self._state = STATE_AWAKE
            self._ear_low_frames = 0
            self._mar_high_frames = 0
            self._pose_abnormal_frames = 0
            self._warning_streak = 0
            self._alert_streak = 0
            logger.debug("Drowsiness detector reset")

    @property
    def state(self) -> str:
        """Current state (thread-safe read).

        Returns:
            AWAKE, WARNING, or ALERT.
        """
        with self._lock:
            return self._state

    @property
    def ear_threshold(self) -> float:
        """Current EAR threshold."""
        with self._lock:
            return self._ear_threshold

    @property
    def mar_threshold(self) -> float:
        """Current MAR threshold."""
        with self._lock:
            return self._mar_threshold

    def analyze(
        self,
        landmarks: Optional[np.ndarray],
        frame_size: Optional[Tuple[int, int]] = None,
    ) -> FrameAnalysisResult:
        """Run full analysis for one frame.

        Args:
            landmarks: (68, 2) landmark array or None if no face.
            frame_size: Optional (width, height) for head pose.

        Returns:
            FrameAnalysisResult with state, confidence, and metrics.
        """
        if landmarks is None:
            return self._analyze_invalid()

        try:
            ear = compute_ear(landmarks)
            mar = compute_mar(landmarks)
            pose = self._get_pose_estimator().estimate(landmarks, frame_size)
        except (InvalidLandmarksError, ValueError) as exc:
            logger.warning("Analysis skipped: %s", exc)
            return self._analyze_invalid()

        return self._analyze_metrics(ear, mar, pose)

    def analyze_metrics(
        self,
        ear: float,
        mar: float,
        pitch: float,
        yaw: float,
        roll: float,
        pose_abnormal: bool,
        pose_success: bool = True,
    ) -> FrameAnalysisResult:
        """Analyze from precomputed metrics (e.g. tests).

        Args:
            ear: Eye aspect ratio.
            mar: Mouth aspect ratio.
            pitch: Head pitch in degrees.
            yaw: Head yaw in degrees.
            roll: Head roll in degrees.
            pose_abnormal: Whether pose exceeds thresholds.
            pose_success: Whether pose estimation succeeded.

        Returns:
            FrameAnalysisResult.
        """
        return self._analyze_metrics_from_values(
            ear=ear,
            mar=mar,
            pitch=pitch,
            yaw=yaw,
            roll=roll,
            pose_abnormal=pose_abnormal,
            pose_success=pose_success,
        )

    def _analyze_invalid(self) -> FrameAnalysisResult:
        """Handle missing or invalid landmarks.

        Returns:
            FrameAnalysisResult in AWAKE state with zero confidence.
        """
        with self._lock:
            self._decay_counters_on_miss()
            self._state = STATE_AWAKE
            self._warning_streak = 0
            self._alert_streak = 0

        return FrameAnalysisResult(
            state=STATE_AWAKE,
            confidence=CONFIDENCE_INVALID_LANDMARKS,
            ear=0.0,
            mar=0.0,
            pitch=0.0,
            yaw=0.0,
            roll=0.0,
            drowsiness_score=SCORE_CLAMP_MIN,
            is_drowsy=False,
            is_yawning=False,
            pose_abnormal=False,
            landmarks_valid=False,
        )

    def _get_pose_estimator(self) -> object:
        """Lazy-load head pose estimator (requires OpenCV).

        Returns:
            HeadPoseEstimator instance.
        """
        if self._pose_estimator is None:
            from utils.head_pose_estimator import HeadPoseEstimator

            if self._frame_size is not None:
                self._pose_estimator = HeadPoseEstimator(
                    frame_width=int(self._frame_size[0]),
                    frame_height=int(self._frame_size[1]),
                )
            else:
                self._pose_estimator = HeadPoseEstimator()
        return self._pose_estimator

    def _analyze_metrics(
        self,
        ear: float,
        mar: float,
        pose: object,
    ) -> FrameAnalysisResult:
        """Update counters and state from valid metrics.

        Args:
            ear: Eye aspect ratio.
            mar: Mouth aspect ratio.
            pose: HeadPoseResult instance.

        Returns:
            FrameAnalysisResult.
        """
        return self._analyze_metrics_from_values(
            ear=ear,
            mar=mar,
            pitch=float(pose.pitch),
            yaw=float(pose.yaw),
            roll=float(pose.roll),
            pose_abnormal=bool(pose.abnormal),
            pose_success=bool(pose.success),
        )

    def _analyze_metrics_from_values(
        self,
        ear: float,
        mar: float,
        pitch: float,
        yaw: float,
        roll: float,
        pose_abnormal: bool,
        pose_success: bool,
    ) -> FrameAnalysisResult:
        """Update counters and state from scalar metrics.

        Args:
            ear: Eye aspect ratio.
            mar: Mouth aspect ratio.
            pitch: Head pitch in degrees.
            yaw: Head yaw in degrees.
            roll: Head roll in degrees.
            pose_abnormal: Whether pose exceeds thresholds.
            pose_success: Whether pose estimation succeeded.

        Returns:
            FrameAnalysisResult.
        """
        with self._lock:
            ear_threshold = self._ear_threshold
            mar_threshold = self._mar_threshold

        ear_low = ear < ear_threshold
        mar_high = mar > mar_threshold
        pose_flag = pose_abnormal and pose_success

        score = self._compute_drowsiness_score(
            ear=ear,
            mar=mar,
            pitch=pitch,
            yaw=yaw,
            roll=roll,
            pose_abnormal=pose_flag,
            pose_success=pose_success,
            ear_threshold=ear_threshold,
            mar_threshold=mar_threshold,
        )
        confidence = self._compute_confidence(score, ear_low, mar_high, pose_flag)

        with self._lock:
            self._update_signal_counters(ear_low, mar_high, pose_flag)
            is_drowsy = self._ear_low_frames >= EAR_DROWSY_FRAME_COUNT
            is_yawning = self._mar_high_frames >= MAR_YAWN_FRAME_COUNT
            self._update_state_machine(score, is_drowsy, is_yawning, pose_flag)
            state = self._state

        return FrameAnalysisResult(
            state=state,
            confidence=confidence,
            ear=ear,
            mar=mar,
            pitch=pitch,
            yaw=yaw,
            roll=roll,
            drowsiness_score=score,
            is_drowsy=is_drowsy,
            is_yawning=is_yawning,
            pose_abnormal=pose_flag,
            landmarks_valid=True,
        )

    def _compute_drowsiness_score(
        self,
        ear: float,
        mar: float,
        pitch: float,
        yaw: float,
        roll: float,
        pose_abnormal: bool,
        pose_success: bool,
        ear_threshold: float,
        mar_threshold: float,
    ) -> float:
        """Compute weighted drowsiness score in [SCORE_CLAMP_MIN, SCORE_CLAMP_MAX].

        Args:
            ear: Eye aspect ratio.
            mar: Mouth aspect ratio.
            pitch: Head pitch in degrees.
            yaw: Head yaw in degrees.
            roll: Head roll in degrees.
            pose_abnormal: Whether pose is abnormal.
            pose_success: Whether pose estimation succeeded.
            ear_threshold: EAR threshold for normalization.
            mar_threshold: MAR threshold for normalization.

        Returns:
            Unified drowsiness score.
        """
        ear_norm = max(ear_threshold, EAR_SCORE_EPSILON)
        ear_component = max(
            SCORE_CLAMP_MIN,
            (ear_threshold - ear) / ear_norm,
        )
        mar_denominator = max(
            MAR_SCORE_RANGE_MAX - mar_threshold,
            MAR_SCORE_EPSILON,
        )
        mar_component = max(
            SCORE_CLAMP_MIN,
            (mar - mar_threshold) / mar_denominator,
        )
        mar_component = min(mar_component, SCORE_CLAMP_MAX)
        pose_component = self._pose_score_component(
            pitch, yaw, roll, pose_abnormal, pose_success
        )

        score = (
            WEIGHT_EAR * ear_component
            + WEIGHT_MAR * mar_component
            + WEIGHT_HEAD_POSE * pose_component
        )
        return float(min(max(score, SCORE_CLAMP_MIN), SCORE_CLAMP_MAX))

    def _pose_score_component(
        self,
        pitch: float,
        yaw: float,
        roll: float,
        pose_abnormal: bool,
        pose_success: bool,
    ) -> float:
        """Map head pose to a 0–1 drowsiness contribution.

        Args:
            pitch: Pitch in degrees.
            yaw: Yaw in degrees.
            roll: Roll in degrees.
            pose_abnormal: Whether pose exceeds thresholds.
            pose_success: Whether pose estimation succeeded.

        Returns:
            Pose score component.
        """
        if not pose_success:
            return SCORE_CLAMP_MIN
        if pose_abnormal:
            return SCORE_CLAMP_MAX
        pitch_ratio = abs(pitch) / max(HEAD_POSE_PITCH_THRESHOLD, EAR_SCORE_EPSILON)
        yaw_ratio = abs(yaw) / max(HEAD_POSE_YAW_THRESHOLD, EAR_SCORE_EPSILON)
        roll_ratio = abs(roll) / max(HEAD_POSE_ROLL_THRESHOLD, EAR_SCORE_EPSILON)
        mean_ratio = (pitch_ratio + yaw_ratio + roll_ratio) / float(
            POSE_SCORE_COMPONENT_COUNT
        )
        return float(min(max(mean_ratio, SCORE_CLAMP_MIN), SCORE_CLAMP_MAX))

    def _compute_confidence(
        self,
        score: float,
        ear_low: bool,
        mar_high: bool,
        pose_abnormal: bool,
    ) -> float:
        """Derive detection confidence from score and active signals.

        Args:
            score: Unified drowsiness score.
            ear_low: Whether EAR is below threshold this frame.
            mar_high: Whether MAR is above threshold this frame.
            pose_abnormal: Whether pose is abnormal this frame.

        Returns:
            Confidence in [SCORE_CLAMP_MIN, SCORE_CLAMP_MAX].
        """
        active_signals = float(sum((ear_low, mar_high, pose_abnormal)))
        signal_boost = active_signals / float(POSE_SCORE_COMPONENT_COUNT)
        confidence = score + signal_boost * (SCORE_CLAMP_MAX - score)
        return float(min(max(confidence, SCORE_CLAMP_MIN), SCORE_CLAMP_MAX))

    def _update_signal_counters(
        self,
        ear_low: bool,
        mar_high: bool,
        pose_abnormal: bool,
    ) -> None:
        """Increment or reset per-signal frame counters.

        Args:
            ear_low: EAR below threshold.
            mar_high: MAR above threshold.
            pose_abnormal: Abnormal head pose.
        """
        if ear_low:
            self._ear_low_frames += 1
        else:
            self._ear_low_frames = 0

        if mar_high:
            self._mar_high_frames += 1
        else:
            self._mar_high_frames = 0

        if pose_abnormal:
            self._pose_abnormal_frames += 1
        else:
            self._pose_abnormal_frames = 0

    def _decay_counters_on_miss(self) -> None:
        """Reset signal counters when landmarks are unavailable."""
        self._ear_low_frames = 0
        self._mar_high_frames = 0
        self._pose_abnormal_frames = 0

    def _update_state_machine(
        self,
        score: float,
        is_drowsy: bool,
        is_yawning: bool,
        pose_abnormal: bool,
    ) -> None:
        """Advance AWAKE → WARNING → ALERT state machine.

        Args:
            score: Unified drowsiness score.
            is_drowsy: EAR low for EAR_DROWSY_FRAME_COUNT frames.
            is_yawning: MAR high for MAR_YAWN_FRAME_COUNT frames.
            pose_abnormal: Abnormal head pose on current frame.
        """
        pose_sustained = self._pose_abnormal_frames >= HEAD_POSE_ABNORMAL_FRAME_COUNT
        ear_low = self._ear_low_frames > 0
        mar_high = self._mar_high_frames > 0

        if is_drowsy or is_yawning:
            self._state = STATE_ALERT
            self._warning_streak = WARNING_FRAME_COUNT
            self._alert_streak = ALERT_FRAME_COUNT
            return

        warning_condition = (
            score >= DROWSINESS_SCORE_WARNING
            or ear_low
            or mar_high
            or pose_abnormal
        )
        alert_condition = (
            score >= DROWSINESS_SCORE_ALERT
            or pose_sustained
        )

        if alert_condition:
            self._alert_streak += 1
        else:
            self._alert_streak = 0

        if warning_condition:
            self._warning_streak += 1
        else:
            self._warning_streak = 0

        if self._alert_streak >= ALERT_FRAME_COUNT:
            self._state = STATE_ALERT
        elif self._warning_streak >= WARNING_FRAME_COUNT:
            self._state = STATE_WARNING
        else:
            self._state = STATE_AWAKE

        logger.debug(
            "State=%s score=%.3f ear_frames=%d mar_frames=%d pose_frames=%d",
            self._state,
            score,
            self._ear_low_frames,
            self._mar_high_frames,
            self._pose_abnormal_frames,
        )
