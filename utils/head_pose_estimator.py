"""Head pose estimation via solvePnP and Euler angle extraction."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Final, Optional, Tuple

import cv2
import numpy as np

from config import (
    CAMERA_HEIGHT,
    CAMERA_WIDTH,
    HEAD_POSE_DIST_COEFF_COUNT,
    HEAD_POSE_EULER_INDEX_PITCH,
    HEAD_POSE_EULER_INDEX_ROLL,
    HEAD_POSE_EULER_INDEX_YAW,
    HEAD_POSE_FOCAL_LENGTH_SCALE,
    HEAD_POSE_LANDMARK_INDICES,
    HEAD_POSE_MODEL_POINTS,
    HEAD_POSE_PITCH_THRESHOLD,
    HEAD_POSE_PRINCIPAL_POINT_DIVISOR,
    HEAD_POSE_RAD_TO_DEG,
    HEAD_POSE_ROLL_THRESHOLD,
    HEAD_POSE_YAW_THRESHOLD,
)
from utils.ear_calculator import InvalidLandmarksError, validate_landmarks

logger: Final[logging.Logger] = logging.getLogger(__name__)


@dataclass(frozen=True)
class HeadPoseResult:
    """Head pose angles and abnormality flag for one frame."""

    pitch: float
    yaw: float
    roll: float
    abnormal: bool
    success: bool


class HeadPoseEstimator:
    """Estimates head pitch/yaw/roll from 2D landmarks and 3D face model."""

    def __init__(
        self,
        frame_width: int = CAMERA_WIDTH,
        frame_height: int = CAMERA_HEIGHT,
    ) -> None:
        """Initialize with default camera dimensions for intrinsics.

        Args:
            frame_width: Default frame width in pixels.
            frame_height: Default frame height in pixels.
        """
        self._default_width = frame_width
        self._default_height = frame_height
        self._model_points = np.array(HEAD_POSE_MODEL_POINTS, dtype=np.float64)

    def estimate(
        self,
        landmarks: np.ndarray,
        frame_size: Optional[Tuple[int, int]] = None,
    ) -> HeadPoseResult:
        """Estimate head pose and flag abnormal orientation.

        Args:
            landmarks: Facial landmarks (68, 2).
            frame_size: Optional (width, height); uses defaults if None.

        Returns:
            HeadPoseResult with angles in degrees.
        """
        try:
            validate_landmarks(landmarks)
        except InvalidLandmarksError as exc:
            logger.warning("Head pose skipped: %s", exc)
            return HeadPoseResult(0.0, 0.0, 0.0, abnormal=False, success=False)

        width, height = self._resolve_frame_size(frame_size)
        image_points = self._extract_image_points(landmarks)
        camera_matrix = self._build_camera_matrix(width, height)
        dist_coeffs = np.zeros(
            (HEAD_POSE_DIST_COEFF_COUNT, 1),
            dtype=np.float64,
        )

        try:
            success, rotation_vector, _translation = cv2.solvePnP(
                self._model_points,
                image_points,
                camera_matrix,
                dist_coeffs,
                flags=cv2.SOLVEPNP_ITERATIVE,
            )
        except cv2.error as exc:
            logger.error("solvePnP failed: %s", exc)
            return HeadPoseResult(0.0, 0.0, 0.0, abnormal=False, success=False)

        if not success:
            return HeadPoseResult(0.0, 0.0, 0.0, abnormal=False, success=False)

        pitch, yaw, roll = self._rotation_vector_to_euler(rotation_vector)
        abnormal = self.is_abnormal_pose(pitch, yaw, roll)
        return HeadPoseResult(
            pitch=pitch,
            yaw=yaw,
            roll=roll,
            abnormal=abnormal,
            success=True,
        )

    def is_abnormal_pose(self, pitch: float, yaw: float, roll: float) -> bool:
        """Return True if any angle exceeds configured thresholds.

        Args:
            pitch: Pitch in degrees.
            yaw: Yaw in degrees.
            roll: Roll in degrees.

        Returns:
            True if pose is considered abnormal.
        """
        return (
            abs(pitch) > HEAD_POSE_PITCH_THRESHOLD
            or abs(yaw) > HEAD_POSE_YAW_THRESHOLD
            or abs(roll) > HEAD_POSE_ROLL_THRESHOLD
        )

    def _resolve_frame_size(
        self,
        frame_size: Optional[Tuple[int, int]],
    ) -> Tuple[int, int]:
        """Resolve frame width and height.

        Args:
            frame_size: Optional (width, height).

        Returns:
            Width and height tuple.
        """
        if frame_size is not None and len(frame_size) >= 2:
            return int(frame_size[0]), int(frame_size[1])
        return self._default_width, self._default_height

    def _extract_image_points(self, landmarks: np.ndarray) -> np.ndarray:
        """Build 2D image points aligned with the 3D model.

        Args:
            landmarks: Full landmark array.

        Returns:
            Nx2 float64 array of image coordinates.
        """
        indices = HEAD_POSE_LANDMARK_INDICES
        points = np.zeros((len(indices), 2), dtype=np.float64)
        for row, idx in enumerate(indices):
            if idx >= landmarks.shape[0]:
                raise InvalidLandmarksError(f"Landmark index {idx} out of range")
            points[row, 0] = landmarks[idx, 0]
            points[row, 1] = landmarks[idx, 1]
        return points

    def _build_camera_matrix(self, width: int, height: int) -> np.ndarray:
        """Build a simple pinhole camera intrinsic matrix.

        Args:
            width: Frame width.
            height: Frame height.

        Returns:
            3x3 camera matrix.
        """
        focal = float(width) * HEAD_POSE_FOCAL_LENGTH_SCALE
        cx = float(width) / float(HEAD_POSE_PRINCIPAL_POINT_DIVISOR)
        cy = float(height) / float(HEAD_POSE_PRINCIPAL_POINT_DIVISOR)
        return np.array(
            [
                [focal, 0.0, cx],
                [0.0, focal, cy],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )

    def _rotation_vector_to_euler(self, rotation_vector: np.ndarray) -> Tuple[float, float, float]:
        """Convert rotation vector to pitch, yaw, roll in degrees.

        Args:
            rotation_vector: 3x1 rotation vector from solvePnP.

        Returns:
            Tuple of (pitch, yaw, roll) in degrees.
        """
        rotation_matrix, _ = cv2.Rodrigues(rotation_vector)
        sy = np.sqrt(
            rotation_matrix[0, 0] ** 2 + rotation_matrix[1, 0] ** 2
        )
        singular = sy < np.finfo(float).eps

        if not singular:
            pitch = np.arctan2(rotation_matrix[2, 1], rotation_matrix[2, 2])
            yaw = np.arctan2(-rotation_matrix[2, 0], sy)
            roll = np.arctan2(rotation_matrix[1, 0], rotation_matrix[0, 0])
        else:
            pitch = np.arctan2(-rotation_matrix[1, 2], rotation_matrix[1, 1])
            yaw = np.arctan2(-rotation_matrix[2, 0], sy)
            roll = 0.0

        pitch_deg = float(pitch * HEAD_POSE_RAD_TO_DEG)
        yaw_deg = float(yaw * HEAD_POSE_RAD_TO_DEG)
        roll_deg = float(roll * HEAD_POSE_RAD_TO_DEG)
        return pitch_deg, yaw_deg, roll_deg
