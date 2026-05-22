"""Eye Aspect Ratio (EAR) computation from facial landmarks."""

from __future__ import annotations

import logging
from typing import Final, Tuple

import numpy as np
from scipy.spatial.distance import euclidean

from config import (
    EAR_DENOMINATOR_FACTOR,
    LEFT_EYE_EAR_ORDER,
    MIN_LANDMARK_COUNT,
    RIGHT_EYE_EAR_ORDER,
)

logger: Final[logging.Logger] = logging.getLogger(__name__)


class InvalidLandmarksError(ValueError):
    """Raised when landmark input fails validation."""


def validate_landmarks(landmarks: np.ndarray) -> None:
    """Validate landmark array for EAR computation.

    Args:
        landmarks: Array of shape (68, 2).

    Raises:
        InvalidLandmarksError: If shape or values are invalid.
    """
    if landmarks is None:
        raise InvalidLandmarksError("Landmarks cannot be None")
    if landmarks.shape[0] < MIN_LANDMARK_COUNT:
        raise InvalidLandmarksError(
            f"Expected at least {MIN_LANDMARK_COUNT} points, got {landmarks.shape[0]}"
        )
    if landmarks.ndim != 2 or landmarks.shape[1] != 2:
        raise InvalidLandmarksError(f"Expected (N, 2) array, got shape {landmarks.shape}")
    if not np.all(np.isfinite(landmarks)):
        raise InvalidLandmarksError("Landmarks contain non-finite values")


def _point(landmarks: np.ndarray, index: int) -> Tuple[float, float]:
    """Extract (x, y) for a landmark index.

    Args:
        landmarks: Full landmark array.
        index: Landmark index.

    Returns:
        Coordinate tuple.
    """
    return float(landmarks[index, 0]), float(landmarks[index, 1])


def compute_ear_single_eye(
    landmarks: np.ndarray,
    eye_order: Tuple[int, int, int, int, int, int],
) -> float:
    """Compute EAR for one eye.

    EAR = (|p2-p6| + |p3-p5|) / (2 * |p1-p4|)

    Args:
        landmarks: Facial landmarks array (68, 2).
        eye_order: Six indices (p1..p6) for horizontal and vertical pairs.

    Returns:
        Eye aspect ratio.

    Raises:
        InvalidLandmarksError: If landmarks are invalid.
        ValueError: If horizontal distance is zero.
    """
    validate_landmarks(landmarks)
    p1, p2, p3, p4, p5, p6 = eye_order
    vertical_1 = euclidean(_point(landmarks, p2), _point(landmarks, p6))
    vertical_2 = euclidean(_point(landmarks, p3), _point(landmarks, p5))
    horizontal = euclidean(_point(landmarks, p1), _point(landmarks, p4))
    if horizontal <= 0.0:
        raise ValueError("Horizontal eye distance is zero; cannot compute EAR")
    ear = (vertical_1 + vertical_2) / (EAR_DENOMINATOR_FACTOR * horizontal)
    return float(ear)


def compute_ear(landmarks: np.ndarray) -> float:
    """Compute average EAR across left and right eyes.

    Args:
        landmarks: Facial landmarks array (68, 2).

    Returns:
        Mean EAR of both eyes.

    Raises:
        InvalidLandmarksError: If landmarks are invalid.
        ValueError: If either eye EAR cannot be computed.
    """
    left = compute_ear_single_eye(landmarks, LEFT_EYE_EAR_ORDER)
    right = compute_ear_single_eye(landmarks, RIGHT_EYE_EAR_ORDER)
    return float((left + right) / EAR_DENOMINATOR_FACTOR)
