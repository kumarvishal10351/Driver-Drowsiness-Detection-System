"""Mouth Aspect Ratio (MAR) computation from facial landmarks."""

from __future__ import annotations

import logging
from typing import Final, Tuple

import numpy as np
from scipy.spatial.distance import euclidean

from config import (
    MAR_HORIZONTAL_PAIR,
    MAR_VERTICAL_DIVISOR,
    MAR_VERTICAL_PAIRS,
    MIN_LANDMARK_COUNT,
)

logger: Final[logging.Logger] = logging.getLogger(__name__)


class InvalidLandmarksError(ValueError):
    """Raised when landmark input fails validation."""


def validate_landmarks(landmarks: np.ndarray) -> None:
    """Validate landmark array for MAR computation.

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


def compute_mar(landmarks: np.ndarray) -> float:
    """Compute mouth aspect ratio.

    MAR = mean vertical mouth distances / horizontal mouth width.

    Args:
        landmarks: Facial landmarks array (68, 2).

    Returns:
        Mouth aspect ratio.

    Raises:
        InvalidLandmarksError: If landmarks are invalid.
        ValueError: If horizontal mouth distance is zero.
    """
    validate_landmarks(landmarks)
    vertical_sum = 0.0
    for upper_idx, lower_idx in MAR_VERTICAL_PAIRS:
        vertical_sum += euclidean(
            _point(landmarks, upper_idx),
            _point(landmarks, lower_idx),
        )
    vertical_mean = vertical_sum / MAR_VERTICAL_DIVISOR
    h_left, h_right = MAR_HORIZONTAL_PAIR
    horizontal = euclidean(_point(landmarks, h_left), _point(landmarks, h_right))
    if horizontal <= 0.0:
        raise ValueError("Horizontal mouth distance is zero; cannot compute MAR")
    return float(vertical_mean / horizontal)
