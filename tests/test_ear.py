"""Unit tests for EAR calculation."""

from __future__ import annotations

import numpy as np
import pytest

from config import (
    LEFT_EYE_EAR_ORDER,
    RIGHT_EYE_EAR_ORDER,
    TEST_EAR_TOLERANCE,
    TEST_EXPECTED_EAR_BOTH,
    TEST_EXPECTED_EAR_LEFT,
)
from utils.ear_calculator import (
    InvalidLandmarksError,
    compute_ear,
    compute_ear_single_eye,
)


def _landmarks_for_left_ear_0_3() -> np.ndarray:
    """Build landmarks yielding left EAR = 0.3.

    Returns:
        (68, 2) landmark array.
    """
    landmarks = np.zeros((68, 2), dtype=np.float64)
    landmarks[36] = (0.0, 0.0)
    landmarks[41] = (10.0, 0.0)
    landmarks[39] = (5.0, 2.0)
    landmarks[40] = (5.0, -2.0)
    landmarks[37] = (5.0, 1.0)
    landmarks[38] = (5.0, -1.0)
    return landmarks


def _landmarks_for_both_eyes_0_3() -> np.ndarray:
    """Build landmarks yielding both eyes EAR = 0.3 (average 0.3).

    Returns:
        (68, 2) landmark array.
    """
    landmarks = _landmarks_for_left_ear_0_3()
    landmarks[42] = (20.0, 0.0)
    landmarks[47] = (30.0, 0.0)
    landmarks[45] = (25.0, 2.0)
    landmarks[46] = (25.0, -2.0)
    landmarks[43] = (25.0, 1.0)
    landmarks[44] = (25.0, -1.0)
    return landmarks


def test_compute_ear_single_eye_left_known_pair() -> None:
    """Left eye EAR matches known geometry."""
    landmarks = _landmarks_for_left_ear_0_3()
    ear = compute_ear_single_eye(landmarks, LEFT_EYE_EAR_ORDER)
    assert ear == pytest.approx(TEST_EXPECTED_EAR_LEFT, abs=TEST_EAR_TOLERANCE)


def test_compute_ear_single_eye_right_known_pair() -> None:
    """Right eye EAR matches known symmetric geometry."""
    landmarks = _landmarks_for_both_eyes_0_3()
    ear = compute_ear_single_eye(landmarks, RIGHT_EYE_EAR_ORDER)
    assert ear == pytest.approx(TEST_EXPECTED_EAR_LEFT, abs=TEST_EAR_TOLERANCE)


def test_compute_ear_average_both_eyes() -> None:
    """Mean EAR across symmetric eyes equals expected value."""
    landmarks = _landmarks_for_both_eyes_0_3()
    ear = compute_ear(landmarks)
    assert ear == pytest.approx(TEST_EXPECTED_EAR_BOTH, abs=TEST_EAR_TOLERANCE)


def test_compute_ear_rejects_invalid_shape() -> None:
    """Invalid landmark shape raises InvalidLandmarksError."""
    bad = np.zeros((10, 2))
    with pytest.raises(InvalidLandmarksError):
        compute_ear(bad)


def test_compute_ear_rejects_non_finite() -> None:
    """Non-finite coordinates raise InvalidLandmarksError."""
    landmarks = _landmarks_for_both_eyes_0_3()
    landmarks[36, 0] = np.nan
    with pytest.raises(InvalidLandmarksError):
        compute_ear(landmarks)
