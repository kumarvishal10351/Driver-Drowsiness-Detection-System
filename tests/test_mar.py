"""Unit tests for MAR calculation."""

from __future__ import annotations

import numpy as np
import pytest

from config import TEST_EXPECTED_MAR, TEST_MAR_TOLERANCE
from utils.mar_calculator import InvalidLandmarksError, compute_mar


def _landmarks_for_mar_0_6() -> np.ndarray:
    """Build landmarks yielding MAR = 0.6.

    Returns:
        (68, 2) landmark array.
    """
    landmarks = np.zeros((68, 2), dtype=np.float64)
    landmarks[48] = (0.0, 0.0)
    landmarks[54] = (10.0, 0.0)
    landmarks[51] = (5.0, 4.0)
    landmarks[57] = (5.0, -4.0)
    landmarks[52] = (5.0, 3.0)
    landmarks[58] = (5.0, -3.0)
    landmarks[53] = (5.0, 2.0)
    landmarks[59] = (5.0, -2.0)
    return landmarks


def test_compute_mar_known_pair() -> None:
    """MAR matches known vertical/horizontal mouth geometry."""
    landmarks = _landmarks_for_mar_0_6()
    mar = compute_mar(landmarks)
    assert mar == pytest.approx(TEST_EXPECTED_MAR, abs=TEST_MAR_TOLERANCE)


def test_compute_mar_rejects_none() -> None:
    """None landmarks raise InvalidLandmarksError."""
    with pytest.raises(InvalidLandmarksError):
        compute_mar(None)  # type: ignore[arg-type]


def test_compute_mar_zero_horizontal_raises() -> None:
    """Coincident horizontal mouth points raise ValueError."""
    landmarks = _landmarks_for_mar_0_6()
    landmarks[54] = landmarks[48]
    with pytest.raises(ValueError):
        compute_mar(landmarks)
