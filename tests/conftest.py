"""Pytest fixtures and path setup."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from config import (
    TEST_VIDEO_FILENAME,
    TEST_VIDEO_FRAME_COUNT,
    TEST_VIDEO_FPS,
    TEST_VIDEO_HEIGHT,
    TEST_VIDEO_PATH,
    TEST_VIDEO_WIDTH,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


@pytest.fixture(scope="session")
def sample_test_video() -> Path:
    """Provide path to sample test video, creating a minimal file if missing.

    Returns:
        Path to sample_test.mp4.

    Raises:
        pytest.skip: If OpenCV is unavailable and file cannot be created.
    """
    TEST_VIDEO_PATH.parent.mkdir(parents=True, exist_ok=True)
    if TEST_VIDEO_PATH.is_file():
        return TEST_VIDEO_PATH

    try:
        import cv2
        import numpy as np
    except ImportError:
        pytest.skip("OpenCV required to generate sample test video")

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(
        str(TEST_VIDEO_PATH),
        fourcc,
        TEST_VIDEO_FPS,
        (TEST_VIDEO_WIDTH, TEST_VIDEO_HEIGHT),
    )
    if not writer.isOpened():
        pytest.skip("Could not create sample test video writer")

    for index in range(TEST_VIDEO_FRAME_COUNT):
        frame = np.zeros((TEST_VIDEO_HEIGHT, TEST_VIDEO_WIDTH, 3), dtype=np.uint8)
        brightness = 40 + index * 10
        frame[:, :] = (brightness, brightness, brightness)
        writer.write(frame)

    writer.release()
    return TEST_VIDEO_PATH
