"""dlib-based face detection and 68-point facial landmark extraction."""

from __future__ import annotations

import logging
from pathlib import Path
from types import TracebackType
from typing import Final, List, Optional, Tuple, Type

import cv2
import dlib
import numpy as np

from config import (
    DLIB_MODEL_PATH,
    FACE_DETECTION_UPSAMPLE,
    LANDMARK_ARRAY_AXIS_COORDS,
    LANDMARK_COORD_DIMENSIONS,
    MIN_LANDMARK_COUNT,
)

logger: Final[logging.Logger] = logging.getLogger(__name__)


class LandmarkDetectorError(Exception):
    """Raised when the landmark detector cannot be initialized or used."""


class LandmarkDetector:
    """Loads dlib face detector and shape predictor; extracts 68 landmarks."""

    def __init__(self, model_path: Optional[Path] = None) -> None:
        """Initialize detector and predictor.

        Args:
            model_path: Path to shape_predictor .dat file; uses config default if None.

        Raises:
            LandmarkDetectorError: If model file is missing or dlib fails to load.
        """
        self._model_path = model_path or DLIB_MODEL_PATH
        self._detector: Optional[dlib.fhog_object_detector] = None
        self._predictor: Optional[dlib.shape_predictor] = None
        self._load_models()

    def _load_models(self) -> None:
        """Load dlib frontal face detector and landmark predictor.

        Raises:
            LandmarkDetectorError: On missing model or load failure.
        """
        if not self._model_path.is_file():
            raise LandmarkDetectorError(
                f"Landmark model not found: {self._model_path}. Run setup_env.py."
            )
        try:
            self._detector = dlib.get_frontal_face_detector()
            self._predictor = dlib.shape_predictor(str(self._model_path))
            logger.info("Landmark detector initialized with model %s", self._model_path)
        except RuntimeError as exc:
            raise LandmarkDetectorError(f"Failed to load dlib models: {exc}") from exc

    def __enter__(self) -> "LandmarkDetector":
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
        """Release detector resources."""
        self.close()

    def close(self) -> None:
        """Release references to dlib objects."""
        self._detector = None
        self._predictor = None
        logger.debug("Landmark detector closed")

    @property
    def model_path(self) -> Path:
        """Return path to the shape predictor model.

        Returns:
            Model file path.
        """
        return self._model_path

    def detect_faces(self, frame: np.ndarray) -> List[dlib.rectangle]:
        """Detect all faces in a BGR frame.

        Args:
            frame: OpenCV BGR image array.

        Returns:
            List of dlib rectangles (empty if none).

        Raises:
            LandmarkDetectorError: If detector is not loaded or frame invalid.
        """
        self._ensure_loaded()
        gray = self._to_grayscale(frame)
        if gray is None:
            return []
        return list(self._detector(gray, FACE_DETECTION_UPSAMPLE))

    def detect_landmarks(
        self,
        frame: np.ndarray,
        face_index: int = 0,
    ) -> Optional[np.ndarray]:
        """Detect landmarks for one face (largest by area by default ordering).

        Args:
            frame: OpenCV BGR image array.
            face_index: Index into face list sorted by descending area.

        Returns:
            Array of shape (68, 2) with (x, y) float coordinates, or None.
        """
        faces = self.detect_faces(frame)
        if not faces:
            return None

        sorted_faces = sorted(
            faces,
            key=lambda rect: rect.width() * rect.height(),
            reverse=True,
        )
        if face_index < 0 or face_index >= len(sorted_faces):
            logger.warning("face_index %d out of range (%d faces)", face_index, len(faces))
            return None

        return self.landmarks_from_rect(frame, sorted_faces[face_index])

    def landmarks_from_rect(
        self,
        frame: np.ndarray,
        rect: dlib.rectangle,
    ) -> Optional[np.ndarray]:
        """Extract 68 landmarks for a given face rectangle.

        Args:
            frame: OpenCV BGR image array.
            rect: dlib face rectangle.

        Returns:
            Landmarks array (68, 2) or None on failure.
        """
        self._ensure_loaded()
        gray = self._to_grayscale(frame)
        if gray is None:
            return None

        try:
            shape = self._predictor(gray, rect)
        except RuntimeError as exc:
            logger.error("Shape prediction failed: %s", exc)
            return None

        points = np.zeros((MIN_LANDMARK_COUNT, LANDMARK_COORD_DIMENSIONS), dtype=np.float64)
        for index in range(MIN_LANDMARK_COUNT):
            point = shape.part(index)
            points[index, 0] = float(point.x)
            points[index, 1] = float(point.y)
        return points

    def face_count(self, frame: np.ndarray) -> int:
        """Return number of detected faces.

        Args:
            frame: OpenCV BGR image array.

        Returns:
            Face count.
        """
        return len(self.detect_faces(frame))

    def _ensure_loaded(self) -> None:
        """Verify models are loaded.

        Raises:
            LandmarkDetectorError: If models were closed or never loaded.
        """
        if self._detector is None or self._predictor is None:
            raise LandmarkDetectorError("Landmark detector is not loaded")

    @staticmethod
    def _to_grayscale(frame: np.ndarray) -> Optional[np.ndarray]:
        """Convert BGR frame to grayscale for dlib.

        Args:
            frame: Input image array.

        Returns:
            Grayscale array or None if invalid.
        """
        if frame is None or frame.size == 0:
            logger.warning("Empty frame passed to landmark detector")
            return None
        if len(frame.shape) < LANDMARK_ARRAY_AXIS_COORDS + 1:
            logger.warning("Invalid frame dimensions: %s", frame.shape)
            return None
        if frame.ndim == 3:
            return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return frame

    @staticmethod
    def validate_landmarks(landmarks: np.ndarray) -> bool:
        """Check landmark array shape and finite values.

        Args:
            landmarks: Candidate landmark array.

        Returns:
            True if valid.
        """
        if landmarks is None:
            return False
        expected_shape = (MIN_LANDMARK_COUNT, LANDMARK_COORD_DIMENSIONS)
        if landmarks.shape != expected_shape:
            return False
        if not np.all(np.isfinite(landmarks)):
            return False
        return True
