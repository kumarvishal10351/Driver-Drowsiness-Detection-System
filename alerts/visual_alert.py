"""Color-coded visual overlays and facial contour drawing on video frames."""

from __future__ import annotations

import logging
from typing import Final, Optional, Tuple

import cv2
import numpy as np

from config import (
    LEFT_EYE_INDICES,
    MOUTH_INDICES,
    RIGHT_EYE_INDICES,
    STATE_ALERT,
    STATE_AWAKE,
    STATE_WARNING,
    VISUAL_COLOR_ALERT,
    VISUAL_COLOR_AWAKE,
    VISUAL_COLOR_TEXT,
    VISUAL_COLOR_WARNING,
    VISUAL_CONTOUR_THICKNESS,
    VISUAL_FONT_FACE,
    VISUAL_FONT_SCALE,
    VISUAL_FONT_THICKNESS,
    VISUAL_BLEND_MAX,
    VISUAL_BLEND_MIN,
    VISUAL_LINE_SPACING,
    VISUAL_OVERLAY_ALPHA,
    VISUAL_RECTANGLE_FILL,
    VISUAL_STATUS_BAR_HEIGHT,
    VISUAL_TEXT_OFFSET_X,
    VISUAL_TEXT_OFFSET_Y,
)
from core.drowsiness_detector import FrameAnalysisResult

logger: Final[logging.Logger] = logging.getLogger(__name__)


class VisualAlert:
    """Draw drowsiness metrics, state, and landmark contours on frames."""

    def __init__(self) -> None:
        """Initialize visual alert renderer."""
        self._state_colors = {
            STATE_AWAKE: VISUAL_COLOR_AWAKE,
            STATE_WARNING: VISUAL_COLOR_WARNING,
            STATE_ALERT: VISUAL_COLOR_ALERT,
        }

    def render(
        self,
        frame: np.ndarray,
        result: FrameAnalysisResult,
        landmarks: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Apply overlay and contours to a copy of the frame.

        Args:
            frame: BGR image array.
            result: Per-frame analysis result.
            landmarks: Optional (68, 2) landmarks for contour drawing.

        Returns:
            Annotated BGR frame (new array).
        """
        if frame is None or frame.size == 0:
            logger.warning("Empty frame passed to visual alert")
            return frame

        output = frame.copy()
        color = self._state_colors.get(result.state, VISUAL_COLOR_AWAKE)
        self._draw_status_bar(output, result, color)
        self._draw_metrics(output, result, color)

        if landmarks is not None:
            self._draw_contours(output, landmarks, color)

        return output

    def _draw_status_bar(
        self,
        frame: np.ndarray,
        result: FrameAnalysisResult,
        color: Tuple[int, int, int],
    ) -> None:
        """Draw semi-transparent status bar at top of frame.

        Args:
            frame: Frame to draw on (in place).
            result: Analysis result.
            color: BGR color for bar tint.
        """
        height, width = frame.shape[:2]
        bar_height = min(VISUAL_STATUS_BAR_HEIGHT, height)
        overlay = frame.copy()
        cv2.rectangle(
            overlay,
            (0, 0),
            (width, bar_height),
            color,
            thickness=VISUAL_RECTANGLE_FILL,
        )
        cv2.addWeighted(
            overlay,
            VISUAL_OVERLAY_ALPHA,
            frame,
            VISUAL_BLEND_MAX - VISUAL_OVERLAY_ALPHA,
            VISUAL_BLEND_MIN,
            frame,
        )
        status_text = f"STATE: {result.state}  CONF: {result.confidence:.2f}"
        cv2.putText(
            frame,
            status_text,
            (VISUAL_TEXT_OFFSET_X, bar_height - VISUAL_TEXT_OFFSET_X),
            VISUAL_FONT_FACE,
            VISUAL_FONT_SCALE,
            VISUAL_COLOR_TEXT,
            VISUAL_FONT_THICKNESS,
            cv2.LINE_AA,
        )

    def _draw_metrics(
        self,
        frame: np.ndarray,
        result: FrameAnalysisResult,
        color: Tuple[int, int, int],
    ) -> None:
        """Draw EAR, MAR, score, and pose text lines.

        Args:
            frame: Frame to draw on (in place).
            result: Analysis result.
            color: Accent BGR color.
        """
        y = VISUAL_TEXT_OFFSET_Y + VISUAL_STATUS_BAR_HEIGHT
        lines = [
            f"EAR: {result.ear:.3f}  MAR: {result.mar:.3f}  SCORE: {result.drowsiness_score:.3f}",
            (
                f"POSE P:{result.pitch:.1f} Y:{result.yaw:.1f} R:{result.roll:.1f}"
                f"  DROWSY:{result.is_drowsy}  YAWN:{result.is_yawning}"
            ),
        ]
        for line in lines:
            cv2.putText(
                frame,
                line,
                (VISUAL_TEXT_OFFSET_X, y),
                VISUAL_FONT_FACE,
                VISUAL_FONT_SCALE,
                color,
                VISUAL_FONT_THICKNESS,
                cv2.LINE_AA,
            )
            y += VISUAL_LINE_SPACING

    def _draw_contours(
        self,
        frame: np.ndarray,
        landmarks: np.ndarray,
        color: Tuple[int, int, int],
    ) -> None:
        """Draw eye and mouth polylines from landmarks.

        Args:
            frame: Frame to draw on (in place).
            landmarks: (68, 2) landmark coordinates.
            color: Contour BGR color.
        """
        try:
            points = landmarks.astype(np.int32)
        except (AttributeError, ValueError) as exc:
            logger.warning("Invalid landmarks for contours: %s", exc)
            return

        for indices in (LEFT_EYE_INDICES, RIGHT_EYE_INDICES, MOUTH_INDICES):
            region = np.array([points[i] for i in indices], dtype=np.int32)
            cv2.polylines(
                frame,
                [region],
                isClosed=True,
                color=color,
                thickness=VISUAL_CONTOUR_THICKNESS,
                lineType=cv2.LINE_AA,
            )
