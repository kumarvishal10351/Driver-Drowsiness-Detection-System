"""CSV event logging with daily rotation and dedicated error log."""

from __future__ import annotations

import csv
import logging
import threading
import time
from datetime import datetime
from logging.handlers import TimedRotatingFileHandler
from pathlib import Path
from types import TracebackType
from typing import Final, Optional, TextIO, Type

from config import (
    ERROR_LOG_FILENAME,
    ERROR_LOG_LEVEL,
    EVENT_CSV_COLUMNS,
    EVENT_CSV_DELIMITER,
    EVENT_CSV_ENCODING,
    EVENT_DATE_FILE_FORMAT,
    EVENT_LOG_PREFIX,
    EVENT_TIMESTAMP_FORMAT,
    LOG_DATE_FORMAT,
    LOG_FORMAT,
    LOG_RETENTION_DAYS,
    LOG_ROTATION_INTERVAL,
    LOG_ROTATION_WHEN,
    LOGS_DIR,
    SCORE_CLAMP_MIN,
    STATE_AWAKE,
)

logger: Final[logging.Logger] = logging.getLogger(__name__)


class EventLogger:
    """Write per-frame CSV events and application errors to rotating log files."""

    def __init__(self, logs_dir: Optional[Path] = None) -> None:
        """Initialize event logger.

        Args:
            logs_dir: Directory for CSV and error logs; uses config default if None.
        """
        self._logs_dir = logs_dir or LOGS_DIR
        self._logs_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._csv_handle: Optional[TextIO] = None
        self._csv_writer: Optional[csv.DictWriter] = None
        self._active_csv_date: Optional[str] = None
        self._state_entered_at: dict[str, float] = {STATE_AWAKE: time.monotonic()}
        self._current_state: str = STATE_AWAKE
        self._error_logger = self._create_error_logger()

    def __enter__(self) -> "EventLogger":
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
        """Close open CSV file handle."""
        self.close()

    def close(self) -> None:
        """Close CSV file and flush handlers."""
        with self._lock:
            if self._csv_handle is not None:
                self._csv_handle.flush()
                self._csv_handle.close()
            self._csv_handle = None
            self._csv_writer = None
            self._active_csv_date = None

        for handler in self._error_logger.handlers[:]:
            handler.close()
            self._error_logger.removeHandler(handler)
        logger.debug("Event logger closed")

    def log_event(
        self,
        ear: float,
        mar: float,
        pitch: float,
        yaw: float,
        roll: float,
        state: str,
        duration_sec: Optional[float] = None,
    ) -> None:
        """Append one frame row to the daily CSV event log.

        Args:
            ear: Eye aspect ratio.
            mar: Mouth aspect ratio.
            pitch: Head pitch in degrees.
            yaw: Head yaw in degrees.
            roll: Head roll in degrees.
            state: Drowsiness state string.
            duration_sec: Seconds in current state; computed if None.
        """
        if duration_sec is None:
            duration_sec = self._update_state_duration(state)

        timestamp = datetime.now().strftime(EVENT_TIMESTAMP_FORMAT)
        row = {
            "timestamp": timestamp,
            "ear": f"{ear:.6f}",
            "mar": f"{mar:.6f}",
            "pitch": f"{pitch:.4f}",
            "yaw": f"{yaw:.4f}",
            "roll": f"{roll:.4f}",
            "state": state,
            "duration_sec": f"{duration_sec:.3f}",
        }

        with self._lock:
            self._ensure_csv_writer()
            if self._csv_writer is not None:
                self._csv_writer.writerow(row)
                if self._csv_handle is not None:
                    self._csv_handle.flush()

    def log_frame_result(self, result: object) -> None:
        """Log a frame from a FrameAnalysisResult-like object.

        Args:
            result: Object with ear, mar, pitch, yaw, roll, state attributes.
        """
        self.log_event(
            ear=float(result.ear),
            mar=float(result.mar),
            pitch=float(result.pitch),
            yaw=float(result.yaw),
            roll=float(result.roll),
            state=str(result.state),
        )

    def log_error(self, message: str, exc: Optional[BaseException] = None) -> None:
        """Write an error entry to the rotating error log.

        Args:
            message: Error description.
            exc: Optional exception to include.
        """
        if exc is not None:
            self._error_logger.error("%s: %s", message, exc, exc_info=exc)
        else:
            self._error_logger.error(message)

    def _update_state_duration(self, state: str) -> float:
        """Track state changes and return duration in current state.

        Args:
            state: New or current state.

        Returns:
            Seconds since entering the current state.
        """
        now = time.monotonic()
        if state != self._current_state:
            self._state_entered_at[state] = now
            self._current_state = state
        entered = self._state_entered_at.get(state, now)
        return max(SCORE_CLAMP_MIN, now - entered)

    def _ensure_csv_writer(self) -> None:
        """Open or rotate CSV file for the current date (caller holds lock)."""
        today = datetime.now().strftime(EVENT_DATE_FILE_FORMAT)
        if self._active_csv_date == today and self._csv_writer is not None:
            return

        if self._csv_handle is not None:
            self._csv_handle.close()

        csv_path = self._logs_dir / f"{EVENT_LOG_PREFIX}_{today}.csv"
        file_exists = csv_path.is_file()
        self._csv_handle = csv_path.open(
            mode="a",
            encoding=EVENT_CSV_ENCODING,
            newline="",
        )
        self._csv_writer = csv.DictWriter(
            self._csv_handle,
            fieldnames=list(EVENT_CSV_COLUMNS),
            delimiter=EVENT_CSV_DELIMITER,
        )
        if not file_exists:
            self._csv_writer.writeheader()
        self._active_csv_date = today
        logger.debug("Event CSV opened: %s", csv_path)

    def _create_error_logger(self) -> logging.Logger:
        """Configure rotating file handler for errors.

        Returns:
            Dedicated error logger instance.
        """
        error_logger = logging.getLogger("drowsiness.errors")
        error_logger.setLevel(getattr(logging, ERROR_LOG_LEVEL, logging.ERROR))
        error_logger.propagate = False

        error_path = self._logs_dir / ERROR_LOG_FILENAME
        handler = TimedRotatingFileHandler(
            filename=str(error_path),
            when=LOG_ROTATION_WHEN,
            interval=LOG_ROTATION_INTERVAL,
            backupCount=LOG_RETENTION_DAYS,
            encoding=EVENT_CSV_ENCODING,
        )
        handler.setFormatter(logging.Formatter(LOG_FORMAT, datefmt=LOG_DATE_FORMAT))
        error_logger.addHandler(handler)
        return error_logger
