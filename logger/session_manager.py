"""Session lifecycle tracking and JSON summary export."""

from __future__ import annotations

import json
import logging
import threading
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from types import TracebackType
from typing import Final, List, Optional, Type

from config import (
    SESSION_ID_TIME_FORMAT,
    SESSION_INITIAL_ALERT_COUNT,
    SESSION_INITIAL_FRAME_COUNT,
    SESSION_JSON_INDENT,
    SESSION_JSON_SUFFIX,
    SESSIONS_DIR,
    STATE_ALERT,
    STATE_WARNING,
)

logger: Final[logging.Logger] = logging.getLogger(__name__)


@dataclass
class SessionStats:
    """Aggregated statistics for one monitoring session."""

    session_id: str
    driver_name: str
    start_time: str
    end_time: Optional[str] = None
    frame_count: int = SESSION_INITIAL_FRAME_COUNT
    warning_count: int = SESSION_INITIAL_FRAME_COUNT
    alert_count: int = SESSION_INITIAL_ALERT_COUNT
    ear_sum: float = 0.0
    avg_ear: float = 0.0
    min_ear: float = float("inf")
    peak_drowsiness_score: float = 0.0
    states_observed: List[str] = field(default_factory=list)


class SessionManager:
    """Manage session start/end and persist stats to JSON."""

    def __init__(self, sessions_dir: Optional[Path] = None) -> None:
        """Initialize session manager.

        Args:
            sessions_dir: Directory for session JSON files.
        """
        self._sessions_dir = sessions_dir or SESSIONS_DIR
        self._sessions_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._stats: Optional[SessionStats] = None
        self._active = False

    def __enter__(self) -> "SessionManager":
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
        """End session on context exit if still active."""
        if self._active:
            self.end_session()

    @property
    def is_active(self) -> bool:
        """Return True if a session is in progress."""
        with self._lock:
            return self._active

    @property
    def stats(self) -> Optional[SessionStats]:
        """Return current session stats (thread-safe copy reference)."""
        with self._lock:
            return self._stats

    def start_session(self, driver_name: str = "default") -> str:
        """Begin a new session.

        Args:
            driver_name: Driver profile name.

        Returns:
            New session identifier.

        Raises:
            RuntimeError: If a session is already active.
        """
        with self._lock:
            if self._active:
                raise RuntimeError("Session already active; end it before starting a new one")
            session_id = datetime.now().strftime(SESSION_ID_TIME_FORMAT)
            start_time = datetime.now().isoformat()
            self._stats = SessionStats(
                session_id=session_id,
                driver_name=driver_name,
                start_time=start_time,
            )
            self._active = True
            logger.info("Session started: %s driver=%s", session_id, driver_name)
            return session_id

    def record_frame(
        self,
        ear: float,
        mar: float,
        state: str,
        drowsiness_score: float,
    ) -> None:
        """Update session aggregates for one analyzed frame.

        Args:
            ear: Eye aspect ratio.
            mar: Mouth aspect ratio (reserved for future aggregates).
            state: Current drowsiness state.
            drowsiness_score: Unified drowsiness score.
        """
        _ = mar
        with self._lock:
            if not self._active or self._stats is None:
                return
            stats = self._stats
            stats.frame_count += 1
            stats.ear_sum += ear
            stats.min_ear = min(stats.min_ear, ear)
            stats.peak_drowsiness_score = max(
                stats.peak_drowsiness_score,
                drowsiness_score,
            )
            if state == STATE_WARNING:
                stats.warning_count += 1
            elif state == STATE_ALERT:
                stats.alert_count += 1
            if state not in stats.states_observed:
                stats.states_observed.append(state)
            if stats.frame_count > SESSION_INITIAL_FRAME_COUNT:
                stats.avg_ear = stats.ear_sum / float(stats.frame_count)

    def record_frame_result(self, result: object) -> None:
        """Record frame from a FrameAnalysisResult-like object.

        Args:
            result: Object with ear, mar, state, drowsiness_score attributes.
        """
        self.record_frame(
            ear=float(result.ear),
            mar=float(result.mar),
            state=str(result.state),
            drowsiness_score=float(result.drowsiness_score),
        )

    def end_session(self) -> Optional[Path]:
        """Finalize session and write JSON summary.

        Returns:
            Path to saved JSON file, or None if no active session.
        """
        with self._lock:
            if not self._active or self._stats is None:
                logger.warning("end_session called with no active session")
                return None
            self._stats.end_time = datetime.now().isoformat()
            if self._stats.min_ear == float("inf"):
                self._stats.min_ear = 0.0
            stats = self._stats
            self._active = False
            self._stats = None

        path = self._save_stats(stats)
        logger.info("Session ended: %s saved to %s", stats.session_id, path)
        return path

    def _save_stats(self, stats: SessionStats) -> Path:
        """Write session stats to JSON file.

        Args:
            stats: Completed session statistics.

        Returns:
            Path to written JSON file.
        """
        filename = f"{stats.driver_name}_{stats.session_id}{SESSION_JSON_SUFFIX}"
        path = self._sessions_dir / filename
        payload = asdict(stats)
        with path.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=SESSION_JSON_INDENT)
        return path

    def load_session(self, path: Path) -> SessionStats:
        """Load session stats from a JSON file.

        Args:
            path: Path to session JSON.

        Returns:
            Parsed SessionStats.

        Raises:
            FileNotFoundError: If file does not exist.
            json.JSONDecodeError: If file is invalid JSON.
        """
        if not path.is_file():
            raise FileNotFoundError(f"Session file not found: {path}")
        with path.open(encoding="utf-8") as handle:
            data = json.load(handle)
        return SessionStats(**data)

    def list_sessions(self, driver_name: Optional[str] = None) -> List[Path]:
        """List session JSON files, optionally filtered by driver.

        Args:
            driver_name: If set, only paths containing this driver prefix.

        Returns:
            Sorted list of session file paths (newest first).
        """
        pattern = f"{driver_name}_*{SESSION_JSON_SUFFIX}" if driver_name else f"*{SESSION_JSON_SUFFIX}"
        paths = sorted(
            self._sessions_dir.glob(pattern),
            key=lambda item: item.stat().st_mtime,
            reverse=True,
        )
        return paths
