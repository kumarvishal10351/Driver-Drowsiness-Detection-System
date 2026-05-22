"""Central configuration for the Driver Drowsiness Detection System."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Optional, Tuple

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT: Final[Path] = Path(__file__).resolve().parent
ASSETS_DIR: Final[Path] = PROJECT_ROOT / "assets"
DATA_DIR: Final[Path] = PROJECT_ROOT / "data"
MODELS_DIR: Final[Path] = DATA_DIR / "models"
LOGS_DIR: Final[Path] = DATA_DIR / "logs"
SESSIONS_DIR: Final[Path] = DATA_DIR / "sessions"
PROFILES_DIR: Final[Path] = DATA_DIR / "profiles"
CALIBRATION_DIR: Final[Path] = DATA_DIR / "calibration"

ENV_FILE: Final[Path] = PROJECT_ROOT / ".env"
DLIB_MODEL_FILENAME: Final[str] = "shape_predictor_68_face_landmarks.dat"
DLIB_MODEL_PATH: Final[Path] = MODELS_DIR / DLIB_MODEL_FILENAME
DLIB_MODEL_URL: Final[str] = (
    "http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2"
)
ALERT_SOUND_PATH: Final[Path] = ASSETS_DIR / "alert.wav"

# ---------------------------------------------------------------------------
# Landmark indices (dlib 68-point model)
# ---------------------------------------------------------------------------
LEFT_EYE_INDICES: Final[Tuple[int, ...]] = tuple(range(36, 42))
RIGHT_EYE_INDICES: Final[Tuple[int, ...]] = tuple(range(42, 48))
MOUTH_INDICES: Final[Tuple[int, ...]] = tuple(range(48, 68))

# EAR per-eye landmark order: p1..p6 (horizontal outer-inner, vertical pairs)
LEFT_EYE_EAR_ORDER: Final[Tuple[int, int, int, int, int, int]] = (36, 39, 37, 41, 38, 40)
RIGHT_EYE_EAR_ORDER: Final[Tuple[int, int, int, int, int, int]] = (42, 45, 43, 47, 44, 46)

# Head pose 3D model points (nose, chin, left eye corner, right eye corner, mouth corners)
HEAD_POSE_MODEL_POINTS: Final[Tuple[Tuple[float, float, float], ...]] = (
    (0.0, 0.0, 0.0),
    (0.0, -63.6, -12.5),
    (-43.3, 32.7, -26.0),
    (43.3, 32.7, -26.0),
    (-28.9, -28.9, -24.1),
    (28.9, -28.9, -24.1),
)
HEAD_POSE_LANDMARK_INDICES: Final[Tuple[int, ...]] = (30, 8, 36, 45, 48, 54)
HEAD_POSE_FOCAL_LENGTH_SCALE: Final[float] = 1.0
HEAD_POSE_PRINCIPAL_POINT_DIVISOR: Final[int] = 2
HEAD_POSE_DIST_COEFF_COUNT: Final[int] = 5
HEAD_POSE_EULER_INDEX_PITCH: Final[int] = 0
HEAD_POSE_EULER_INDEX_YAW: Final[int] = 1
HEAD_POSE_EULER_INDEX_ROLL: Final[int] = 2
HEAD_POSE_RAD_TO_DEG: Final[float] = 57.29577951308232
EAR_DENOMINATOR_FACTOR: Final[float] = 2.0
MAR_VERTICAL_DIVISOR: Final[float] = 3.0
LANDMARK_COORD_DIMENSIONS: Final[int] = 2
LANDMARK_ARRAY_AXIS_POINTS: Final[int] = 0
LANDMARK_ARRAY_AXIS_COORDS: Final[int] = 1

# MAR mouth vertical / horizontal landmark pairs
MAR_VERTICAL_PAIRS: Final[Tuple[Tuple[int, int], ...]] = ((51, 57), (52, 58), (53, 59))
MAR_HORIZONTAL_PAIR: Final[Tuple[int, int]] = (48, 54)

# ---------------------------------------------------------------------------
# Camera / video
# ---------------------------------------------------------------------------
DEFAULT_CAMERA_INDEX: Final[int] = 0
CAMERA_WIDTH: Final[int] = 640
CAMERA_HEIGHT: Final[int] = 480
CAMERA_FPS: Final[int] = 30
CAMERA_BACKEND: Final[int] = 0  # 0 = auto; override via env if needed
FRAME_RESIZE_WIDTH: Final[int] = 640
ADAPTIVE_FPS_TARGET: Final[float] = 15.0
ADAPTIVE_FPS_MIN: Final[float] = 5.0
ADAPTIVE_FPS_SAMPLE_FRAMES: Final[int] = 30
LOW_LIGHT_MEAN_THRESHOLD: Final[float] = 40.0
LOW_LIGHT_WARN_INTERVAL_SEC: Final[float] = 10.0

# ---------------------------------------------------------------------------
# Detection thresholds
# ---------------------------------------------------------------------------
DEFAULT_EAR_THRESHOLD: Final[float] = 0.25
DEFAULT_MAR_THRESHOLD: Final[float] = 0.6
EAR_DROWSY_FRAME_COUNT: Final[int] = 20
MAR_YAWN_FRAME_COUNT: Final[int] = 15
WARNING_FRAME_COUNT: Final[int] = 10
ALERT_FRAME_COUNT: Final[int] = 20
FACE_DETECTION_UPSAMPLE: Final[int] = 1
MIN_LANDMARK_COUNT: Final[int] = 68
MULTIPLE_FACE_WARN_INTERVAL_SEC: Final[float] = 5.0

# Head pose (degrees)
HEAD_POSE_PITCH_THRESHOLD: Final[float] = 25.0
HEAD_POSE_YAW_THRESHOLD: Final[float] = 35.0
HEAD_POSE_ROLL_THRESHOLD: Final[float] = 25.0
HEAD_POSE_ABNORMAL_FRAME_COUNT: Final[int] = 15

# Unified drowsiness score weights (sum should be 1.0)
WEIGHT_EAR: Final[float] = 0.5
WEIGHT_MAR: Final[float] = 0.25
WEIGHT_HEAD_POSE: Final[float] = 0.25
DROWSINESS_SCORE_WARNING: Final[float] = 0.45
DROWSINESS_SCORE_ALERT: Final[float] = 0.7
SCORE_CLAMP_MIN: Final[float] = 0.0
SCORE_CLAMP_MAX: Final[float] = 1.0
MAR_SCORE_RANGE_MAX: Final[float] = 1.0
POSE_SCORE_COMPONENT_COUNT: Final[int] = 3
CONFIDENCE_INVALID_LANDMARKS: Final[float] = 0.0
EAR_SCORE_EPSILON: Final[float] = 1e-6
MAR_SCORE_EPSILON: Final[float] = 1e-6

# State machine
STATE_AWAKE: Final[str] = "AWAKE"
STATE_WARNING: Final[str] = "WARNING"
STATE_ALERT: Final[str] = "ALERT"
STATE_NAMES: Final[Tuple[str, ...]] = (STATE_AWAKE, STATE_WARNING, STATE_ALERT)

# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------
CALIBRATION_DURATION_SEC: Final[float] = 5.0
CALIBRATION_THRESHOLD_FACTOR: Final[float] = 0.75
CALIBRATION_MIN_SAMPLES: Final[int] = 30
CALIBRATION_PROFILE_SUFFIX: Final[str] = ".json"
CALIBRATION_PROFILE_VERSION: Final[str] = "1"
CALIBRATION_DRIVER_NAME_MAX_LENGTH: Final[int] = 64
CALIBRATION_FILENAME_SAFE_REPLACEMENT: Final[str] = "_"
CALIBRATION_JSON_INDENT: Final[int] = 2
CALIBRATION_PROGRESS_INITIAL_SAMPLES: Final[int] = 0
CALIBRATION_READ_FAIL_DELAY_SEC: Final[float] = 0.033

# ---------------------------------------------------------------------------
# Alerts
# ---------------------------------------------------------------------------
SOUND_ALERT_COOLDOWN_SEC: Final[float] = 3.0
SOUND_ALERT_VOLUME: Final[float] = 0.8
SOUND_ALERT_LEVEL_WARNING: Final[int] = 1
SOUND_ALERT_LEVEL_ALERT: Final[int] = 2
SOUND_ALERT_WARNING_VOLUME: Final[float] = 0.5
SOUND_ALERT_WARNING_BEEPS: Final[int] = 1
SOUND_ALERT_ALERT_BEEPS: Final[int] = 2
SOUND_ALERT_BEEP_GAP_SEC: Final[float] = 0.15
SOUND_MIXER_FREQUENCY: Final[int] = 22050
SOUND_MIXER_CHANNELS: Final[int] = 2
SOUND_MIXER_BUFFER: Final[int] = 512
SOUND_MIXER_SAMPLE_SIZE: Final[int] = -16
VISUAL_OVERLAY_ALPHA: Final[float] = 0.6
VISUAL_BLEND_MAX: Final[float] = 1.0
VISUAL_BLEND_MIN: Final[float] = 0.0
VISUAL_RECTANGLE_FILL: Final[int] = -1
VISUAL_TEXT_OFFSET_X: Final[int] = 10
VISUAL_TEXT_OFFSET_Y: Final[int] = 30
VISUAL_LINE_SPACING: Final[int] = 28
VISUAL_STATUS_BAR_HEIGHT: Final[int] = 40
VISUAL_FONT_FACE: Final[int] = 0
VISUAL_CONTOUR_THICKNESS: Final[int] = 1
VISUAL_FONT_SCALE: Final[float] = 0.6
VISUAL_FONT_THICKNESS: Final[int] = 2
VISUAL_COLOR_AWAKE: Final[Tuple[int, int, int]] = (0, 255, 0)
VISUAL_COLOR_WARNING: Final[Tuple[int, int, int]] = (0, 165, 255)
VISUAL_COLOR_ALERT: Final[Tuple[int, int, int]] = (0, 0, 255)
VISUAL_COLOR_TEXT: Final[Tuple[int, int, int]] = (255, 255, 255)

EMAIL_ENABLED_DEFAULT: Final[bool] = False
EMAIL_COOLDOWN_SEC: Final[float] = 60.0
EMAIL_SMTP_PORT_DEFAULT: Final[int] = 587
EMAIL_USE_TLS_DEFAULT: Final[bool] = True
EMAIL_SUBJECT_ALERT: Final[str] = "Driver Drowsiness ALERT"
EMAIL_SUBJECT_WARNING: Final[str] = "Driver Drowsiness Warning"
EMAIL_SOCKET_TIMEOUT_SEC: Final[int] = 30

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
LOG_LEVEL_DEFAULT: Final[str] = "INFO"
LOG_FORMAT: Final[str] = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
LOG_DATE_FORMAT: Final[str] = "%Y-%m-%d %H:%M:%S"
EVENT_LOG_PREFIX: Final[str] = "events"
ERROR_LOG_FILENAME: Final[str] = "errors.log"
EVENT_CSV_COLUMNS: Final[Tuple[str, ...]] = (
    "timestamp",
    "ear",
    "mar",
    "pitch",
    "yaw",
    "roll",
    "state",
    "duration_sec",
)
LOG_ROTATION_WHEN: Final[str] = "midnight"
LOG_ROTATION_INTERVAL: Final[int] = 1
LOG_RETENTION_DAYS: Final[int] = 30
SESSION_JSON_SUFFIX: Final[str] = "_session.json"
EVENT_CSV_ENCODING: Final[str] = "utf-8"
EVENT_TIMESTAMP_FORMAT: Final[str] = "%Y-%m-%d %H:%M:%S.%f"
EVENT_DATE_FILE_FORMAT: Final[str] = "%Y-%m-%d"
EVENT_CSV_DELIMITER: Final[str] = ","
SESSION_ID_TIME_FORMAT: Final[str] = "%Y%m%d_%H%M%S"
SESSION_JSON_INDENT: Final[int] = 2
SESSION_INITIAL_FRAME_COUNT: Final[int] = 0
SESSION_INITIAL_ALERT_COUNT: Final[int] = 0
ERROR_LOG_LEVEL: Final[str] = "ERROR"

# ---------------------------------------------------------------------------
# GUI
# ---------------------------------------------------------------------------
GUI_WINDOW_TITLE: Final[str] = "Driver Drowsiness Detection"
GUI_WINDOW_WIDTH: Final[int] = 1200
GUI_WINDOW_HEIGHT: Final[int] = 800
GUI_VIDEO_WIDTH: Final[int] = 640
GUI_VIDEO_HEIGHT: Final[int] = 480
GUI_GRAPH_HISTORY: Final[int] = 100
GUI_UPDATE_MS: Final[int] = 33
GUI_PAUSE_SLEEP_SEC: Final[float] = 0.033
GUI_GRAPH_FIGSIZE: Final[Tuple[float, float]] = (5.0, 2.5)
GUI_PANEL_PADX: Final[int] = 8
GUI_PANEL_PADY: Final[int] = 8
GUI_GRAPH_LINEWIDTH: Final[float] = 1.5
GUI_QUEUE_MAX_SIZE: Final[int] = 2
GUI_THREAD_JOIN_TIMEOUT_SEC: Final[float] = 3.0
GUI_LOG_LIST_HEIGHT: Final[int] = 8
GUI_STATS_REFRESH_MS: Final[int] = 500
GUI_EAR_SLIDER_MIN: Final[float] = 0.1
GUI_EAR_SLIDER_MAX: Final[float] = 0.45
GUI_MAR_SLIDER_MIN: Final[float] = 0.3
GUI_MAR_SLIDER_MAX: Final[float] = 0.9
GUI_SLIDER_RESOLUTION: Final[float] = 0.01
GUI_LABEL_STATUS: Final[str] = "Status"
GUI_LABEL_SESSION: Final[str] = "Session"
GUI_BTN_START: Final[str] = "Start"
GUI_BTN_STOP: Final[str] = "Stop"
GUI_BTN_PAUSE: Final[str] = "Pause"
GUI_BTN_RESUME: Final[str] = "Resume"
GUI_BTN_CALIBRATE: Final[str] = "Calibrate"
GUI_BTN_VIEW_LOGS: Final[str] = "View Logs"
GUI_CALIBRATION_PROMPT: Final[str] = "Look at the camera with eyes open for 5 seconds"
GUI_VIDEO_LABEL_WIDTH: Final[int] = 640
GUI_VIDEO_LABEL_HEIGHT: Final[int] = 480
GUI_GRAPH_EAR_COLOR: Final[str] = "#2ecc71"
GUI_GRAPH_MAR_COLOR: Final[str] = "#3498db"
GUI_STATUS_FONT_SIZE: Final[int] = 14

# ---------------------------------------------------------------------------
# Main entry
# ---------------------------------------------------------------------------
MAIN_EXIT_SUCCESS: Final[int] = 0
MAIN_EXIT_FAILURE: Final[int] = 1
MAIN_PROGRAM_NAME: Final[str] = "Driver Drowsiness Detection System"
HEADLESS_WINDOW_TITLE: Final[str] = "Drowsiness Monitor"
HEADLESS_QUIT_KEY_CHAR: Final[str] = "q"
HEADLESS_WAITKEY_DELAY_MS: Final[int] = 1
ADAPTIVE_FRAME_SKIP_DIVISOR: Final[int] = 2
FPS_CALC_BASE: Final[float] = 1.0
GLASSES_EAR_HISTORY_LEN: Final[int] = 30
GLASSES_EAR_VARIANCE_THRESHOLD: Final[float] = 0.0008
MAIN_ARG_DRIVER: Final[str] = "--driver"
MAIN_ARG_CAMERA: Final[str] = "--camera"
MAIN_ARG_NO_GUI: Final[str] = "--no-gui"
MAIN_ARG_TEST_VIDEO: Final[str] = "--test-video"

# ---------------------------------------------------------------------------
# Setup / environment
# ---------------------------------------------------------------------------
VENV_DIR_NAME: Final[str] = ".venv"
REQUIREMENTS_FILE: Final[str] = "requirements.txt"
PYTHON_MIN_VERSION: Final[Tuple[int, int]] = (3, 9)
MODEL_DOWNLOAD_CHUNK_SIZE: Final[int] = 8192
MODEL_DOWNLOAD_TIMEOUT_SEC: Final[int] = 120

# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
TEST_VIDEO_FILENAME: Final[str] = "sample_test.mp4"
TEST_VIDEO_PATH: Final[Path] = PROJECT_ROOT / "tests" / "fixtures" / TEST_VIDEO_FILENAME
TEST_EAR_TOLERANCE: Final[float] = 1e-4
TEST_MAR_TOLERANCE: Final[float] = 1e-4
TEST_INTEGRATION_MAX_FRAMES: Final[int] = 5
TEST_VIDEO_FRAME_COUNT: Final[int] = 10
TEST_VIDEO_FPS: Final[int] = 10
TEST_VIDEO_WIDTH: Final[int] = 640
TEST_VIDEO_HEIGHT: Final[int] = 480
TEST_EXPECTED_EAR_LEFT: Final[float] = 0.3
TEST_EXPECTED_EAR_BOTH: Final[float] = 0.3
TEST_EXPECTED_MAR: Final[float] = 0.6

# ---------------------------------------------------------------------------
# PyInstaller
# ---------------------------------------------------------------------------
PYINSTALLER_APP_NAME: Final[str] = "drowsiness_detector"
PYINSTALLER_CONSOLE: Final[bool] = True


def _load_dotenv(path: Path) -> None:
    """Load key=value pairs from a .env file into os.environ.

    Args:
        path: Path to the .env file.
    """
    if not path.is_file():
        return
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = value


_load_dotenv(ENV_FILE)


def _env_bool(key: str, default: bool) -> bool:
    """Parse a boolean environment variable.

    Args:
        key: Environment variable name.
        default: Value if unset or invalid.

    Returns:
        Parsed boolean.
    """
    raw = os.environ.get(key)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _env_float(key: str, default: float) -> float:
    """Parse a float environment variable.

    Args:
        key: Environment variable name.
        default: Value if unset or invalid.

    Returns:
        Parsed float.
    """
    raw = os.environ.get(key)
    if raw is None:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _env_int(key: str, default: int) -> int:
    """Parse an integer environment variable.

    Args:
        key: Environment variable name.
        default: Value if unset or invalid.

    Returns:
        Parsed integer.
    """
    raw = os.environ.get(key)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


@dataclass(frozen=True)
class EmailConfig:
    """SMTP email notification settings."""

    enabled: bool
    smtp_host: str
    smtp_port: int
    use_tls: bool
    username: str
    password: str
    sender: str
    recipient: str
    subject_prefix: str


@dataclass(frozen=True)
class RuntimeConfig:
    """Mutable-at-runtime settings loaded from environment and profiles."""

    ear_threshold: float
    mar_threshold: float
    camera_index: int
    driver_name: str
    log_level: str
    email: EmailConfig


def get_email_config() -> EmailConfig:
    """Build email configuration from environment variables.

    Returns:
        EmailConfig instance.
    """
    return EmailConfig(
        enabled=_env_bool("EMAIL_ENABLED", EMAIL_ENABLED_DEFAULT),
        smtp_host=os.environ.get("EMAIL_SMTP_HOST", ""),
        smtp_port=_env_int("EMAIL_SMTP_PORT", EMAIL_SMTP_PORT_DEFAULT),
        use_tls=_env_bool("EMAIL_USE_TLS", EMAIL_USE_TLS_DEFAULT),
        username=os.environ.get("EMAIL_USERNAME", ""),
        password=os.environ.get("EMAIL_PASSWORD", ""),
        sender=os.environ.get("EMAIL_SENDER", ""),
        recipient=os.environ.get("EMAIL_RECIPIENT", ""),
        subject_prefix=os.environ.get("EMAIL_SUBJECT_PREFIX", "[Drowsiness Alert]"),
    )


def get_runtime_config(
    driver_name: str = "default",
    ear_threshold: Optional[float] = None,
    mar_threshold: Optional[float] = None,
    camera_index: Optional[int] = None,
) -> RuntimeConfig:
    """Build runtime configuration with optional overrides.

    Args:
        driver_name: Driver profile name.
        ear_threshold: Override EAR threshold.
        mar_threshold: Override MAR threshold.
        camera_index: Override camera device index.

    Returns:
        RuntimeConfig instance.
    """
    return RuntimeConfig(
        ear_threshold=ear_threshold
        if ear_threshold is not None
        else _env_float("EAR_THRESHOLD", DEFAULT_EAR_THRESHOLD),
        mar_threshold=mar_threshold
        if mar_threshold is not None
        else _env_float("MAR_THRESHOLD", DEFAULT_MAR_THRESHOLD),
        camera_index=camera_index
        if camera_index is not None
        else _env_int("CAMERA_INDEX", DEFAULT_CAMERA_INDEX),
        driver_name=driver_name,
        log_level=os.environ.get("LOG_LEVEL", LOG_LEVEL_DEFAULT).upper(),
        email=get_email_config(),
    )


def ensure_directories() -> None:
    """Create required data, log, and asset directories if missing."""
    for directory in (
        ASSETS_DIR,
        DATA_DIR,
        MODELS_DIR,
        LOGS_DIR,
        SESSIONS_DIR,
        PROFILES_DIR,
        CALIBRATION_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)


def configure_logging(level: Optional[str] = None) -> None:
    """Configure root logging for the application.

    Args:
        level: Log level name; uses LOG_LEVEL env or default if None.
    """
    log_level = (level or os.environ.get("LOG_LEVEL", LOG_LEVEL_DEFAULT)).upper()
    numeric_level = getattr(logging, log_level, logging.INFO)
    logging.basicConfig(
        level=numeric_level,
        format=LOG_FORMAT,
        datefmt=LOG_DATE_FORMAT,
    )


ensure_directories()
