# -*- mode: python ; coding: utf-8 -*-
# ============================================================================
# PyInstaller spec — Driver Drowsiness Detection System
# ============================================================================
#
# BUILD INSTRUCTIONS
# ------------------
# Prerequisites:
#   pip install pyinstaller==6.11.1
#
# Windows:
#   pyinstaller drowsiness.spec
#
# Linux:
#   pyinstaller drowsiness.spec
#
# The output executable will be in:
#   dist/drowsiness_detector/drowsiness_detector.exe  (Windows)
#   dist/drowsiness_detector/drowsiness_detector      (Linux)
#
# NOTES
# -----
# * The dlib model (shape_predictor_68_face_landmarks.dat) must be downloaded
#   BEFORE building. Run `python setup_env.py --skip-venv` first.
# * The alert.wav sound asset is bundled from assets/.
# * config.py is bundled as a Python source alongside the executable.
# * At runtime, bundled data files are accessible via sys._MEIPASS when
#   frozen; config.py already uses Path(__file__).resolve().parent which
#   resolves correctly in both development and frozen modes.
# ============================================================================

from __future__ import annotations

import platform
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths relative to this spec file
# ---------------------------------------------------------------------------
SPEC_DIR = Path(SPECPATH)
PROJECT_ROOT = SPEC_DIR

ASSETS_DIR = PROJECT_ROOT / "assets"
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = DATA_DIR / "models"

DLIB_MODEL = MODELS_DIR / "shape_predictor_68_face_landmarks.dat"
ALERT_SOUND = ASSETS_DIR / "alert.wav"

# ---------------------------------------------------------------------------
# Data files to bundle
# ---------------------------------------------------------------------------
datas = []

# Alert sound
if ALERT_SOUND.is_file():
    datas.append((str(ALERT_SOUND), "assets"))

# Dlib 68-landmark model
if DLIB_MODEL.is_file():
    datas.append((str(DLIB_MODEL), str(Path("data") / "models")))

# .env file (optional — user may have credentials for email)
env_file = PROJECT_ROOT / ".env"
if env_file.is_file():
    datas.append((str(env_file), "."))

# Calibration profiles (bundle existing ones if any)
profiles_dir = DATA_DIR / "profiles"
if profiles_dir.is_dir() and any(profiles_dir.iterdir()):
    datas.append((str(profiles_dir), str(Path("data") / "profiles")))

# ---------------------------------------------------------------------------
# Hidden imports
# ---------------------------------------------------------------------------
# PyInstaller cannot always discover dynamically imported or lazy-loaded
# modules. Enumerate them explicitly.
hiddenimports = [
    # Application modules
    "config",
    "core",
    "core.drowsiness_detector",
    "utils",
    "utils.landmark_detector",
    "utils.ear_calculator",
    "utils.mar_calculator",
    "utils.head_pose_estimator",
    "alerts",
    "alerts.sound_alert",
    "alerts.visual_alert",
    "alerts.notification_alert",
    "logger",
    "logger.event_logger",
    "logger.session_manager",
    "gui",
    "gui.dashboard",
    "calibration",
    "calibration.calibrator",
    # Third-party backends that may be loaded dynamically
    "numpy",
    "numpy.core._methods",
    "numpy.lib.format",
    "cv2",
    "dlib",
    "scipy",
    "scipy.spatial",
    "scipy.spatial.distance",
    "pygame",
    "pygame.mixer",
    "PIL",
    "PIL.Image",
    "PIL.ImageTk",
    "matplotlib",
    "matplotlib.backends.backend_tkagg",
    "matplotlib.figure",
    "tkinter",
    "tkinter.ttk",
    "tkinter.messagebox",
    "tkinter.filedialog",
    # Standard library modules used dynamically
    "smtplib",
    "email",
    "email.mime",
    "email.mime.text",
    "email.mime.multipart",
    "csv",
    "json",
    "bz2",
    "logging.handlers",
]

# ---------------------------------------------------------------------------
# Excludes — not needed at runtime; shrink the bundle
# ---------------------------------------------------------------------------
excludes = [
    "pytest",
    "pytest_cov",
    "coverage",
    "py",
    "_pytest",
    "test",
    "tests",
    "unittest",
    "doctest",
    "pdb",
    "pydoc",
    "IPython",
    "jupyter",
    "notebook",
    "pyinstaller",
    "PyInstaller",
    "pip",
    "pkg_resources",
]

# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------
a = Analysis(
    [str(PROJECT_ROOT / "main.py")],
    pathex=[str(PROJECT_ROOT)],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
)

# ---------------------------------------------------------------------------
# PYZ — compressed Python archive
# ---------------------------------------------------------------------------
pyz = PYZ(a.pure)

# ---------------------------------------------------------------------------
# EXE
# ---------------------------------------------------------------------------
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="drowsiness_detector",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=True,                          # Console mode for logging output
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

# ---------------------------------------------------------------------------
# COLLECT — one-folder bundle
# ---------------------------------------------------------------------------
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name="drowsiness_detector",
)
