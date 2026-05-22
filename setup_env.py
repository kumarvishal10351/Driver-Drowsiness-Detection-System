"""Environment setup: virtualenv, dependencies, and dlib model download."""

from __future__ import annotations

import bz2
import logging
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Final, List

from config import (
    DLIB_MODEL_FILENAME,
    DLIB_MODEL_PATH,
    DLIB_MODEL_URL,
    MODEL_DOWNLOAD_CHUNK_SIZE,
    MODEL_DOWNLOAD_TIMEOUT_SEC,
    MODELS_DIR,
    PROJECT_ROOT,
    PYTHON_MIN_VERSION,
    REQUIREMENTS_FILE,
    VENV_DIR_NAME,
    configure_logging,
    ensure_directories,
)

logger: Final[logging.Logger] = logging.getLogger(__name__)


def _check_python_version() -> None:
    """Verify the interpreter meets the minimum Python version.

    Raises:
        RuntimeError: If Python version is below minimum.
    """
    if sys.version_info < PYTHON_MIN_VERSION:
        major, minor = PYTHON_MIN_VERSION
        raise RuntimeError(
            f"Python {major}.{minor}+ required; found {sys.version_info.major}."
            f"{sys.version_info.minor}"
        )


def _venv_python(venv_dir: Path) -> Path:
    """Return the Python executable path inside a virtual environment.

    Args:
        venv_dir: Virtual environment root directory.

    Returns:
        Path to the venv Python executable.
    """
    if sys.platform == "win32":
        return venv_dir / "Scripts" / "python.exe"
    return venv_dir / "bin" / "python"


def create_venv(venv_dir: Path) -> Path:
    """Create a virtual environment if it does not exist.

    Args:
        venv_dir: Target directory for the venv.

    Returns:
        Path to the venv Python executable.
    """
    python_exe = _venv_python(venv_dir)
    if python_exe.is_file():
        logger.info("Virtual environment already exists: %s", venv_dir)
        return python_exe

    logger.info("Creating virtual environment at %s", venv_dir)
    subprocess.run(
        [sys.executable, "-m", "venv", str(venv_dir)],
        check=True,
        cwd=str(PROJECT_ROOT),
    )
    if not python_exe.is_file():
        raise RuntimeError(f"venv creation failed; missing {python_exe}")
    return python_exe


def install_requirements(python_exe: Path) -> None:
    """Install pinned dependencies from requirements.txt.

    Args:
        python_exe: Python interpreter to use for pip.

    Raises:
        subprocess.CalledProcessError: If pip install fails.
    """
    requirements = PROJECT_ROOT / REQUIREMENTS_FILE
    if not requirements.is_file():
        raise FileNotFoundError(f"Missing requirements file: {requirements}")

    logger.info("Upgrading pip")
    subprocess.run(
        [str(python_exe), "-m", "pip", "install", "--upgrade", "pip"],
        check=True,
        cwd=str(PROJECT_ROOT),
    )
    logger.info("Installing requirements from %s", requirements)
    subprocess.run(
        [str(python_exe), "-m", "pip", "install", "-r", str(requirements)],
        check=True,
        cwd=str(PROJECT_ROOT),
    )


def _download_file(url: str, destination: Path) -> None:
    """Download a file from URL to destination.

    Args:
        url: Remote file URL.
        destination: Local output path.

    Raises:
        urllib.error.URLError: On network failure.
        OSError: On write failure.
    """
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp_path = destination.with_suffix(destination.suffix + ".part")
    logger.info("Downloading %s -> %s", url, destination)
    request = urllib.request.Request(url, headers={"User-Agent": "drowsiness-setup/1.0"})
    with urllib.request.urlopen(request, timeout=MODEL_DOWNLOAD_TIMEOUT_SEC) as response:
        with temp_path.open("wb") as handle:
            while True:
                chunk = response.read(MODEL_DOWNLOAD_CHUNK_SIZE)
                if not chunk:
                    break
                handle.write(chunk)
    temp_path.replace(destination)


def _decompress_bz2(source: Path, destination: Path) -> None:
    """Decompress a .bz2 archive to destination.

    Args:
        source: Compressed file path.
        destination: Output file path.
    """
    logger.info("Decompressing %s", source)
    with bz2.open(source, "rb") as compressed:
        data = compressed.read()
    destination.write_bytes(data)


def download_dlib_model(force: bool = False) -> Path:
    """Download and extract the dlib 68-point face landmark model.

    Args:
        force: Re-download even if model already exists.

    Returns:
        Path to the extracted .dat model file.

    Raises:
        urllib.error.URLError: If download fails.
        RuntimeError: If extraction fails.
    """
    if DLIB_MODEL_PATH.is_file() and not force:
        logger.info("Dlib model already present: %s", DLIB_MODEL_PATH)
        return DLIB_MODEL_PATH

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    bz2_path = MODELS_DIR / f"{DLIB_MODEL_FILENAME}.bz2"

    if not bz2_path.is_file() or force:
        try:
            _download_file(DLIB_MODEL_URL, bz2_path)
        except urllib.error.URLError as exc:
            logger.error("Failed to download dlib model: %s", exc)
            raise

    _decompress_bz2(bz2_path, DLIB_MODEL_PATH)
    if not DLIB_MODEL_PATH.is_file():
        raise RuntimeError(f"Model extraction failed: {DLIB_MODEL_PATH}")

    logger.info("Dlib model ready at %s", DLIB_MODEL_PATH)
    return DLIB_MODEL_PATH


def setup(
    skip_venv: bool = False,
    skip_install: bool = False,
    skip_model: bool = False,
    force_model: bool = False,
) -> List[str]:
    """Run full environment setup.

    Args:
        skip_venv: Do not create a virtual environment.
        skip_install: Do not pip install requirements.
        skip_model: Do not download the dlib model.
        force_model: Force re-download of the dlib model.

    Returns:
        List of status messages for callers (e.g. CLI).
    """
    messages: List[str] = []
    _check_python_version()
    ensure_directories()

    python_exe = Path(sys.executable)
    venv_dir = PROJECT_ROOT / VENV_DIR_NAME

    if not skip_venv:
        python_exe = create_venv(venv_dir)
        messages.append(f"venv: {venv_dir}")

    if not skip_install:
        install_requirements(python_exe)
        messages.append("dependencies: installed")

    if not skip_model:
        model_path = download_dlib_model(force=force_model)
        messages.append(f"model: {model_path}")

    return messages


def main() -> int:
    """CLI entry point for setup_env.py.

    Returns:
        Exit code (0 success, 1 failure).
    """
    import argparse

    parser = argparse.ArgumentParser(description="Setup drowsiness detection environment")
    parser.add_argument("--skip-venv", action="store_true", help="Skip venv creation")
    parser.add_argument("--skip-install", action="store_true", help="Skip pip install")
    parser.add_argument("--skip-model", action="store_true", help="Skip model download")
    parser.add_argument("--force-model", action="store_true", help="Re-download dlib model")
    args = parser.parse_args()

    configure_logging()
    try:
        results = setup(
            skip_venv=args.skip_venv,
            skip_install=args.skip_install,
            skip_model=args.skip_model,
            force_model=args.force_model,
        )
        for item in results:
            logger.info("Setup complete: %s", item)
        return 0
    except (subprocess.CalledProcessError, urllib.error.URLError, OSError, RuntimeError) as exc:
        logger.exception("Setup failed: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
