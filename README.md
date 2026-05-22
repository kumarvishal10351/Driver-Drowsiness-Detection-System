# Driver Drowsiness Detection System

A computer vision-based driver monitoring application that detects eye closure, yawning, and abnormal head pose to identify signs of drowsiness. The system supports both a Tkinter GUI dashboard and a headless console mode, with structured session summaries, CSV event logging, driver calibration profiles, and alert handling.

## Key features

- **Real-time drowsiness detection** using facial landmarks, EAR (eye aspect ratio), MAR (mouth aspect ratio), and head pose.
- **GUI dashboard** with live video preview, EAR/MAR graphs, session statistics, and threshold controls.
- **Headless mode** for console-only monitoring and automated deployments.
- **Driver calibration** to personalize thresholds and improve accuracy.
- **Persistent output** written to `data/logs/` and `data/sessions/`.
- **Sound and notification alerts** on warning and alert states.

## Repository structure

- `main.py` — application entrypoint and CLI.
- `setup_env.py` — environment setup tool for dependency installation and dlib model download.
- `config.py` — shared constants, paths, thresholds, and runtime configuration.
- `gui/` — Tkinter-based dashboard and UI logic.
- `core/` — drowsiness detection state machine and scoring logic.
- `calibration/` — driver baseline calibration and profile persistence.
- `logger/` — event logging and session summary export.
- `utils/` — helper modules for landmark detection, EAR/MAR calculations, and head pose estimation.
- `data/models/` — required dlib landmark model.
- `data/logs/` — per-frame CSV logs and error logs.
- `data/sessions/` — saved JSON summaries for monitoring sessions.
- `data/profiles/` — saved driver calibration profiles.

## Requirements

- Python 3.11+ recommended
- `opencv-python`
- `dlib`
- `numpy`
- `scipy`
- `pygame-ce`
- `matplotlib`
- `Pillow`
- `pytest` and `pytest-cov` for tests
- `pyinstaller` for packaging

Install dependencies using `requirements.txt`.

## Setup

Run the setup script from the project root:

```bash
cd "c:\Users\kumar\Desktop\Driver Drawsiness Detection System\drowsiness_detection"
python setup_env.py
```

This performs the following actions:

- creates a virtual environment (if missing)
- upgrades `pip`
- installs dependencies from `requirements.txt`
- downloads and extracts the dlib landmark model to `data/models/`

If you already have dependencies installed, you can skip venv creation or install steps using:

```bash
python setup_env.py --skip-venv
python setup_env.py --skip-install
```

## Running the application

### GUI mode

```bash
python main.py --driver <driver_name>
```

Example:

```bash
python main.py --driver alice
```

This opens the dashboard and starts live camera monitoring. Use the GUI controls to start, pause, stop, calibrate, and view logs.

### Headless mode

```bash
python main.py --no-gui --driver <driver_name> --camera 0
```

Example:

```bash
python main.py --no-gui --driver test --camera 0
```

### Test video input

You can analyze a video file instead of webcam input:

```bash
python main.py --driver test --test-video path/to/video.mp4
```

## Output locations

### Event logs

Frame-by-frame results are written to:

- `data/logs/events_YYYY-MM-DD.csv`

Each row includes:

- `timestamp`
- `ear`
- `mar`
- `pitch`
- `yaw`
- `roll`
- `state`
- `duration_sec`

### Error logs

Runtime errors and exceptions are written to:

- `data/logs/errors.log`

### Session summaries

Session-level summaries are saved as JSON files in:

- `data/sessions/<driver_name>_<timestamp>_session.json`

Each summary includes metrics such as frame count, warning/alert counts, average EAR, and peak drowsiness score.

### Driver calibration profiles

Personalized calibration profiles are stored in:

- `data/profiles/<driver_name>.json`

These files capture baseline EAR and threshold values for future runs.

## How it works

The app processes each frame via:

1. `utils/landmark_detector.py` detects faces and extracts 68 facial landmarks using dlib.
2. `utils/ear_calculator.py` computes eye aspect ratio (EAR).
3. `utils/mar_calculator.py` computes mouth aspect ratio (MAR).
4. `utils/head_pose_estimator.py` computes face orientation.
5. `core/drowsiness_detector.py` combines these metrics into a drowsiness score and state machine.
6. `logger/event_logger.py` records per-frame results.
7. `logger/session_manager.py` saves end-of-session summaries.

## Calibration

Use driver calibration to tune the EAR threshold for the specific driver:

1. Stop monitoring.
2. Click `Calibrate` in the GUI.
3. Follow the on-screen prompt and hold eyes open for 5 seconds.
4. The app saves a profile under `data/profiles/`.

When you rerun the app with the same `--driver` name, it automatically loads that profile.

## Testing

Run test coverage locally with:

```bash
pytest
```

## Notes

- The system requires `data/models/shape_predictor_68_face_landmarks.dat`.
- Use `--camera` to select a different webcam if the default device is unavailable.
- GUI mode offers live visualization; headless mode is best for console or automated analysis.

## Contact

For improvements or bug fixes, update the repository architecture with:

- separation of detection logic into `core/`
- clear logging and session persistence in `logger/`
- flexible UI in `gui/`
- dedicated calibration in `calibration/`

---

`Driver Drowsiness Detection System` is designed for reliable monitoring, traceable logging, and extensible calibration in both interactive and headless environments.
