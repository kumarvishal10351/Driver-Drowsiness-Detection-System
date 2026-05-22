"""Tkinter dashboard with threaded video processing and live EAR/MAR graphs."""

from __future__ import annotations

import logging
import queue
import threading
import time
import tkinter as tk
from dataclasses import dataclass
from pathlib import Path
from tkinter import messagebox, scrolledtext, ttk
from typing import Final, List, Optional, Tuple

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from PIL import Image, ImageTk

from alerts.notification_alert import NotificationAlert
from alerts.sound_alert import SoundAlert, SoundAlertError
from calibration.calibrator import Calibrator, CalibrationError
from config import (
    CAMERA_HEIGHT,
    CAMERA_WIDTH,
    DEFAULT_CAMERA_INDEX,
    DEFAULT_EAR_THRESHOLD,
    DEFAULT_MAR_THRESHOLD,
    DLIB_MODEL_PATH,
    GUI_BTN_CALIBRATE,
    GUI_BTN_PAUSE,
    GUI_BTN_RESUME,
    GUI_BTN_START,
    GUI_BTN_STOP,
    GUI_BTN_VIEW_LOGS,
    GUI_CALIBRATION_PROMPT,
    GUI_EAR_SLIDER_MAX,
    GUI_EAR_SLIDER_MIN,
    GUI_GRAPH_EAR_COLOR,
    GUI_GRAPH_FIGSIZE,
    GUI_GRAPH_HISTORY,
    GUI_GRAPH_LINEWIDTH,
    GUI_GRAPH_MAR_COLOR,
    GUI_LABEL_SESSION,
    GUI_LABEL_STATUS,
    GUI_LOG_LIST_HEIGHT,
    GUI_MAR_SLIDER_MAX,
    GUI_MAR_SLIDER_MIN,
    GUI_PANEL_PADX,
    GUI_PANEL_PADY,
    GUI_PAUSE_SLEEP_SEC,
    GUI_QUEUE_MAX_SIZE,
    GUI_SLIDER_RESOLUTION,
    GUI_STATS_REFRESH_MS,
    GUI_STATUS_FONT_SIZE,
    GUI_THREAD_JOIN_TIMEOUT_SEC,
    GUI_UPDATE_MS,
    GUI_VIDEO_HEIGHT,
    GUI_VIDEO_LABEL_HEIGHT,
    GUI_VIDEO_LABEL_WIDTH,
    GUI_VIDEO_WIDTH,
    GUI_WINDOW_HEIGHT,
    GUI_WINDOW_TITLE,
    GUI_WINDOW_WIDTH,
    LOGS_DIR,
    STATE_ALERT,
    STATE_AWAKE,
    STATE_WARNING,
    VISUAL_COLOR_ALERT,
    VISUAL_COLOR_AWAKE,
    VISUAL_COLOR_WARNING,
    SESSIONS_DIR,
)
from core.drowsiness_detector import DrowsinessDetector, FrameAnalysisResult
from logger.event_logger import EventLogger
from logger.session_manager import SessionManager

logger: Final[logging.Logger] = logging.getLogger(__name__)


@dataclass(frozen=True)
class _UiUpdate:
    """Payload passed from video thread to GUI thread."""

    photo: ImageTk.PhotoImage
    result: FrameAnalysisResult
    session_text: str


class Dashboard:
    """Main GUI: live video, graphs, controls, logs, and calibration."""

    def __init__(
        self,
        driver_name: str = "default",
        camera_index: int = DEFAULT_CAMERA_INDEX,
        test_video: Optional[Path] = None,
    ) -> None:
        """Initialize dashboard.

        Args:
            driver_name: Driver profile name.
            camera_index: Webcam device index.
            test_video: Optional video file instead of camera.
        """
        self._driver_name = driver_name
        self._camera_index = camera_index
        self._test_video = test_video
        self._root = tk.Tk()
        self._root.title(GUI_WINDOW_TITLE)
        self._root.geometry(f"{GUI_WINDOW_WIDTH}x{GUI_WINDOW_HEIGHT}")

        self._update_queue: queue.Queue[_UiUpdate] = queue.Queue(
            maxsize=GUI_QUEUE_MAX_SIZE
        )
        self._running = threading.Event()
        self._paused = threading.Event()
        self._calibrating = threading.Event()
        self._video_thread: Optional[threading.Thread] = None
        self._photo_ref: Optional[ImageTk.PhotoImage] = None

        self._detector: Optional[DrowsinessDetector] = None
        self._landmark_detector: Optional[object] = None
        self._capture: Optional[object] = None
        self._sound_alert: Optional[SoundAlert] = None
        self._visual_alert: Optional[object] = None
        self._notification = NotificationAlert()
        self._event_logger: Optional[EventLogger] = None
        self._session_manager: Optional[SessionManager] = None
        self._calibrator = Calibrator()

        self._ear_history: List[float] = []
        self._mar_history: List[float] = []
        self._last_state: str = STATE_AWAKE

        self._status_var = tk.StringVar(value=STATE_AWAKE)
        self._session_var = tk.StringVar(value="Session: inactive")
        self._ear_threshold_var = tk.DoubleVar(value=DEFAULT_EAR_THRESHOLD)
        self._mar_threshold_var = tk.DoubleVar(value=DEFAULT_MAR_THRESHOLD)

        self._build_ui()
        self._load_driver_profile()
        self._schedule_poll()

    def run(self) -> None:
        """Start Tkinter main loop."""
        self._root.protocol("WM_DELETE_WINDOW", self._on_close)
        logger.info("Dashboard started for driver=%s", self._driver_name)
        self._root.mainloop()

    def _build_ui(self) -> None:
        """Construct all widgets."""
        main = ttk.Frame(self._root, padding=GUI_PANEL_PADX)
        main.pack(fill=tk.BOTH, expand=True)

        left = ttk.Frame(main)
        left.grid(row=0, column=0, sticky=tk.NSEW, padx=GUI_PANEL_PADX)

        self._video_label = ttk.Label(left)
        self._video_label.pack()

        controls = ttk.Frame(left)
        controls.pack(fill=tk.X, pady=GUI_PANEL_PADY)
        self._btn_start = ttk.Button(controls, text=GUI_BTN_START, command=self._on_start)
        self._btn_start.pack(side=tk.LEFT, padx=GUI_PANEL_PADX)
        self._btn_pause = ttk.Button(
            controls, text=GUI_BTN_PAUSE, command=self._on_pause, state=tk.DISABLED
        )
        self._btn_pause.pack(side=tk.LEFT, padx=GUI_PANEL_PADX)
        self._btn_stop = ttk.Button(
            controls, text=GUI_BTN_STOP, command=self._on_stop, state=tk.DISABLED
        )
        self._btn_stop.pack(side=tk.LEFT, padx=GUI_PANEL_PADX)
        self._btn_calibrate = ttk.Button(
            controls, text=GUI_BTN_CALIBRATE, command=self._on_calibrate
        )
        self._btn_calibrate.pack(side=tk.LEFT, padx=GUI_PANEL_PADX)

        right = ttk.Frame(main)
        right.grid(row=0, column=1, sticky=tk.NSEW, padx=GUI_PANEL_PADX)

        status_frame = ttk.LabelFrame(right, text=GUI_LABEL_STATUS, padding=GUI_PANEL_PADX)
        status_frame.pack(fill=tk.X, pady=GUI_PANEL_PADY)
        self._status_label = tk.Label(
            status_frame,
            textvariable=self._status_var,
            font=("", GUI_STATUS_FONT_SIZE, "bold"),
            fg=self._state_color_hex(STATE_AWAKE),
        )
        self._status_label.pack(anchor=tk.W)

        session_frame = ttk.LabelFrame(right, text=GUI_LABEL_SESSION, padding=GUI_PANEL_PADX)
        session_frame.pack(fill=tk.X, pady=GUI_PANEL_PADY)
        ttk.Label(session_frame, textvariable=self._session_var).pack(anchor=tk.W)

        thresh_frame = ttk.LabelFrame(right, text="Thresholds", padding=GUI_PANEL_PADX)
        thresh_frame.pack(fill=tk.X, pady=GUI_PANEL_PADY)
        ttk.Label(thresh_frame, text="EAR").pack(anchor=tk.W)
        self._ear_slider = ttk.Scale(
            thresh_frame,
            from_=GUI_EAR_SLIDER_MIN,
            to=GUI_EAR_SLIDER_MAX,
            variable=self._ear_threshold_var,
            orient=tk.HORIZONTAL,
            command=self._on_threshold_change,
        )
        self._ear_slider.pack(fill=tk.X)
        ttk.Label(thresh_frame, text="MAR").pack(anchor=tk.W)
        self._mar_slider = ttk.Scale(
            thresh_frame,
            from_=GUI_MAR_SLIDER_MIN,
            to=GUI_MAR_SLIDER_MAX,
            variable=self._mar_threshold_var,
            orient=tk.HORIZONTAL,
            command=self._on_threshold_change,
        )
        self._mar_slider.pack(fill=tk.X)

        graph_frame = ttk.LabelFrame(right, text="EAR / MAR", padding=GUI_PANEL_PADX)
        graph_frame.pack(fill=tk.BOTH, expand=True, pady=GUI_PANEL_PADY)
        self._figure = Figure(figsize=GUI_GRAPH_FIGSIZE, dpi=100)
        self._ax = self._figure.add_subplot(111)
        self._ax.set_ylim(GUI_EAR_SLIDER_MIN, GUI_MAR_SLIDER_MAX)
        self._ax.set_xlim(0, GUI_GRAPH_HISTORY)
        self._line_ear, = self._ax.plot([], [], color=GUI_GRAPH_EAR_COLOR, label="EAR", linewidth=GUI_GRAPH_LINEWIDTH)
        self._line_mar, = self._ax.plot([], [], color=GUI_GRAPH_MAR_COLOR, label="MAR", linewidth=GUI_GRAPH_LINEWIDTH)
        self._ax.legend(loc="upper right")
        self._canvas = FigureCanvasTkAgg(self._figure, master=graph_frame)
        self._canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        logs_frame = ttk.LabelFrame(right, text="Logs", padding=GUI_PANEL_PADX)
        logs_frame.pack(fill=tk.BOTH, expand=True, pady=GUI_PANEL_PADY)
        self._logs_list = tk.Listbox(logs_frame, height=GUI_LOG_LIST_HEIGHT)
        self._logs_list.pack(fill=tk.BOTH, expand=True, side=tk.LEFT)
        ttk.Button(
            logs_frame, text=GUI_BTN_VIEW_LOGS, command=self._on_view_log
        ).pack(side=tk.RIGHT, padx=GUI_PANEL_PADX)
        self._refresh_log_list()

        main.columnconfigure(0, weight=1)
        main.columnconfigure(1, weight=1)
        main.rowconfigure(0, weight=1)

    def _load_driver_profile(self) -> None:
        """Apply saved EAR/MAR thresholds if profile exists."""
        try:
            if self._calibrator.profile_exists(self._driver_name):
                profile = self._calibrator.load_profile(self._driver_name)
                self._ear_threshold_var.set(profile.ear_threshold)
                self._mar_threshold_var.set(profile.mar_threshold)
                if self._detector is not None:
                    self._detector.set_thresholds(
                        profile.ear_threshold,
                        profile.mar_threshold,
                    )
                logger.info("Loaded profile for %s", self._driver_name)
        except CalibrationError as exc:
            logger.warning("Profile load failed: %s", exc)

    def _on_start(self) -> None:
        """Start monitoring session and video thread."""
        if self._running.is_set():
            return
        if not DLIB_MODEL_PATH.is_file():
            messagebox.showerror("Error", f"Model missing: {DLIB_MODEL_PATH}")
            return

        self._ear_history.clear()
        self._mar_history.clear()
        self._running.set()
        self._paused.clear()

        self._detector = DrowsinessDetector(
            ear_threshold=self._ear_threshold_var.get(),
            mar_threshold=self._mar_threshold_var.get(),
            frame_size=(GUI_VIDEO_WIDTH, GUI_VIDEO_HEIGHT),
        )
        self._event_logger = EventLogger()
        self._session_manager = SessionManager()
        self._session_manager.start_session(self._driver_name)

        try:
            self._sound_alert = SoundAlert()
            self._sound_alert.initialize()
        except (SoundAlertError, OSError, RuntimeError) as exc:
            logger.warning("Sound alert unavailable: %s", exc)
            self._sound_alert = None

        self._btn_start.config(state=tk.DISABLED)
        self._btn_pause.config(state=tk.NORMAL)
        self._btn_stop.config(state=tk.NORMAL)

        self._video_thread = threading.Thread(
            target=self._video_loop,
            name="dashboard-video",
            daemon=True,
        )
        self._video_thread.start()

    def _on_pause(self) -> None:
        """Toggle pause/resume."""
        if not self._running.is_set():
            return
        if self._paused.is_set():
            self._paused.clear()
            self._btn_pause.config(text=GUI_BTN_PAUSE)
        else:
            self._paused.set()
            self._btn_pause.config(text=GUI_BTN_RESUME)

    def _on_stop(self) -> None:
        """Stop monitoring and release resources."""
        self._running.clear()
        self._paused.clear()
        if self._video_thread is not None and self._video_thread.is_alive():
            self._video_thread.join(timeout=GUI_THREAD_JOIN_TIMEOUT_SEC)
        self._video_thread = None
        self._release_resources()
        self._btn_start.config(state=tk.NORMAL)
        self._btn_pause.config(state=tk.DISABLED, text=GUI_BTN_PAUSE)
        self._btn_stop.config(state=tk.DISABLED)
        self._session_var.set("Session: inactive")
        self._status_var.set(STATE_AWAKE)
        self._update_status_color(STATE_AWAKE)

    def _on_calibrate(self) -> None:
        """Run 5-second open-eye calibration."""
        if self._running.is_set():
            messagebox.showinfo("Calibrate", "Stop monitoring before calibrating.")
            return
        messagebox.showinfo("Calibrate", GUI_CALIBRATION_PROMPT)
        self._calibrating.set()
        thread = threading.Thread(
            target=self._calibration_worker,
            name="dashboard-calibrate",
            daemon=True,
        )
        thread.start()

    def _calibration_worker(self) -> None:
        """Background calibration capture."""
        try:
            from utils.landmark_detector import LandmarkDetector

            with LandmarkDetector() as detector:
                capture = self._open_capture()
                if capture is None:
                    raise CalibrationError("Camera or video not available")
                try:
                    calibrator = Calibrator()
                    profile = calibrator.run_calibration(
                        capture, detector, self._driver_name
                    )
                    path = calibrator.save_profile(profile)
                    self._root.after(
                        0,
                        lambda: self._on_calibration_done(profile.ear_threshold, path),
                    )
                finally:
                    capture.release()
        except (CalibrationError, OSError, RuntimeError) as exc:
            self._root.after(0, lambda: messagebox.showerror("Calibration", str(exc)))
        finally:
            self._calibrating.clear()

    def _on_calibration_done(self, ear_threshold: float, path: Path) -> None:
        """Apply calibration result on GUI thread.

        Args:
            ear_threshold: Computed EAR threshold.
            path: Saved profile path.
        """
        self._ear_threshold_var.set(ear_threshold)
        if self._detector is not None:
            self._detector.set_thresholds(
                ear_threshold,
                self._mar_threshold_var.get(),
            )
        messagebox.showinfo("Calibration", f"Profile saved:\n{path}")

    def _on_threshold_change(self, _value: str) -> None:
        """Apply slider threshold changes to detector."""
        if self._detector is not None:
            self._detector.set_thresholds(
                self._ear_threshold_var.get(),
                self._mar_threshold_var.get(),
            )

    def _on_view_log(self) -> None:
        """Open selected log file in a popup."""
        selection = self._logs_list.curselection()
        if not selection:
            return
        path = Path(self._logs_list.get(selection[0]))
        if not path.is_file():
            return
        window = tk.Toplevel(self._root)
        window.title(path.name)
        text = scrolledtext.ScrolledText(window, width=80, height=24)
        text.pack(fill=tk.BOTH, expand=True)
        try:
            content = path.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            content = str(exc)
        text.insert(tk.END, content)
        text.config(state=tk.DISABLED)

    def _on_close(self) -> None:
        """Handle window close."""
        self._on_stop()
        self._root.destroy()

    def _schedule_poll(self) -> None:
        """Schedule periodic GUI updates from the video queue."""
        self._poll_queue()
        self._root.after(GUI_UPDATE_MS, self._schedule_poll)

    def _poll_queue(self) -> None:
        """Drain update queue and refresh widgets."""
        try:
            while True:
                update = self._update_queue.get_nowait()
                self._apply_update(update)
        except queue.Empty:
            pass

    def _apply_update(self, update: _UiUpdate) -> None:
        """Apply one UI update.

        Args:
            update: Frame and metrics payload.
        """
        self._photo_ref = update.photo
        self._video_label.configure(image=update.photo)
        result = update.result
        self._status_var.set(result.state)
        self._update_status_color(result.state)
        self._session_var.set(update.session_text)
        self._append_history(result.ear, result.mar)
        self._update_graph()

        if result.state != self._last_state:
            if self._sound_alert is not None:
                self._sound_alert.trigger_for_state(result.state)
            self._notification.notify_for_state(
                result.state,
                result.ear,
                result.mar,
                self._driver_name,
            )
            self._last_state = result.state

    def _append_history(self, ear: float, mar: float) -> None:
        """Append EAR/MAR to rolling history buffers.

        Args:
            ear: Current EAR.
            mar: Current MAR.
        """
        self._ear_history.append(ear)
        self._mar_history.append(mar)
        if len(self._ear_history) > GUI_GRAPH_HISTORY:
            self._ear_history = self._ear_history[-GUI_GRAPH_HISTORY:]
        if len(self._mar_history) > GUI_GRAPH_HISTORY:
            self._mar_history = self._mar_history[-GUI_GRAPH_HISTORY:]

    def _update_graph(self) -> None:
        """Redraw matplotlib EAR/MAR lines."""
        x_ear = list(range(len(self._ear_history)))
        x_mar = list(range(len(self._mar_history)))
        self._line_ear.set_data(x_ear, self._ear_history)
        self._line_mar.set_data(x_mar, self._mar_history)
        if self._ear_history or self._mar_history:
            self._ax.set_xlim(0, max(GUI_GRAPH_HISTORY, len(self._ear_history)))
        self._canvas.draw_idle()

    def _update_status_color(self, state: str) -> None:
        """Set status label color from state.

        Args:
            state: AWAKE, WARNING, or ALERT.
        """
        color = self._state_color_hex(state)
        self._status_label.configure(fg=color)

    @staticmethod
    def _state_color(state: str) -> Tuple[int, int, int]:
        """Map state to BGR tuple for OpenCV.

        Args:
            state: Drowsiness state.

        Returns:
            BGR color tuple.
        """
        if state == STATE_ALERT:
            return VISUAL_COLOR_ALERT
        if state == STATE_WARNING:
            return VISUAL_COLOR_WARNING
        return VISUAL_COLOR_AWAKE

    @staticmethod
    def _state_color_hex(state: str) -> str:
        """Map state to hex color for Tk labels.

        Args:
            state: Drowsiness state.

        Returns:
            Hex color string.
        """
        bgr = Dashboard._state_color(state)
        r, g, b = bgr[2], bgr[1], bgr[0]
        return f"#{r:02x}{g:02x}{b:02x}"

    def _get_visual_alert(self) -> object:
        """Lazy-load visual alert renderer (requires OpenCV).

        Returns:
            VisualAlert instance.
        """
        if self._visual_alert is None:
            from alerts.visual_alert import VisualAlert

            self._visual_alert = VisualAlert()
        return self._visual_alert

    def _session_stats_text(self) -> str:
        """Build session stats line for display.

        Returns:
            Formatted session summary.
        """
        if self._session_manager is None or not self._session_manager.is_active:
            return "Session: inactive"
        stats = self._session_manager.stats
        if stats is None:
            return "Session: active"
        return (
            f"Frames: {stats.frame_count}  Alerts: {stats.alert_count}  "
            f"Avg EAR: {stats.avg_ear:.3f}  Peak score: {stats.peak_drowsiness_score:.3f}"
        )

    def _video_loop(self) -> None:
        """Capture and analyze frames until stopped."""
        try:
            import cv2
            from utils.landmark_detector import LandmarkDetector

            with LandmarkDetector() as landmark_detector:
                self._landmark_detector = landmark_detector
                capture = self._open_capture()
                if capture is None:
                    logger.error("Failed to open video source")
                    self._root.after(
                        0,
                        lambda: messagebox.showerror("Error", "Camera/video not found"),
                    )
                    self._running.clear()
                    return
                self._capture = capture

                while self._running.is_set():
                    if self._paused.is_set():
                        time.sleep(GUI_PAUSE_SLEEP_SEC)
                        continue
                    success, frame = capture.read()
                    if not success or frame is None:
                        continue

                    frame = cv2.resize(frame, (GUI_VIDEO_WIDTH, GUI_VIDEO_HEIGHT))
                    landmarks = landmark_detector.detect_landmarks(frame)
                    if self._detector is None:
                        continue

                    result = self._detector.analyze(
                        landmarks,
                        (GUI_VIDEO_WIDTH, GUI_VIDEO_HEIGHT),
                    )
                    annotated = self._get_visual_alert().render(frame, result, landmarks)

                    if self._event_logger is not None:
                        self._event_logger.log_frame_result(result)
                    if self._session_manager is not None:
                        self._session_manager.record_frame_result(result)

                    rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
                    image = Image.fromarray(rgb).resize(
                        (GUI_VIDEO_LABEL_WIDTH, GUI_VIDEO_LABEL_HEIGHT)
                    )
                    photo = ImageTk.PhotoImage(image=image)
                    update = _UiUpdate(
                        photo=photo,
                        result=result,
                        session_text=self._session_stats_text(),
                    )
                    try:
                        self._update_queue.put_nowait(update)
                    except queue.Full:
                        try:
                            self._update_queue.get_nowait()
                        except queue.Empty:
                            pass
                        self._update_queue.put_nowait(update)

                capture.release()
                self._capture = None
        except ImportError as exc:
            logger.error("OpenCV or dlib required for video: %s", exc)
            self._root.after(
                0,
                lambda: messagebox.showerror("Error", f"Missing dependency: {exc}"),
            )
        except (OSError, RuntimeError, ValueError) as exc:
            logger.exception("Video loop error: %s", exc)
            if self._event_logger is not None:
                self._event_logger.log_error("Video loop failure", exc)
        finally:
            self._landmark_detector = None

    def _open_capture(self) -> Optional[object]:
        """Open camera or test video capture.

        Returns:
            cv2.VideoCapture or None.
        """
        import cv2

        if self._test_video is not None:
            capture = cv2.VideoCapture(str(self._test_video))
        else:
            capture = cv2.VideoCapture(self._camera_index)
        if capture is not None and capture.isOpened():
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
            return capture
        if capture is not None:
            capture.release()
        return None

    def _release_resources(self) -> None:
        """Close loggers, session, and alerts."""
        if self._session_manager is not None and self._session_manager.is_active:
            self._session_manager.end_session()
        if self._event_logger is not None:
            self._event_logger.close()
            self._event_logger = None
        if self._sound_alert is not None:
            self._sound_alert.close()
            self._sound_alert = None
        self._notification.close()
        self._session_manager = None
        self._detector = None

    def _refresh_log_list(self) -> None:
        """Populate logs listbox with CSV and session files."""
        self._logs_list.delete(0, tk.END)
        paths: List[Path] = []
        if LOGS_DIR.is_dir():
            paths.extend(sorted(LOGS_DIR.glob("*.csv"), reverse=True))
            paths.extend(sorted(LOGS_DIR.glob("*.log"), reverse=True))
        if SESSIONS_DIR.is_dir():
            paths.extend(sorted(SESSIONS_DIR.glob("*.json"), reverse=True))
        for path in paths[: GUI_LOG_LIST_HEIGHT * 2]:
            self._logs_list.insert(tk.END, str(path))
