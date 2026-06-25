"""
Application entry point – wires together all modules and runs the camera thread.
"""

from __future__ import annotations

import os
import sys
import threading
import traceback
from typing import Optional

import cv2
import numpy as np

from camera_pipeline import CameraPipeline, FrameStats
from config import CAMERA_HEIGHT, CAMERA_INDEX, CAMERA_WIDTH, MODELS_DIR
from emotion_detection import EmotionEngine, EmotionTrackManager
from face_database import DatabaseError, FaceDatabase
from face_enrollment import FaceEnrollment
from face_recognition import FaceRecognitionEngine
from gui import FaceTrackingGUI
from identity_manager import TrackIdentityManager
from tracking import PersonTracker


class Application:
    """Top-level controller for models, camera, and GUI."""

    def __init__(self) -> None:
        self.database = FaceDatabase()
        self.face_engine = FaceRecognitionEngine()
        self.tracker = PersonTracker()
        self.identity_manager = TrackIdentityManager(self.face_engine)
        self.emotion_engine = EmotionEngine()
        self.emotion_manager = EmotionTrackManager(self.emotion_engine)
        self.pipeline: Optional[CameraPipeline] = None
        self.enrollment = FaceEnrollment(self.database, self.face_engine)

        self._cap: Optional[cv2.VideoCapture] = None
        self._camera_thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._latest_frame: Optional[np.ndarray] = None
        self._latest_stats = FrameStats(fps=0.0, total_persons=0, known_persons=0, unknown_persons=0)
        self._frame_lock = threading.Lock()
        self._camera_running = False
        self._gui: Optional[FaceTrackingGUI] = None

    # ------------------------------------------------------------------
    # Initialization
    # ------------------------------------------------------------------
    def initialize(self) -> list:
        """Load models and database. Returns list of warning messages."""
        warnings: list = []
        os.makedirs(MODELS_DIR, exist_ok=True)

        try:
            self.database.load()
        except DatabaseError as exc:
            warnings.append(f"Database error: {exc}")

        if self.database.is_empty():
            warnings.append(
                "User database is empty. Use 'Add User' to enroll known persons."
            )

        if not self.face_engine.initialize():
            raise RuntimeError(self.face_engine.error_message or "InsightFace init failed.")

        if not self.tracker.initialize():
            raise RuntimeError(self.tracker.error_message or "YOLO init failed.")

        if not self.emotion_engine.initialize():
            warnings.append(
                f"Mood detection unavailable: {self.emotion_engine.error_message}. "
                "Tracking and recognition will still work."
            )

        self.pipeline = CameraPipeline(
            self.tracker,
            self.face_engine,
            self.database,
            self.identity_manager,
            self.emotion_engine if self.emotion_engine.is_ready else None,
            self.emotion_manager if self.emotion_engine.is_ready else None,
        )
        return warnings

    # ------------------------------------------------------------------
    # Camera control
    # ------------------------------------------------------------------
    def start_camera(self) -> bool:
        if self._camera_running:
            return True

        try:
            cap = cv2.VideoCapture(CAMERA_INDEX)
            if not cap.isOpened():
                return False

            cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
            self._cap = cap
            self._stop_event.clear()

            if self.pipeline:
                self.pipeline.reset()

            self._camera_running = True
            self._camera_thread = threading.Thread(target=self._camera_loop, daemon=True)
            self._camera_thread.start()
            return True
        except Exception:
            self._camera_running = False
            return False

    def stop_camera(self) -> None:
        self._stop_event.set()
        self._camera_running = False

        if self._camera_thread and self._camera_thread.is_alive():
            self._camera_thread.join(timeout=2.0)
        self._camera_thread = None

        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None

        if self.pipeline:
            self.pipeline.reset()

        with self._frame_lock:
            self._latest_frame = None
            self._latest_stats = FrameStats(
                fps=0.0, total_persons=0, known_persons=0, unknown_persons=0
            )

    def is_camera_running(self) -> bool:
        return self._camera_running

    def get_camera_frame(self) -> Optional[np.ndarray]:
        with self._frame_lock:
            return self._latest_frame.copy() if self._latest_frame is not None else None

    def get_stats(self) -> FrameStats:
        with self._frame_lock:
            return self._latest_stats

    def _camera_loop(self) -> None:
        """Background thread: capture frames and run the full pipeline."""
        while not self._stop_event.is_set():
            try:
                if self._cap is None or not self._cap.isOpened():
                    break

                ret, frame = self._cap.read()
                if not ret or frame is None:
                    continue

                if self.pipeline:
                    annotated, stats, _ = self.pipeline.process_frame(frame)
                else:
                    annotated, stats = frame, FrameStats(0, 0, 0, 0)

                with self._frame_lock:
                    self._latest_frame = annotated
                    self._latest_stats = stats

                if self._gui:
                    self._gui.root.after(
                        0,
                        lambda s=stats: self._gui.update_stats(
                            s.fps, s.known_persons, s.unknown_persons,
                            s.total_persons, "Running",
                        ),
                    )
            except Exception:
                continue

        self._camera_running = False

    # ------------------------------------------------------------------
    # Run
    # ------------------------------------------------------------------
    def run(self) -> None:
        try:
            warnings = self.initialize()
        except RuntimeError as exc:
            root = __import__("tkinter").Tk()
            root.withdraw()
            __import__("tkinter").messagebox.showerror("Startup Error", str(exc))
            root.destroy()
            return
        except Exception as exc:
            root = __import__("tkinter").Tk()
            root.withdraw()
            __import__("tkinter").messagebox.showerror(
                "Startup Error", f"Unexpected initialization error:\n{exc}"
            )
            root.destroy()
            return

        self._gui = FaceTrackingGUI(
            database=self.database,
            enrollment=self.enrollment,
            on_start_camera=self.start_camera,
            on_stop_camera=self.stop_camera,
            get_camera_frame=self.get_camera_frame,
            is_camera_running=self.is_camera_running,
        )

        for warning in warnings:
            self._gui.show_startup_warning("Notice", warning)

        self._gui.run()


def main() -> None:
    try:
        app = Application()
        app.run()
    except Exception:
        try:
            import tkinter as tk
            from tkinter import messagebox

            root = tk.Tk()
            root.withdraw()
            messagebox.showerror(
                "Fatal Error",
                f"An unexpected error occurred:\n{traceback.format_exc()}",
            )
            root.destroy()
        except Exception:
            print(traceback.format_exc(), file=sys.stderr)


if __name__ == "__main__":
    main()
