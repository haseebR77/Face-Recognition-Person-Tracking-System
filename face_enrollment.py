"""
Face enrollment workflow – collect samples and store averaged embedding.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Callable, List, Optional

import cv2
import numpy as np

from config import (
    CAMERA_HEIGHT,
    CAMERA_INDEX,
    CAMERA_WIDTH,
    ENROLLMENT_SAMPLES,
)
from face_database import FaceDatabase
from face_recognition import FaceRecognitionEngine


@dataclass
class EnrollmentProgress:
    """Snapshot of enrollment state for UI updates."""

    username: str
    samples_collected: int
    samples_target: int
    status_message: str
    warning: str
    frame: Optional[np.ndarray]
    finished: bool
    success: bool
    cancelled: bool


class FaceEnrollment:
    """Handles webcam-based face enrollment in a background thread."""

    def __init__(
        self,
        database: FaceDatabase,
        face_engine: FaceRecognitionEngine,
    ) -> None:
        self.database = database
        self.face_engine = face_engine
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._progress = EnrollmentProgress(
            username="",
            samples_collected=0,
            samples_target=ENROLLMENT_SAMPLES,
            status_message="Initializing...",
            warning="",
            frame=None,
            finished=False,
            success=False,
            cancelled=False,
        )
        self._lock = threading.Lock()

    def get_progress(self) -> EnrollmentProgress:
        with self._lock:
            return EnrollmentProgress(**vars(self._progress))

    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def cancel(self) -> None:
        self._stop_event.set()

    def start(
        self,
        username: str,
        on_complete: Optional[Callable[[bool, str], None]] = None,
    ) -> None:
        """Begin enrollment for *username* in a daemon thread."""
        if self.is_running():
            return

        self._stop_event.clear()
        with self._lock:
            self._progress = EnrollmentProgress(
                username=username,
                samples_collected=0,
                samples_target=ENROLLMENT_SAMPLES,
                status_message="Opening camera...",
                warning="",
                frame=None,
                finished=False,
                success=False,
                cancelled=False,
            )

        self._thread = threading.Thread(
            target=self._run_enrollment,
            args=(username, on_complete),
            daemon=True,
        )
        self._thread.start()

    def _update_progress(self, **kwargs) -> None:
        with self._lock:
            for key, value in kwargs.items():
                setattr(self._progress, key, value)

    def _run_enrollment(
        self,
        username: str,
        on_complete: Optional[Callable[[bool, str], None]],
    ) -> None:
        message = ""
        success = False

        try:
            cap = cv2.VideoCapture(CAMERA_INDEX)
            if not cap.isOpened():
                message = "Camera unavailable. Check your webcam connection."
                self._update_progress(
                    status_message=message, finished=True, success=False
                )
                if on_complete:
                    on_complete(False, message)
                return

            cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)

            embeddings: List[np.ndarray] = []
            self._update_progress(status_message="Collecting samples...")

            while len(embeddings) < ENROLLMENT_SAMPLES:
                if self._stop_event.is_set():
                    message = "Enrollment cancelled."
                    self._update_progress(
                        status_message=message,
                        finished=True,
                        success=False,
                        cancelled=True,
                    )
                    cap.release()
                    if on_complete:
                        on_complete(False, message)
                    return

                ret, frame = cap.read()
                if not ret or frame is None:
                    time.sleep(0.05)
                    continue

                display = frame.copy()
                faces = self.face_engine.detect_faces_full_frame(frame)
                face, warning = FaceRecognitionEngine.validate_single_face(faces)

                if warning:
                    self._update_progress(warning=warning, frame=display)
                else:
                    self._update_progress(warning="")
                    if face is not None:
                        embeddings.append(face.embedding.copy())
                        count = len(embeddings)
                        self._update_progress(
                            samples_collected=count,
                            status_message=f"Collecting samples... ({count}/{ENROLLMENT_SAMPLES})",
                        )
                        # Draw guide rectangle on preview (not saved as separate face box)
                        cv2.rectangle(
                            display,
                            (face.bbox[0], face.bbox[1]),
                            (face.bbox[2], face.bbox[3]),
                            (137, 180, 250),
                            2,
                        )

                cv2.putText(
                    display,
                    f"User: {username}  |  Samples: {len(embeddings)} / {ENROLLMENT_SAMPLES}",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (205, 214, 244),
                    2,
                )
                if warning:
                    cv2.putText(
                        display,
                        warning,
                        (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 0, 255),
                        2,
                    )

                self._update_progress(frame=display)
                time.sleep(0.08)

            cap.release()

            # Average and normalize embeddings
            stacked = np.stack(embeddings, axis=0)
            avg = np.mean(stacked, axis=0).astype(np.float32)
            norm = np.linalg.norm(avg)
            if norm > 1e-6:
                avg = avg / norm

            updated = self.database.add_user(username, avg, update=True)
            action = "updated" if updated else "enrolled"
            message = f"Successfully {action} user '{username}' with {ENROLLMENT_SAMPLES} samples."
            success = True
            self._update_progress(
                status_message=message,
                samples_collected=ENROLLMENT_SAMPLES,
                finished=True,
                success=True,
            )

        except ValueError as exc:
            message = str(exc)
            self._update_progress(status_message=message, finished=True, success=False)
        except Exception as exc:
            message = f"Enrollment error: {exc}"
            self._update_progress(status_message=message, finished=True, success=False)
        finally:
            if on_complete:
                on_complete(success, message)
