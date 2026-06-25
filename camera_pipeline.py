"""
Camera processing pipeline: YOLO + ByteTrack + InsightFace + identity.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np

from config import COLORS, FPS_SMOOTHING_ALPHA
from face_database import FaceDatabase
from face_recognition import FaceRecognitionEngine
from identity_manager import IdentityResult, TrackIdentityManager
from tracking import PersonTracker, TrackedPerson


@dataclass
class FrameStats:
    """Statistics produced for each processed frame."""

    fps: float
    total_persons: int
    known_persons: int
    unknown_persons: int


class CameraPipeline:
    """Orchestrates detection, tracking, recognition, and annotation."""

    def __init__(
        self,
        tracker: PersonTracker,
        face_engine: FaceRecognitionEngine,
        database: FaceDatabase,
        identity_manager: TrackIdentityManager,
    ) -> None:
        self.tracker = tracker
        self.face_engine = face_engine
        self.database = database
        self.identity_manager = identity_manager
        self._smoothed_fps = 0.0
        self._last_frame_time: Optional[float] = None

    def reset(self) -> None:
        self.tracker.reset()
        self.identity_manager.reset()
        self._smoothed_fps = 0.0
        self._last_frame_time = None

    def _update_fps(self) -> float:
        now = time.perf_counter()
        if self._last_frame_time is not None:
            dt = now - self._last_frame_time
            if dt > 0:
                instant_fps = 1.0 / dt
                if self._smoothed_fps == 0.0:
                    self._smoothed_fps = instant_fps
                else:
                    self._smoothed_fps = (
                        FPS_SMOOTHING_ALPHA * instant_fps
                        + (1.0 - FPS_SMOOTHING_ALPHA) * self._smoothed_fps
                    )
        self._last_frame_time = now
        return self._smoothed_fps

    def process_frame(self, frame: np.ndarray) -> Tuple[np.ndarray, FrameStats, List[IdentityResult]]:
        """
        Process one BGR frame.
        Returns (annotated_frame, stats, identity_results).
        """
        fps = self._update_fps()
        output = frame.copy()

        persons = self.tracker.track(frame)
        active_ids = {p.track_id for p in persons}
        self.identity_manager.prune_stale(active_ids)

        db_names, db_matrix = self.database.get_all_embeddings()
        identities: List[IdentityResult] = []

        for person in persons:
            x1, y1, x2, y2 = person.bbox
            faces = self.face_engine.detect_faces_in_crop(frame, x1, y1, x2, y2)

            embedding = None
            if len(faces) == 1:
                embedding = faces[0].embedding
            elif len(faces) > 1:
                # Pick largest face inside person box
                largest = max(faces, key=lambda f: f.face_width * f.face_height)
                embedding = largest.embedding

            identity = self.identity_manager.identify(
                person.track_id,
                embedding,
                db_names,
                db_matrix,
                person.confidence,
            )
            identities.append(identity)
            self._draw_person(output, person, identity)

        known = sum(1 for i in identities if i.is_known)
        unknown = len(identities) - known

        stats = FrameStats(
            fps=fps,
            total_persons=len(identities),
            known_persons=known,
            unknown_persons=unknown,
        )

        # Overlay FPS on camera window
        cv2.putText(
            output,
            f"FPS: {fps:.1f}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (205, 214, 244),
            2,
        )

        return output, stats, identities

    @staticmethod
    def _draw_person(
        frame: np.ndarray,
        person: TrackedPerson,
        identity: IdentityResult,
    ) -> None:
        """Draw a single person bounding box with identity label (no face box)."""
        x1, y1, x2, y2 = person.bbox
        color = COLORS["known_box"] if identity.is_known else COLORS["unknown_box"]

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        if identity.is_known:
            label = (
                f"{identity.name} | ID {identity.track_id} | "
                f"Conf {identity.confidence:.2f} | Sim {identity.similarity:.2f}"
            )
        else:
            sim_part = f" | Sim {identity.similarity:.2f}" if identity.similarity > 0 else ""
            label = f"Unknown | ID {identity.track_id} | Conf {identity.confidence:.2f}{sim_part}"

        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.55
        thickness = 2
        (tw, th), baseline = cv2.getTextSize(label, font, font_scale, thickness)

        label_y = max(y1 - 8, th + 8)
        cv2.rectangle(
            frame,
            (x1, label_y - th - 6),
            (x1 + tw + 8, label_y + baseline),
            color,
            -1,
        )
        cv2.putText(
            frame,
            label,
            (x1 + 4, label_y),
            font,
            font_scale,
            (255, 255, 255),
            thickness,
        )
