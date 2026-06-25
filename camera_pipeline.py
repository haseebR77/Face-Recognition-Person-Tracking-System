"""
Camera processing pipeline: YOLO + ByteTrack + InsightFace + identity + mood.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np

from config import COLORS, FPS_SMOOTHING_ALPHA
from emotion_detection import EmotionEngine, EmotionTrackManager, MoodResult, get_mood_color
from face_database import FaceDatabase
from face_recognition import FaceRecognitionEngine, FaceResult
from identity_manager import IdentityResult, TrackIdentityManager
from tracking import PersonTracker, TrackedPerson


@dataclass
class FrameStats:
    """Statistics produced for each processed frame."""

    fps: float
    total_persons: int
    known_persons: int
    unknown_persons: int


@dataclass
class TrackedPersonResult:
    """Combined identity and mood for one tracked person."""

    identity: IdentityResult
    mood: MoodResult


class CameraPipeline:
    """Orchestrates detection, tracking, recognition, mood analysis, and annotation."""

    def __init__(
        self,
        tracker: PersonTracker,
        face_engine: FaceRecognitionEngine,
        database: FaceDatabase,
        identity_manager: TrackIdentityManager,
        emotion_engine: Optional[EmotionEngine] = None,
        emotion_manager: Optional[EmotionTrackManager] = None,
    ) -> None:
        self.tracker = tracker
        self.face_engine = face_engine
        self.database = database
        self.identity_manager = identity_manager
        self.emotion_engine = emotion_engine
        self.emotion_manager = emotion_manager
        self._smoothed_fps = 0.0
        self._last_frame_time: Optional[float] = None

    def reset(self) -> None:
        self.tracker.reset()
        self.identity_manager.reset()
        if self.emotion_manager:
            self.emotion_manager.reset()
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

    @staticmethod
    def _pick_face(faces: List[FaceResult]) -> Optional[FaceResult]:
        if not faces:
            return None
        if len(faces) == 1:
            return faces[0]
        return max(faces, key=lambda f: f.face_width * f.face_height)

    @staticmethod
    def _crop_face(frame: np.ndarray, face: FaceResult) -> np.ndarray:
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = face.bbox
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        return frame[y1:y2, x1:x2]

    def process_frame(
        self, frame: np.ndarray
    ) -> Tuple[np.ndarray, FrameStats, List[TrackedPersonResult]]:
        """Process one BGR frame."""
        fps = self._update_fps()
        output = frame.copy()

        persons = self.tracker.track(frame)
        active_ids = {p.track_id for p in persons}
        self.identity_manager.prune_stale(active_ids)
        if self.emotion_manager:
            self.emotion_manager.prune_stale(active_ids)

        db_names, db_matrix = self.database.get_all_embeddings()
        results: List[TrackedPersonResult] = []

        for person in persons:
            x1, y1, x2, y2 = person.bbox
            faces = self.face_engine.detect_faces_in_crop(frame, x1, y1, x2, y2)
            best_face = self._pick_face(faces)

            embedding = best_face.embedding if best_face is not None else None
            identity = self.identity_manager.identify(
                person.track_id,
                embedding,
                db_names,
                db_matrix,
                person.confidence,
            )

            mood = MoodResult("Unknown", 0.0, "")
            if best_face is not None and self.emotion_manager is not None:
                face_crop = self._crop_face(frame, best_face)
                mood = self.emotion_manager.update(person.track_id, face_crop)

            person_result = TrackedPersonResult(identity=identity, mood=mood)
            results.append(person_result)
            self._draw_person(output, person, person_result)

        known = sum(1 for r in results if r.identity.is_known)
        unknown = len(results) - known

        stats = FrameStats(
            fps=fps,
            total_persons=len(results),
            known_persons=known,
            unknown_persons=unknown,
        )

        cv2.putText(
            output,
            f"FPS: {fps:.1f}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (205, 214, 244),
            2,
        )

        return output, stats, results

    @staticmethod
    def _draw_label(
        frame: np.ndarray,
        text: str,
        x: int,
        y: int,
        bg_color: tuple,
        font_scale: float = 0.52,
    ) -> int:
        """Draw a filled label bar. Returns the y position used."""
        font = cv2.FONT_HERSHEY_SIMPLEX
        thickness = 2
        (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)
        label_y = max(y, th + 8)

        cv2.rectangle(
            frame,
            (x, label_y - th - 6),
            (x + tw + 10, label_y + baseline + 2),
            bg_color,
            -1,
        )
        cv2.putText(
            frame, text, (x + 5, label_y),
            font, font_scale, (255, 255, 255), thickness,
        )
        return label_y - th - 10

    def _draw_person(
        self,
        frame: np.ndarray,
        person: TrackedPerson,
        result: TrackedPersonResult,
    ) -> None:
        """Draw person bounding box with identity + mood labels (no face box)."""
        x1, y1, x2, y2 = person.bbox
        identity = result.identity
        mood = result.mood

        color = COLORS["known_box"] if identity.is_known else COLORS["unknown_box"]
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        if identity.is_known:
            line1 = (
                f"{identity.name} | ID {identity.track_id} | "
                f"Conf {identity.confidence:.2f} | Sim {identity.similarity:.2f}"
            )
        else:
            sim_part = f" | Sim {identity.similarity:.2f}" if identity.similarity > 0 else ""
            line1 = f"Unknown | ID {identity.track_id} | Conf {identity.confidence:.2f}{sim_part}"

        label_bottom = y1 - 8
        label_bottom = self._draw_label(frame, line1, x1, label_bottom, color)

        if mood.mood != "Unknown" or mood.confidence > 0:
            conf_pct = int(mood.confidence * 100)
            line2 = f"Mood: {mood.mood} ({conf_pct}%)"
            mood_color = get_mood_color(mood.mood)
            self._draw_label(frame, line2, x1, label_bottom, mood_color, font_scale=0.48)
