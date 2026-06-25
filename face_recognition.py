"""
InsightFace-based face detection and embedding extraction.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np

from config import INSIGHTFACE_MODEL, MIN_FACE_SIZE


@dataclass
class FaceResult:
    """Single detected face within a person crop."""

    bbox: Tuple[int, int, int, int]   # x1, y1, x2, y2 (absolute in full frame)
    embedding: np.ndarray
    confidence: float
    face_width: int
    face_height: int


class FaceRecognitionEngine:
    """Wraps InsightFace for detection and embedding generation."""

    def __init__(self) -> None:
        self._app = None
        self._ready = False
        self._error: Optional[str] = None

    @property
    def is_ready(self) -> bool:
        return self._ready

    @property
    def error_message(self) -> Optional[str]:
        return self._error

    def initialize(self) -> bool:
        """Load InsightFace buffalo_l model. Returns True on success."""
        try:
            from insightface.app import FaceAnalysis

            self._app = FaceAnalysis(name=INSIGHTFACE_MODEL)
            # Try GPU first, fall back to CPU
            for ctx_id in (0, -1):
                try:
                    self._app.prepare(ctx_id=ctx_id, det_size=(640, 640))
                    self._ready = True
                    self._error = None
                    return True
                except Exception:
                    if ctx_id == -1:
                        raise
            return False
        except Exception as exc:
            self._ready = False
            self._error = f"InsightFace model loading failed: {exc}"
            return False

    def detect_faces_in_crop(
        self,
        frame: np.ndarray,
        crop_x1: int,
        crop_y1: int,
        crop_x2: int,
        crop_y2: int,
    ) -> List[FaceResult]:
        """
        Detect faces inside a person bounding-box crop.
        Returns face results with coordinates mapped back to the full frame.
        """
        if not self._ready or self._app is None:
            return []

        h, w = frame.shape[:2]
        x1 = max(0, crop_x1)
        y1 = max(0, crop_y1)
        x2 = min(w, crop_x2)
        y2 = min(h, crop_y2)

        if x2 <= x1 or y2 <= y1:
            return []

        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return []

        try:
            faces = self._app.get(crop)
        except Exception:
            return []

        results: List[FaceResult] = []
        for face in faces:
            fx1, fy1, fx2, fy2 = face.bbox.astype(int)
            abs_x1 = x1 + fx1
            abs_y1 = y1 + fy1
            abs_x2 = x1 + fx2
            abs_y2 = y1 + fy2
            fw = abs_x2 - abs_x1
            fh = abs_y2 - abs_y1

            emb = getattr(face, "normed_embedding", None)
            if emb is None:
                emb = face.embedding
                norm = np.linalg.norm(emb)
                if norm > 1e-6:
                    emb = emb / norm

            det_score = float(getattr(face, "det_score", 0.0))
            results.append(
                FaceResult(
                    bbox=(abs_x1, abs_y1, abs_x2, abs_y2),
                    embedding=np.asarray(emb, dtype=np.float32),
                    confidence=det_score,
                    face_width=fw,
                    face_height=fh,
                )
            )
        return results

    def detect_faces_full_frame(self, frame: np.ndarray) -> List[FaceResult]:
        """Detect all faces in the full camera frame (used during enrollment)."""
        if not self._ready or self._app is None:
            return []

        try:
            faces = self._app.get(frame)
        except Exception:
            return []

        results: List[FaceResult] = []
        for face in faces:
            fx1, fy1, fx2, fy2 = face.bbox.astype(int)
            fw = fx2 - fx1
            fh = fy2 - fy1

            emb = getattr(face, "normed_embedding", None)
            if emb is None:
                emb = face.embedding
                norm = np.linalg.norm(emb)
                if norm > 1e-6:
                    emb = emb / norm

            det_score = float(getattr(face, "det_score", 0.0))
            results.append(
                FaceResult(
                    bbox=(fx1, fy1, fx2, fy2),
                    embedding=np.asarray(emb, dtype=np.float32),
                    confidence=det_score,
                    face_width=fw,
                    face_height=fh,
                )
            )
        return results

    @staticmethod
    def validate_single_face(faces: List[FaceResult]) -> Tuple[Optional[FaceResult], str]:
        """
        Validate enrollment face constraints.
        Returns (face_or_none, warning_message).
        """
        if not faces:
            return None, "No face detected. Please face the camera."

        if len(faces) > 1:
            return None, "Multiple faces detected. Only one person allowed."

        face = faces[0]
        if face.face_width < MIN_FACE_SIZE or face.face_height < MIN_FACE_SIZE:
            return (
                None,
                f"Face too small ({face.face_width}x{face.face_height}px). "
                f"Move closer (min {MIN_FACE_SIZE}px).",
            )
        return face, ""

    @staticmethod
    def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
        a = a.flatten().astype(np.float32)
        b = b.flatten().astype(np.float32)
        denom = np.linalg.norm(a) * np.linalg.norm(b)
        if denom < 1e-6:
            return 0.0
        return float(np.dot(a, b) / denom)

    def match_embedding(
        self,
        query: np.ndarray,
        db_names: List[str],
        db_matrix: np.ndarray,
        threshold: float,
        margin: float,
    ) -> Tuple[Optional[str], float]:
        """
        Find best match in database with margin-based rejection.
        Returns (name_or_none, similarity).
        """
        if len(db_names) == 0 or db_matrix.shape[0] == 0:
            return None, 0.0

        query = query.flatten().astype(np.float32)
        norm = np.linalg.norm(query)
        if norm > 1e-6:
            query = query / norm

        similarities = db_matrix @ query
        best_idx = int(np.argmax(similarities))
        best_sim = float(similarities[best_idx])

        if best_sim < threshold:
            return None, best_sim

        # Stricter matching: require margin over second-best
        if len(similarities) > 1:
            sorted_sims = np.sort(similarities)[::-1]
            second_best = float(sorted_sims[1])
            if best_sim - second_best < margin:
                return None, best_sim

        return db_names[best_idx], best_sim
