"""
YOLO11n + ByteTrack person detection and tracking pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from config import PERSON_CLASS_ID, YOLO_MODEL_NAME, YOLO_MODEL_PATH
import os


@dataclass
class TrackedPerson:
    """A single tracked person detection."""

    track_id: int
    bbox: tuple          # x1, y1, x2, y2
    confidence: float


class PersonTracker:
    """YOLO-based person detector with ByteTrack multi-object tracking."""

    def __init__(self) -> None:
        self._model = None
        self._ready = False
        self._error: Optional[str] = None

    @property
    def is_ready(self) -> bool:
        return self._ready

    @property
    def error_message(self) -> Optional[str]:
        return self._error

    def initialize(self) -> bool:
        """Load YOLO11n model. Returns True on success."""
        try:
            from ultralytics import YOLO

            model_path = YOLO_MODEL_PATH if os.path.exists(YOLO_MODEL_PATH) else YOLO_MODEL_NAME
            self._model = YOLO(model_path)
            self._ready = True
            self._error = None
            return True
        except Exception as exc:
            self._ready = False
            self._error = f"YOLO model loading failed: {exc}"
            return False

    def track(self, frame: np.ndarray) -> List[TrackedPerson]:
        """
        Run person detection + ByteTrack on a single BGR frame.
        Returns only class 'person' with valid track IDs.
        """
        if not self._ready or self._model is None:
            return []

        try:
            results = self._model.track(
                frame,
                persist=True,
                tracker="bytetrack.yaml",
                classes=[PERSON_CLASS_ID],
                verbose=False,
                conf=0.4,
            )
        except Exception:
            return []

        if not results:
            return []

        result = results[0]
        if result.boxes is None or len(result.boxes) == 0:
            return []

        persons: List[TrackedPerson] = []
        boxes = result.boxes
        for i in range(len(boxes)):
            track_id_tensor = boxes.id
            if track_id_tensor is None:
                continue

            track_id = int(track_id_tensor[i].item())
            conf = float(boxes.conf[i].item())
            x1, y1, x2, y2 = boxes.xyxy[i].cpu().numpy().astype(int)

            persons.append(
                TrackedPerson(
                    track_id=track_id,
                    bbox=(int(x1), int(y1), int(x2), int(y2)),
                    confidence=conf,
                )
            )
        return persons

    def reset(self) -> None:
        """Reset tracker state between camera sessions."""
        if self._model is not None:
            try:
                self._model.predictor = None
            except Exception:
                pass
