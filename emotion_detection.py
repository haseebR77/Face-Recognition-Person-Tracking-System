"""
Facial emotion / mood detection using HSEmotion ONNX model.
"""

from __future__ import annotations

import os
import urllib.request
from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, Optional, Tuple

import cv2
import numpy as np

from config import (
    EMOTION_MIN_CONFIDENCE,
    EMOTION_MODEL_NAME,
    EMOTION_SMOOTHING_FRAMES,
    MODELS_DIR,
)


# Raw model labels → user-friendly mood names
MOOD_LABELS = {
    "Anger": "Angry",
    "Contempt": "Contempt",
    "Disgust": "Disgust",
    "Fear": "Fearful",
    "Happiness": "Happy",
    "Neutral": "Neutral",
    "Sadness": "Sad",
    "Surprise": "Surprised",
}

# BGR colours for mood text on the video overlay
MOOD_COLORS = {
    "Angry": (68, 68, 239),
    "Happy": (80, 200, 120),
    "Sad": (200, 140, 60),
    "Neutral": (180, 180, 180),
    "Surprised": (0, 200, 255),
    "Fearful": (200, 100, 255),
    "Disgust": (60, 160, 60),
    "Contempt": (160, 160, 60),
    "Unknown": (140, 140, 140),
}

IDX_TO_CLASS = {
    0: "Anger",
    1: "Contempt",
    2: "Disgust",
    3: "Fear",
    4: "Happiness",
    5: "Neutral",
    6: "Sadness",
    7: "Surprise",
}


@dataclass
class MoodResult:
    mood: str
    confidence: float
    raw_emotion: str


class EmotionEngine:
    """ONNX-based facial emotion recogniser (HSEmotion enet_b0_8)."""

    MODEL_URL = (
        "https://github.com/HSE-asavchenko/face-emotion-recognition/raw/main/"
        "models/affectnet_emotions/onnx/{model}.onnx"
    )

    def __init__(self, model_name: str = EMOTION_MODEL_NAME) -> None:
        self.model_name = model_name
        self.img_size = 224
        self._session = None
        self._ready = False
        self._error: Optional[str] = None

    @property
    def is_ready(self) -> bool:
        return self._ready

    @property
    def error_message(self) -> Optional[str]:
        return self._error

    def _model_path(self) -> str:
        os.makedirs(MODELS_DIR, exist_ok=True)
        return os.path.join(MODELS_DIR, f"{self.model_name}.onnx")

    def _download_model(self, path: str) -> None:
        url = self.MODEL_URL.format(model=self.model_name)
        print(f"Downloading emotion model {self.model_name}...")
        urllib.request.urlretrieve(url, path)

    def initialize(self) -> bool:
        try:
            import onnxruntime as ort

            path = self._model_path()
            if not os.path.isfile(path):
                try:
                    self._download_model(path)
                except Exception as exc:
                    self._error = f"Emotion model download failed: {exc}"
                    return False

            self._session = ort.InferenceSession(
                path, providers=["CPUExecutionProvider"]
            )
            self._ready = True
            self._error = None
            return True
        except Exception as exc:
            self._ready = False
            self._error = f"Emotion model loading failed: {exc}"
            return False

    def _preprocess(self, face_bgr: np.ndarray) -> np.ndarray:
        """Normalise a BGR face crop for the ONNX model."""
        rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
        x = cv2.resize(rgb, (self.img_size, self.img_size)) / 255.0
        x[..., 0] = (x[..., 0] - 0.485) / 0.229
        x[..., 1] = (x[..., 1] - 0.456) / 0.224
        x[..., 2] = (x[..., 2] - 0.406) / 0.225
        return x.transpose(2, 0, 1).astype(np.float32)[np.newaxis, ...]

    @staticmethod
    def _softmax(scores: np.ndarray) -> np.ndarray:
        e = np.exp(scores - np.max(scores))
        return e / e.sum()

    def predict(self, face_bgr: np.ndarray) -> Tuple[MoodResult, np.ndarray]:
        """Run emotion inference. Returns (mood_result, 8-class probability vector)."""
        empty = MoodResult("Unknown", 0.0, "")
        zero_probs = np.zeros(8, dtype=np.float32)

        if not self._ready or self._session is None or face_bgr.size == 0:
            return empty, zero_probs

        try:
            h, w = face_bgr.shape[:2]
            if h < 20 or w < 20:
                return empty, zero_probs

            tensor = self._preprocess(face_bgr)
            scores = self._session.run(None, {"input": tensor})[0][0]
            probs = self._softmax(scores).astype(np.float32)
            idx = int(np.argmax(probs))
            raw = IDX_TO_CLASS.get(idx, "Neutral")
            conf = float(probs[idx])
            mood = MOOD_LABELS.get(raw, raw)
            return MoodResult(mood=mood, confidence=conf, raw_emotion=raw), probs
        except Exception:
            return empty, zero_probs


class EmotionTrackManager:
    """
    Smooths mood predictions per ByteTrack ID so labels don't flicker.
    Averages probability vectors over recent frames, then picks the top mood.
    """

    def __init__(
        self,
        engine: EmotionEngine,
        smoothing_frames: int = EMOTION_SMOOTHING_FRAMES,
        min_confidence: float = EMOTION_MIN_CONFIDENCE,
    ) -> None:
        self.engine = engine
        self.smoothing_frames = smoothing_frames
        self.min_confidence = min_confidence
        self._history: Dict[int, Deque[np.ndarray]] = {}
        self._last_result: Dict[int, MoodResult] = {}

    def reset(self) -> None:
        self._history.clear()
        self._last_result.clear()

    def prune_stale(self, active_track_ids: set) -> None:
        for tid in list(self._history.keys()):
            if tid not in active_track_ids:
                del self._history[tid]
                self._last_result.pop(tid, None)

    def update(self, track_id: int, face_bgr: np.ndarray) -> MoodResult:
        if not self.engine.is_ready:
            return MoodResult("Unknown", 0.0, "")

        instant, probs = self.engine.predict(face_bgr)

        if instant.confidence < self.min_confidence * 0.5:
            return self._last_result.get(track_id, MoodResult("Unknown", 0.0, ""))

        history = self._history.setdefault(track_id, deque(maxlen=self.smoothing_frames))
        history.append(probs)

        avg = np.mean(np.stack(list(history), axis=0), axis=0)
        best_idx = int(np.argmax(avg))
        conf = float(avg[best_idx])
        raw = IDX_TO_CLASS.get(best_idx, "Neutral")

        if conf < self.min_confidence:
            result = MoodResult("Unknown", conf, raw)
        else:
            result = MoodResult(
                mood=MOOD_LABELS.get(raw, raw),
                confidence=conf,
                raw_emotion=raw,
            )

        self._last_result[track_id] = result
        return result


def get_mood_color(mood: str) -> Tuple[int, int, int]:
    return MOOD_COLORS.get(mood, MOOD_COLORS["Unknown"])
