"""
Per-track identity confirmation with fast confirmation logic.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import numpy as np

from config import (
    COSINE_SIMILARITY_THRESHOLD,
    REQUIRED_CONFIRMATIONS,
    SIMILARITY_MARGIN,
)
from face_recognition import FaceRecognitionEngine


@dataclass
class IdentityResult:
    """Recognition outcome for one tracked person."""

    name: str                     # "Unknown" or known username
    track_id: int
    confidence: float             # detection confidence
    similarity: float             # face match similarity (0 if unknown)
    is_known: bool


@dataclass
class _TrackState:
    pending_name: Optional[str] = None
    pending_count: int = 0
    confirmed_name: Optional[str] = None
    confirmed_similarity: float = 0.0
    last_similarity: float = 0.0


class TrackIdentityManager:
    """
    Maintains per-track identity state with confirmation-based matching.

    Requires REQUIRED_CONFIRMATIONS consecutive matches before confirming.
    Once confirmed, identity is locked for that track ID.
    Uses cosine threshold + margin for stricter matching.
    """

    def __init__(
        self,
        face_engine: FaceRecognitionEngine,
        threshold: float = COSINE_SIMILARITY_THRESHOLD,
        required_confirmations: int = REQUIRED_CONFIRMATIONS,
        margin: float = SIMILARITY_MARGIN,
    ) -> None:
        self.face_engine = face_engine
        self.threshold = threshold
        self.required_confirmations = required_confirmations
        self.margin = margin
        self._states: Dict[int, _TrackState] = {}

    def reset(self) -> None:
        self._states.clear()

    def prune_stale(self, active_track_ids: set) -> None:
        """Remove state for tracks that are no longer visible."""
        stale = [tid for tid in self._states if tid not in active_track_ids]
        for tid in stale:
            del self._states[tid]

    def identify(
        self,
        track_id: int,
        embedding: Optional[np.ndarray],
        db_names: list,
        db_matrix: np.ndarray,
        det_confidence: float,
    ) -> IdentityResult:
        state = self._states.setdefault(track_id, _TrackState())

        if state.confirmed_name is not None:
            return IdentityResult(
                name=state.confirmed_name,
                track_id=track_id,
                confidence=det_confidence,
                similarity=state.confirmed_similarity,
                is_known=True,
            )

        if embedding is None or len(db_names) == 0:
            return IdentityResult(
                name="Unknown",
                track_id=track_id,
                confidence=det_confidence,
                similarity=0.0,
                is_known=False,
            )

        matched_name, sim = self.face_engine.match_embedding(
            embedding, db_names, db_matrix, self.threshold, self.margin
        )
        state.last_similarity = sim

        if matched_name is None:
            state.pending_name = None
            state.pending_count = 0
            return IdentityResult(
                name="Unknown",
                track_id=track_id,
                confidence=det_confidence,
                similarity=sim,
                is_known=False,
            )

        if matched_name == state.pending_name:
            state.pending_count += 1
        else:
            state.pending_name = matched_name
            state.pending_count = 1

        if state.pending_count >= self.required_confirmations:
            state.confirmed_name = matched_name
            state.confirmed_similarity = sim
            return IdentityResult(
                name=matched_name,
                track_id=track_id,
                confidence=det_confidence,
                similarity=sim,
                is_known=True,
            )

        return IdentityResult(
            name="Unknown",
            track_id=track_id,
            confidence=det_confidence,
            similarity=sim,
            is_known=False,
        )
