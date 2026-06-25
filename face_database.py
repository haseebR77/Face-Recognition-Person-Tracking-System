"""
Persistent face-embedding database stored as a NumPy .npz archive.
"""

from __future__ import annotations

import os
import re
from typing import Dict, List, Optional, Tuple

import numpy as np

from config import USERS_DB_PATH, USERNAME_MAX_LEN, USERNAME_MIN_LEN


class DatabaseError(Exception):
    """Raised when the user database cannot be read or written."""


class FaceDatabase:
    """Manages known-user embeddings in users_db.npz."""

    _USERNAME_PATTERN = re.compile(r"^[A-Za-z][A-Za-z0-9_\- ]*$")

    def __init__(self, db_path: str = USERS_DB_PATH) -> None:
        self.db_path = db_path
        self._names: List[str] = []
        self._embeddings: Dict[str, np.ndarray] = {}

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------
    @classmethod
    def validate_username(cls, name: str) -> Tuple[bool, str]:
        """Return (is_valid, error_message)."""
        if not name or not name.strip():
            return False, "Username cannot be empty."
        name = name.strip()
        if len(name) < USERNAME_MIN_LEN:
            return False, f"Username must be at least {USERNAME_MIN_LEN} characters."
        if len(name) > USERNAME_MAX_LEN:
            return False, f"Username must be at most {USERNAME_MAX_LEN} characters."
        if not cls._USERNAME_PATTERN.match(name):
            return (
                False,
                "Username must start with a letter and contain only "
                "letters, digits, spaces, hyphens, or underscores.",
            )
        return True, ""

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------
    def load(self) -> None:
        """Load database from disk. Creates an empty store if file is missing."""
        self._names = []
        self._embeddings = {}

        if not os.path.exists(self.db_path):
            return

        try:
            data = np.load(self.db_path, allow_pickle=True)
            names = data.get("names")
            embeddings = data.get("embeddings")

            if names is None or embeddings is None:
                raise DatabaseError("Database file is missing required arrays.")

            names_list = list(names)
            emb_array = np.asarray(embeddings, dtype=np.float32)

            if len(names_list) != emb_array.shape[0]:
                raise DatabaseError("Names and embeddings count mismatch.")

            for i, name in enumerate(names_list):
                vec = emb_array[i]
                if vec.ndim != 1 or vec.size == 0:
                    raise DatabaseError(f"Invalid embedding for user '{name}'.")
                self._names.append(str(name))
                self._embeddings[str(name)] = self._normalize(vec)

        except DatabaseError:
            raise
        except Exception as exc:
            raise DatabaseError(f"Corrupted database: {exc}") from exc

    def save(self) -> None:
        """Persist current state to disk."""
        try:
            names = np.array(self._names, dtype=object)
            if self._embeddings:
                emb_stack = np.stack(
                    [self._embeddings[n] for n in self._names], axis=0
                ).astype(np.float32)
            else:
                emb_stack = np.zeros((0, 512), dtype=np.float32)

            os.makedirs(os.path.dirname(self.db_path) or ".", exist_ok=True)
            np.savez_compressed(self.db_path, names=names, embeddings=emb_stack)
        except Exception as exc:
            raise DatabaseError(f"Failed to save database: {exc}") from exc

    # ------------------------------------------------------------------
    # CRUD
    # ------------------------------------------------------------------
    @staticmethod
    def _normalize(embedding: np.ndarray) -> np.ndarray:
        vec = embedding.astype(np.float32).flatten()
        norm = np.linalg.norm(vec)
        if norm < 1e-6:
            return vec
        return vec / norm

    def add_user(self, name: str, embedding: np.ndarray, update: bool = True) -> bool:
        """
        Add or update a user embedding.
        Returns True if user was updated, False if newly created.
        """
        valid, msg = self.validate_username(name)
        if not valid:
            raise ValueError(msg)

        name = name.strip()
        vec = self._normalize(embedding)
        updated = name in self._embeddings

        if updated and not update:
            raise ValueError(f"User '{name}' already exists.")

        if not updated:
            self._names.append(name)

        self._embeddings[name] = vec
        self.save()
        return updated

    def delete_user(self, name: str) -> bool:
        """Remove a user. Returns True if found and removed."""
        if name not in self._embeddings:
            return False
        del self._embeddings[name]
        self._names.remove(name)
        self.save()
        return True

    def get_user_names(self) -> List[str]:
        return list(self._names)

    def get_embedding(self, name: str) -> Optional[np.ndarray]:
        return self._embeddings.get(name)

    def get_all_embeddings(self) -> Tuple[List[str], np.ndarray]:
        """Return (names, embeddings_matrix) for batch matching."""
        if not self._names:
            return [], np.zeros((0, 512), dtype=np.float32)
        names = list(self._names)
        matrix = np.stack([self._embeddings[n] for n in names], axis=0)
        return names, matrix

    def is_empty(self) -> bool:
        return len(self._names) == 0

    def user_exists(self, name: str) -> bool:
        return name in self._embeddings

    def get_user_status(self, name: str) -> str:
        emb = self._embeddings.get(name)
        if emb is None:
            return "Missing"
        return f"OK ({emb.shape[0]}d)"
