"""
Lightweight persistent memory store.

Uses:
  - Ollama's embed endpoint for vector embeddings
  - numpy for cosine-similarity retrieval
  - JSON + numpy (.npy) for persistence

Design notes:
  - Each session stores an optional embed_idx pointing into the .npy matrix.
    Sessions where embedding failed store embed_idx = null and are excluded
    from similarity search (no zero-padding that causes vstack dimension errors).
  - If the embedding dimension changes (e.g. model swapped), the matrix is
    reset automatically — sessions are preserved but lose similarity indexing.
"""
from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import ollama

from backend.config import CHROMA_PERSIST_DIR, OLLAMA_HOST

logger = logging.getLogger(__name__)

_STORE_DIR = Path(CHROMA_PERSIST_DIR)
_META_FILE = _STORE_DIR / "sessions.json"
_VECS_FILE = _STORE_DIR / "embeddings.npy"


def _get_embedding(text: str) -> np.ndarray | None:
    """Call Ollama's embed endpoint with the currently active model."""
    try:
        from backend.core.llm_client import get_active_model
        from backend.config import OLLAMA_EMBED_TIMEOUT
        model = get_active_model()
        client = ollama.Client(host=OLLAMA_HOST, timeout=OLLAMA_EMBED_TIMEOUT)
        response = client.embed(model=model, input=text)
        vec = response.get("embeddings", [None])[0]
        if vec:
            return np.array(vec, dtype=np.float32)
    except Exception as exc:
        logger.warning("Embedding failed (%s); session stored without vector.", exc)
    return None


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(np.dot(a, b) / (na * nb)) if na and nb else 0.0


class ReasoningMemory:
    """
    JSON + numpy persistent memory.

    sessions.json  — list of session metadata dicts (each has embed_idx or null)
    embeddings.npy — 2-D float32 array; only rows for sessions that got a vector
    """

    def __init__(self) -> None:
        _STORE_DIR.mkdir(parents=True, exist_ok=True)
        self._sessions: list[dict[str, Any]] = []
        self._embeddings: np.ndarray | None = None  # shape (N, D)
        self._load()
        logger.info(
            "Memory store ready — %d entries (dir: %s)", len(self._sessions), _STORE_DIR
        )

    # ── Persistence ────────────────────────────────────────────────────────────

    def _load(self) -> None:
        if _META_FILE.exists():
            try:
                self._sessions = json.loads(_META_FILE.read_text())
            except Exception as exc:
                logger.warning("Could not load sessions.json: %s — starting fresh.", exc)
                self._sessions = []

        if _VECS_FILE.exists():
            try:
                arr = np.load(str(_VECS_FILE))
                if arr.ndim == 2 and arr.shape[0] > 0:
                    self._embeddings = arr
                else:
                    self._embeddings = None
            except Exception as exc:
                logger.warning("Could not load embeddings.npy: %s", exc)
                self._embeddings = None

    def _save(self) -> None:
        try:
            _META_FILE.write_text(json.dumps(self._sessions, indent=2))
            if self._embeddings is not None:
                np.save(str(_VECS_FILE), self._embeddings)
        except Exception as exc:
            logger.warning("Could not persist memory: %s", exc)

    # ── Write ──────────────────────────────────────────────────────────────────

    def save_session(
        self,
        session_id: str,
        problem: str,
        final_answer: str,
        confidence: float,
        subtasks: list[dict],
        reasoning_steps: list[dict],
    ) -> None:
        vec = _get_embedding(problem)

        embed_idx: int | None = None

        if vec is not None:
            dim = vec.shape[0]

            if self._embeddings is None:
                # First real embedding
                self._embeddings = vec.reshape(1, -1)
                embed_idx = 0

            elif self._embeddings.shape[1] != dim:
                # Embedding dimension changed (model was swapped).
                # Reset the matrix and invalidate all old indices.
                logger.warning(
                    "Embedding dimension changed (%d → %d). Resetting vector index.",
                    self._embeddings.shape[1],
                    dim,
                )
                self._embeddings = vec.reshape(1, -1)
                for s in self._sessions:
                    s["embed_idx"] = None
                embed_idx = 0

            else:
                embed_idx = int(self._embeddings.shape[0])
                self._embeddings = np.vstack([self._embeddings, vec.reshape(1, -1)])

        meta = {
            "session_id": session_id,
            "problem": problem,
            "answer_snippet": final_answer[:500],
            "final_answer": final_answer[:2000],
            "confidence": confidence,
            "subtask_count": len(subtasks),
            "step_count": len(reasoning_steps),
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "embed_idx": embed_idx,  # None if embedding failed
        }
        self._sessions.append(meta)
        self._save()
        logger.debug("Saved session %s (embed_idx=%s)", session_id, embed_idx)

    # ── Read ───────────────────────────────────────────────────────────────────

    def get_similar(self, problem: str, n: int = 3) -> str:
        if not self._sessions:
            return "No past problems found."

        query_vec = _get_embedding(problem)

        if query_vec is None or self._embeddings is None:
            # Fall back to most recent sessions
            recent = self._sessions[-n:]
            lines = [
                f"[Recent] Problem: {s['problem']}\nAnswer: {s['answer_snippet']}"
                for s in recent
            ]
            return "\n\n".join(lines) or "No similar problems found."

        q_dim = query_vec.shape[0]
        if self._embeddings.shape[1] != q_dim:
            logger.warning("Query dim %d ≠ stored dim %d — skipping similarity.", q_dim, self._embeddings.shape[1])
            return "Memory dimension mismatch — skipping context."

        similarities: list[tuple[float, dict]] = []
        for session in self._sessions:
            idx = session.get("embed_idx")
            if idx is not None and idx < self._embeddings.shape[0]:
                sim = _cosine_similarity(query_vec, self._embeddings[idx])
                similarities.append((sim, session))

        if not similarities:
            return "No indexed past problems available."

        similarities.sort(key=lambda x: x[0], reverse=True)
        lines = [
            f"[Similarity: {sim:.3f}] Problem: {s['problem']}\nAnswer: {s['answer_snippet']}"
            for sim, s in similarities[:n]
        ]
        return "\n\n".join(lines)

    def get_all_sessions(self, limit: int = 50) -> list[dict[str, Any]]:
        sorted_sessions = sorted(
            self._sessions, key=lambda x: x.get("timestamp", ""), reverse=True
        )
        return sorted_sessions[:limit]

    def count(self) -> int:
        return len(self._sessions)


# Singleton
_memory: ReasoningMemory | None = None


def get_memory() -> ReasoningMemory:
    global _memory
    if _memory is None:
        _memory = ReasoningMemory()
    return _memory
