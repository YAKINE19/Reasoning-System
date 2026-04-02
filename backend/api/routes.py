"""
FastAPI route definitions for the Reasoning System API.
"""
from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter, HTTPException

from backend.core.llm_client import get_active_model, is_ollama_healthy
from backend.core.memory import get_memory
from backend.core.workflow import run_reasoning
from backend.models.schemas import (
    HealthResponse,
    HistoryItem,
    HistoryResponse,
    ReasoningRequest,
    ReasoningResponse,
)

logger = logging.getLogger(__name__)
router = APIRouter()


# ── Health ─────────────────────────────────────────────────────────────────────

@router.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check() -> HealthResponse:
    """Check Ollama connectivity and model availability."""
    connected, model_ok = is_ollama_healthy()
    memory = get_memory()
    return HealthResponse(
        status="ok" if connected else "degraded",
        ollama_connected=connected,
        model_available=model_ok,
        model=get_active_model(),
        memory_entries=memory.count(),
    )


# ── Core reasoning ─────────────────────────────────────────────────────────────

@router.post("/reason", response_model=ReasoningResponse, tags=["Reasoning"])
async def reason(request: ReasoningRequest) -> ReasoningResponse:
    """
    Run the full multi-agent reasoning pipeline on a problem.

    Pipeline: Planner → Reasoner → Verifier → (Revision loop) → Explainer
    """
    problem = request.problem.strip()
    if not problem:
        raise HTTPException(status_code=422, detail="Problem text cannot be empty.")

    logger.info("New reasoning request: %s…", problem[:80])

    try:
        result = await run_reasoning(problem)
    except Exception as exc:
        logger.exception("Reasoning pipeline failed")
        raise HTTPException(status_code=500, detail=f"Reasoning pipeline error: {exc}") from exc

    # Map raw dicts to Pydantic models (FastAPI will validate)
    try:
        return ReasoningResponse(**result)
    except Exception as exc:
        logger.error("Response validation failed: %s", exc)
        raise HTTPException(status_code=500, detail=f"Response serialisation error: {exc}") from exc


# ── History ────────────────────────────────────────────────────────────────────

@router.get("/history", response_model=HistoryResponse, tags=["Memory"])
async def get_history(limit: int = 20) -> HistoryResponse:
    """Return past reasoning sessions stored in ChromaDB."""
    memory = get_memory()
    sessions = memory.get_all_sessions(limit=limit)
    items = [HistoryItem(**s) for s in sessions]
    return HistoryResponse(items=items, total=len(items))


# ── Models ─────────────────────────────────────────────────────────────────────

@router.get("/models", tags=["System"])
async def list_models() -> dict[str, Any]:
    """List models available in Ollama."""
    import ollama
    from backend.config import OLLAMA_HOST

    try:
        client = ollama.Client(host=OLLAMA_HOST)
        models = client.list()["models"]
        return {
            "active_model": get_active_model(),
            "available_models": [m["model"] for m in models],
        }
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Cannot reach Ollama: {exc}") from exc
