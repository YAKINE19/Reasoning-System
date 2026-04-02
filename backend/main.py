"""
FastAPI application entry point.
"""
from __future__ import annotations

import logging
import sys

import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.api.routes import router
from backend.config import API_HOST, API_PORT

# ── Logging setup ──────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    stream=sys.stdout,
)
logger = logging.getLogger(__name__)

# ── App ────────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Smart Reasoning System",
    description=(
        "A multi-agent AI reasoning system powered by Ollama and LangGraph. "
        "Decomposes complex problems into subtasks, reasons step-by-step, "
        "self-verifies, and produces explained answers — fully free & local."
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

# Allow Streamlit (or any) frontend to call the API without CORS errors
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount routes under /api
app.include_router(router, prefix="/api")


@app.get("/", tags=["System"])
async def root():
    return {
        "message": "Smart Reasoning System is running.",
        "docs": "/docs",
        "health": "/api/health",
    }


# ── Startup / Shutdown ─────────────────────────────────────────────────────────

@app.on_event("startup")
async def startup_event():
    logger.info("Smart Reasoning System starting up…")
    # Pre-warm the model discovery cache
    from backend.core.llm_client import get_active_model
    model = get_active_model()
    logger.info("Active model: %s", model)

    # Pre-warm ChromaDB connection
    from backend.core.memory import get_memory
    memory = get_memory()
    logger.info("Memory store ready — %d entries", memory.count())


@app.on_event("shutdown")
async def shutdown_event():
    logger.info("Smart Reasoning System shutting down.")


# ── Run directly ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    uvicorn.run(
        "backend.main:app",
        host=API_HOST,
        port=API_PORT,
        reload=False,
        log_level="info",
    )
