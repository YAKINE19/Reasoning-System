"""
Central configuration for the Reasoning System backend.
All values are read from environment variables with safe defaults.
"""
import os
from pathlib import Path
from dotenv import load_dotenv

# Load .env if present (silently skip if missing)
load_dotenv(override=False)

# ── Ollama ────────────────────────────────────────────────────────────────────
OLLAMA_HOST: str = os.getenv("OLLAMA_HOST", "http://localhost:11434")
OLLAMA_MODEL: str = os.getenv("OLLAMA_MODEL", "deepseek-r1:7b")
OLLAMA_FALLBACK_MODELS: list[str] = [
    m.strip()
    for m in os.getenv(
        "OLLAMA_FALLBACK_MODELS", "llama3.2:3b,mistral:7b,qwen2.5:7b"
    ).split(",")
    if m.strip()
]

# ── FastAPI ───────────────────────────────────────────────────────────────────
API_HOST: str = os.getenv("API_HOST", "0.0.0.0")
API_PORT: int = int(os.getenv("API_PORT", "8000"))

# ── Frontend ──────────────────────────────────────────────────────────────────
BACKEND_URL: str = os.getenv("BACKEND_URL", "http://localhost:8000")

# ── Memory store (JSON + numpy vector store, no compiled tokenizers needed) ───
CHROMA_PERSIST_DIR: str = os.getenv("CHROMA_PERSIST_DIR", "./data/memory")

# ── Agent behaviour ───────────────────────────────────────────────────────────
MAX_REASONING_ITERATIONS: int = int(os.getenv("MAX_REASONING_ITERATIONS", "3"))
REASONING_TEMPERATURE: float = float(os.getenv("REASONING_TEMPERATURE", "0.1"))
PLANNING_TEMPERATURE: float = float(os.getenv("PLANNING_TEMPERATURE", "0.2"))

# ── Timeouts ──────────────────────────────────────────────────────────────────
# How long to wait for a single Ollama chat response (seconds).
# Increase for very slow hardware or large models; decrease for fast machines.
OLLAMA_CHAT_TIMEOUT: float = float(os.getenv("OLLAMA_CHAT_TIMEOUT", "180"))
OLLAMA_EMBED_TIMEOUT: float = float(os.getenv("OLLAMA_EMBED_TIMEOUT", "30"))

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = BASE_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)
