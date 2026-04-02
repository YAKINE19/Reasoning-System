# ── Stage 1: base Python image ─────────────────────────────────────────────────
FROM python:3.11-slim AS base

# System deps for ChromaDB + sentence-transformers
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# ── Stage 2: install Python dependencies ──────────────────────────────────────
FROM base AS deps
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# ── Stage 3: final image ───────────────────────────────────────────────────────
FROM deps AS final

# Copy all source code
COPY backend/ ./backend/
COPY frontend/ ./frontend/
COPY tests/ ./tests/
COPY .env.example .env

# Create data directory for ChromaDB persistence
RUN mkdir -p ./data/chroma

# Expose FastAPI and Streamlit ports
EXPOSE 8000 8501

# Default: run backend. Override with docker-compose for the frontend.
CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000"]
