#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────────────
# Smart Reasoning System — Local Startup Script
# Usage: ./start.sh [--model <model_name>]
# ─────────────────────────────────────────────────────────────────────────────
set -euo pipefail

# ── Defaults ──────────────────────────────────────────────────────────────────
MODEL="${OLLAMA_MODEL:-deepseek-r1:7b}"
FALLBACKS="llama3.2:3b,mistral:7b,qwen2.5:7b"

# ── Parse args ─────────────────────────────────────────────────────────────────
while [[ $# -gt 0 ]]; do
  case $1 in
    --model) MODEL="$2"; shift 2 ;;
    *) echo "Unknown arg: $1"; exit 1 ;;
  esac
done

echo "════════════════════════════════════════════════════════"
echo "  Smart Reasoning System — Local Setup"
echo "  Model: $MODEL"
echo "════════════════════════════════════════════════════════"

# ── Python environment ────────────────────────────────────────────────────────
if [ ! -d ".venv" ]; then
  echo "[1/5] Creating Python virtual environment…"
  python3 -m venv .venv
fi

echo "[2/5] Activating venv and installing dependencies…"
source .venv/bin/activate
pip install --quiet --upgrade pip
pip install --quiet -r requirements.txt || {
  echo "  pip had warnings/errors above — checking if core packages are present…"
  python -c "import fastapi, langgraph, ollama, streamlit, numpy" \
    && echo "  Core packages OK — continuing." \
    || { echo "  Missing core packages — aborting."; exit 1; }
}

# ── .env ─────────────────────────────────────────────────────────────────────
if [ ! -f ".env" ]; then
  echo "[3/5] Creating .env from template…"
  cp .env.example .env
  sed -i.bak "s/OLLAMA_MODEL=.*/OLLAMA_MODEL=$MODEL/" .env
  rm -f .env.bak
else
  echo "[3/5] .env already exists — skipping."
fi

# ── Ollama ────────────────────────────────────────────────────────────────────
echo "[4/5] Checking Ollama…"
if ! command -v ollama &>/dev/null; then
  echo "  Ollama not found. Installing via official script…"
  curl -fsSL https://ollama.ai/install.sh | sh
fi

if ! pgrep -x ollama &>/dev/null; then
  echo "  Starting Ollama daemon…"
  ollama serve &>/tmp/ollama.log &
  sleep 3
fi

# Pull model if not already present
if ! ollama list | grep -q "${MODEL%%:*}"; then
  echo "  Pulling model: $MODEL …"
  ollama pull "$MODEL" || {
    echo "  Primary model failed. Trying fallbacks…"
    for fb in ${FALLBACKS//,/ }; do
      echo "  Trying: $fb"
      ollama pull "$fb" && export MODEL="$fb" && break
    done
  }
fi

# ── Launch services ───────────────────────────────────────────────────────────
echo "[5/5] Launching backend and frontend…"

# Backend
OLLAMA_MODEL="$MODEL" uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload &
BACKEND_PID=$!
echo "  Backend PID: $BACKEND_PID — http://localhost:8000"
echo "  API docs:    http://localhost:8000/docs"

# Wait for backend to be ready
echo "  Waiting for backend…"
for i in $(seq 1 20); do
  curl -sf http://localhost:8000/api/health &>/dev/null && break
  sleep 1
done

# Frontend
BACKEND_URL=http://localhost:8000 streamlit run frontend/app.py \
  --server.port 8501 \
  --server.address 0.0.0.0 \
  --server.headless true \
  --browser.gatherUsageStats false &
FRONTEND_PID=$!
echo "  Frontend PID: $FRONTEND_PID — http://localhost:8501"

echo ""
echo "════════════════════════════════════════════════════════"
echo "  System is running!"
echo "  Frontend:  http://localhost:8501"
echo "  API Docs:  http://localhost:8000/docs"
echo "  Press Ctrl+C to stop."
echo "════════════════════════════════════════════════════════"

# Wait for both processes
trap "kill $BACKEND_PID $FRONTEND_PID 2>/dev/null; echo 'Stopped.'" SIGINT SIGTERM
wait $BACKEND_PID $FRONTEND_PID
