# Smart Reasoning System

A production-ready, fully local, free and open-source multi-agent AI system that:

- **Decomposes** complex problems into dependency-ordered subtasks (Planner Agent)
- **Reasons** through each subtask with an explicit chain of thought (Reasoning Agent)
- **Self-verifies** logical consistency and triggers revision loops when needed (Verifier Agent)
- **Explains** conclusions with confidence scores, assumptions, and alternative paths (Explainer Agent)

**Stack:** Python · FastAPI · Streamlit · LangGraph · Ollama · ChromaDB

---

## Architecture

```
User Input
    │
    ▼
┌─────────────────────────────────────────────────────────┐
│                    FastAPI Backend                       │
│                                                         │
│  ┌──────────┐   ┌──────────┐   ┌──────────┐            │
│  │ Planner  │──►│ Reasoner │──►│ Verifier │            │
│  │  Agent   │   │  Agent   │   │  Agent   │            │
│  └──────────┘   └──────────┘   └────┬─────┘            │
│       │               ▲             │                   │
│       │               └─────────────┘ (revision loop)  │
│       │                             │                   │
│       ▼                             ▼                   │
│  ┌──────────┐                 ┌──────────┐              │
│  │ChromaDB  │                 │Explainer │              │
│  │ Memory   │                 │  Agent   │              │
│  └──────────┘                 └──────────┘              │
│                                    │                    │
│           LangGraph Workflow        │                    │
└────────────────────────────────────│────────────────────┘
                                     │
                              Final Answer
                                     │
                                     ▼
                          ┌──────────────────┐
                          │  Streamlit UI    │
                          └──────────────────┘
```

### Agent Roles

| Agent | Responsibility |
|-------|---------------|
| **Planner** | Splits the problem into logically ordered subtasks with dependency tracking |
| **Reasoner** | Generates numbered step-by-step reasoning for every subtask |
| **Verifier** | Audits reasoning for contradictions and logical gaps; requests revisions |
| **Explainer** | Synthesises the final answer with confidence score, assumptions, and alternatives |

---

## Project Structure

```
reasoning-system/
├── backend/
│   ├── agents/
│   │   ├── planner.py        # Problem decomposition agent
│   │   ├── reasoner.py       # Step-by-step reasoning agent
│   │   ├── verifier.py       # Logical consistency verifier
│   │   └── explainer.py      # Answer + explanation generator
│   ├── core/
│   │   ├── llm_client.py     # Ollama wrapper with JSON extraction + retry
│   │   ├── memory.py         # ChromaDB persistent memory
│   │   └── workflow.py       # LangGraph multi-agent orchestration
│   ├── api/
│   │   └── routes.py         # FastAPI route handlers
│   ├── models/
│   │   └── schemas.py        # Pydantic request/response models
│   ├── prompts/
│   │   ├── planner_prompt.py
│   │   ├── reasoner_prompt.py
│   │   ├── verifier_prompt.py
│   │   └── explainer_prompt.py
│   ├── config.py             # Central configuration (env-driven)
│   └── main.py               # FastAPI app entry point
├── frontend/
│   └── app.py                # Streamlit UI
├── tests/
│   └── test_cases.py         # Unit + integration tests
├── docker/
│   ├── Dockerfile
│   └── docker-compose.yml
├── data/
│   └── chroma/               # ChromaDB persistence (auto-created)
├── start.sh                  # One-command local startup
├── requirements.txt
├── conftest.py               # pytest marks
└── .env.example
```

---

## Quick Start (Local)

### Prerequisites

- Python 3.11+
- [Ollama](https://ollama.ai) installed

### Step 1 — Clone / enter the project

```bash
cd "Reasoning System"
```

### Step 2 — One-command start

```bash
./start.sh
```

This script:
1. Creates a Python venv and installs dependencies
2. Copies `.env.example` to `.env`
3. Starts the Ollama daemon if needed
4. Pulls `deepseek-r1:7b` (or falls back to `llama3.2:3b` / `mistral:7b`)
5. Starts the FastAPI backend on port 8000
6. Starts the Streamlit frontend on port 8501

Then open: **http://localhost:8501**

### Manual Start (step by step)

```bash
# 1. Virtual environment
python3 -m venv .venv && source .venv/bin/activate

# 2. Dependencies
pip install -r requirements.txt

# 3. Environment
cp .env.example .env        # edit if needed

# 4. Ollama — pull a model
ollama serve &              # start Ollama daemon
ollama pull deepseek-r1:7b  # or: llama3.2:3b, mistral:7b, qwen2.5:7b

# 5. Backend
uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload

# 6. Frontend (new terminal, same venv)
streamlit run frontend/app.py --server.port 8501
```

---

## Configuration

All settings live in `.env` (copy from `.env.example`):

| Variable | Default | Description |
|----------|---------|-------------|
| `OLLAMA_MODEL` | `deepseek-r1:7b` | Primary model |
| `OLLAMA_FALLBACK_MODELS` | `llama3.2:3b,mistral:7b,qwen2.5:7b` | Tried in order if primary not available |
| `OLLAMA_HOST` | `http://localhost:11434` | Ollama API endpoint |
| `MAX_REASONING_ITERATIONS` | `3` | Max Verifier→Reasoner revision loops |
| `CHROMA_PERSIST_DIR` | `./data/chroma` | ChromaDB data directory |
| `API_PORT` | `8000` | FastAPI port |

### Recommended Models (all free, run locally)

| Model | Pull Command | VRAM | Notes |
|-------|-------------|------|-------|
| `deepseek-r1:7b` | `ollama pull deepseek-r1:7b` | ~5 GB | Best reasoning |
| `qwen2.5:7b` | `ollama pull qwen2.5:7b` | ~5 GB | Strong, fast |
| `mistral:7b` | `ollama pull mistral:7b` | ~5 GB | Balanced |
| `llama3.2:3b` | `ollama pull llama3.2:3b` | ~2 GB | CPU-friendly |

---

## API Reference

Base URL: `http://localhost:8000`

### POST /api/reason

Run the full reasoning pipeline.

```bash
curl -X POST http://localhost:8000/api/reason \
  -H "Content-Type: application/json" \
  -d '{"problem": "If all roses are flowers, and some flowers fade quickly, can we conclude that some roses fade quickly?"}'
```

Response shape:
```json
{
  "problem": "...",
  "subtasks": [{"id": "task_1", "title": "...", "description": "...", "dependencies": [], "estimated_complexity": "medium"}],
  "reasoning_steps": [{"step_number": 1, "subtask_id": "task_1", "thought": "...", "action": "...", "result": "...", "confidence": 0.95}],
  "verification": {"is_valid": true, "issues": [], "needs_revision": false, "logical_consistency_score": 0.98},
  "explanation": {"summary": "...", "confidence_score": 0.93, "assumptions": [...], "alternative_paths": [...], "key_insights": [...]},
  "final_answer": "...",
  "iterations": 1,
  "model_used": "deepseek-r1:7b",
  "session_id": "uuid-..."
}
```

### GET /api/health

```bash
curl http://localhost:8000/api/health
```

### GET /api/history

Returns past reasoning sessions stored in ChromaDB.

### GET /api/models

Lists models available in Ollama.

### Interactive Docs

- Swagger UI: `http://localhost:8000/docs`
- ReDoc: `http://localhost:8000/redoc`

---

## Running Tests

```bash
# Unit tests only (no Ollama needed — uses mocks)
pytest tests/test_cases.py -m unit -v

# Integration tests (needs Ollama running with a model)
pytest tests/test_cases.py -m integration -v

# All tests
pytest tests/test_cases.py -v
```

---

## Docker Deployment

```bash
cd docker
docker compose up --build
```

This starts:
1. **Ollama** container — pulls `deepseek-r1:7b` automatically
2. **Backend** — FastAPI on port 8000
3. **Frontend** — Streamlit on port 8501

**Volumes:**
- `ollama_data` — model weights persisted between restarts
- `chroma_data` — ChromaDB memory persisted between restarts

### GPU acceleration (optional)

Uncomment the `deploy.resources` block in `docker-compose.yml` (requires `nvidia-container-toolkit`).

### Cloud deployment (e.g. a VPS / Fly.io / Railway)

1. Push your code to a repo
2. Ensure the host has enough RAM (≥8 GB for 7B models)
3. Run `docker compose up -d` on the server
4. Point a domain to ports 8000 (API) and 8501 (UI) or put Nginx in front

---

## Example Test Cases

### Mathematical Reasoning
> "A train travels at 60 mph and must cover 210 miles, stopping 30 minutes halfway. What is the total travel time?"

Expected: 3.5 hours, via: 105/60 + 0.5 + 105/60

### Logical Syllogism
> "All A are B. All B are C. Are all A also C? Show every inference step."

Expected: Yes — transitive property of universal quantification

### Ethical Dilemma
> "Explain the trolley problem and evaluate it from utilitarian, deontological, and virtue ethics perspectives."

Expected: Multi-subtask decomposition with one subtask per framework

### Trick Question
> "A farmer has 17 sheep. All but 9 die. How many sheep are left?"

Expected: 9 — the system should detect the "all but 9" phrasing correctly

### Business Analysis
> "Design a strategy for a small coffee shop to increase revenue by 30% in 6 months without raising prices."

Expected: Multi-step plan with subtasks for pricing alternatives, volume, cost, and marketing

---

## How the Memory Works

Each completed reasoning session is stored in ChromaDB (vector database).

When a new problem arrives, the Planner retrieves the 3 most similar past problems and their answers as context. This means:

- The system improves with use
- Similar problems benefit from past reasoning
- No repeated work for identical or near-identical questions
- All stored locally — no data leaves your machine

---

## Troubleshooting

| Problem | Fix |
|---------|-----|
| `Connection refused` on port 8000 | Start the backend: `uvicorn backend.main:app --port 8000` |
| `Ollama not reachable` | Run `ollama serve` |
| Model not found | Run `ollama pull deepseek-r1:7b` |
| JSON parse error in logs | Normal on first inference; the extractor handles it. If persistent, try a more capable model |
| Slow responses | Switch to a smaller model: `OLLAMA_MODEL=llama3.2:3b` |
| ChromaDB error | Delete `./data/chroma/` and restart |
