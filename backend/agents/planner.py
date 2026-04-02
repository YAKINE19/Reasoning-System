"""
Planner Agent — decomposes the problem into ordered, dependency-aware subtasks.
"""
from __future__ import annotations

import logging
from typing import Any

from backend.config import PLANNING_TEMPERATURE
from backend.core.llm_client import call_llm_json
from backend.prompts.planner_prompt import build_planner_prompt

logger = logging.getLogger(__name__)

# ── Expected keys ──────────────────────────────────────────────────────────────

_REQUIRED_SUBTASK_KEYS = {"id", "title", "description", "dependencies", "estimated_complexity"}


def _validate_subtask(raw: dict) -> dict:
    """Ensure every required key is present; fill defaults if missing."""
    return {
        "id": raw.get("id", f"task_{id(raw)}"),
        "title": raw.get("title", "Unnamed subtask"),
        "description": raw.get("description", ""),
        "dependencies": raw.get("dependencies", []),
        "estimated_complexity": raw.get("estimated_complexity", "medium"),
    }


async def run_planner(problem: str, memory_context: str = "None") -> dict[str, Any]:
    """
    Call the LLM planner and return a structured plan dict.

    Returns:
        {
            "subtasks": [...],
            "execution_strategy": "...",
            "problem_type": "..."
        }
    """
    system_prompt, user_prompt = build_planner_prompt(problem, memory_context)

    try:
        result = await call_llm_json(
            system_prompt, user_prompt, temperature=PLANNING_TEMPERATURE
        )
    except Exception as exc:
        logger.error("Planner LLM call failed: %s", exc)
        # Graceful degradation: treat the whole problem as one subtask
        return {
            "subtasks": [
                {
                    "id": "task_1",
                    "title": "Solve the problem",
                    "description": problem,
                    "dependencies": [],
                    "estimated_complexity": "high",
                }
            ],
            "execution_strategy": "Solve directly due to planning failure.",
            "problem_type": "unknown",
        }

    # Normalise response
    if isinstance(result, list):
        # LLM returned a bare array of subtasks
        result = {"subtasks": result}

    subtasks_raw = result.get("subtasks", [])
    if not subtasks_raw:
        logger.warning("Planner returned no subtasks; treating problem as one task.")
        subtasks_raw = [
            {
                "id": "task_1",
                "title": "Solve the problem",
                "description": problem,
                "dependencies": [],
                "estimated_complexity": "high",
            }
        ]

    result["subtasks"] = [_validate_subtask(st) for st in subtasks_raw]
    result.setdefault("execution_strategy", "Sequential execution.")
    result.setdefault("problem_type", "unknown")

    logger.info(
        "Planner produced %d subtask(s) for problem type '%s'",
        len(result["subtasks"]),
        result["problem_type"],
    )
    return result
