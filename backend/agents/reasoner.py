"""
Reasoning Agent — produces explicit step-by-step reasoning for every subtask.

Strategy for small models (≤3B):
  1. Try structured JSON call first (format="json").
  2. If the model returns empty reasoning_steps, fall back to a plain-text call
     that asks for a free-form answer, then wraps the prose in a single step.
  3. Parse numbered lists in the plain-text response into multiple steps.
"""
from __future__ import annotations

import json
import logging
import re
from typing import Any

from backend.config import REASONING_TEMPERATURE
from backend.core.llm_client import call_llm_json, call_llm_plain
from backend.prompts.reasoner_prompt import build_reasoner_prompt

logger = logging.getLogger(__name__)

_PLAIN_SYSTEM = (
    "You are a careful reasoning assistant. "
    "Think through the problem step by step and give a clear, complete answer. "
    "Use numbered steps (1. ... 2. ... 3. ...) when possible."
)


def _validate_step(raw: dict, index: int) -> dict:
    return {
        "step_number": raw.get("step_number", index + 1),
        "subtask_id": raw.get("subtask_id", "task_unknown"),
        "thought": raw.get("thought", ""),
        "action": raw.get("action", ""),
        "result": raw.get("result", ""),
        "confidence": float(raw.get("confidence", 0.8)),
    }


def _parse_plain_text_steps(
    text: str, subtasks: list[dict]
) -> list[dict]:
    """
    Convert a numbered plain-text response into reasoning step dicts.
    Falls back to a single step if no numbered list is found.
    """
    # Try to split on numbered lines: "1." / "1)" / "Step 1:"
    parts = re.split(r"\n\s*(?:\d+[.):]|\bStep\s+\d+\b[.:]?)\s+", text)
    parts = [p.strip() for p in parts if p.strip()]

    if len(parts) <= 1:
        # No numbered list — treat the whole text as one step
        return [
            {
                "step_number": 1,
                "subtask_id": subtasks[0]["id"] if subtasks else "task_1",
                "thought": f"Reasoning about: {subtasks[0]['description'] if subtasks else ''}",
                "action": "Direct analysis",
                "result": text.strip()[:1500],
                "confidence": 0.65,
            }
        ]

    steps = []
    for i, part in enumerate(parts):
        task_idx = min(i, len(subtasks) - 1)
        task_id = subtasks[task_idx]["id"] if subtasks else f"task_{i+1}"
        lines = part.split("\n", 1)
        first_line = lines[0].strip()
        rest = lines[1].strip() if len(lines) > 1 else ""
        steps.append(
            {
                "step_number": i + 1,
                "subtask_id": task_id,
                "thought": f"Working on: {subtasks[task_idx]['description'] if subtasks else first_line}",
                "action": "Step-by-step reasoning",
                "result": (first_line + (" " + rest if rest else ""))[:1000],
                "confidence": 0.65,
            }
        )
    return steps


async def run_reasoner(
    problem: str,
    subtasks: list[dict],
    previous_steps: list[dict] | None = None,
    revision_guidance: str = "None",
) -> dict[str, Any]:
    """
    Reason through all subtasks and return structured steps.

    Returns:
        {
            "reasoning_steps": [...],
            "combined_intermediate_answer": "..."
        }
    """
    prev_str = (
        json.dumps(previous_steps, indent=2)
        if previous_steps
        else "None (first pass)"
    )

    system_prompt, user_prompt = build_reasoner_prompt(
        problem=problem,
        subtasks=subtasks,
        previous_steps=prev_str,
        revision_guidance=revision_guidance,
    )

    steps_raw: list[dict] = []
    combined: str = ""

    # ── Attempt 1: structured JSON call ───────────────────────────────────────
    try:
        result = await call_llm_json(
            system_prompt, user_prompt, temperature=REASONING_TEMPERATURE
        )
        if isinstance(result, list):
            result = {"reasoning_steps": result}
        steps_raw = result.get("reasoning_steps", [])
        combined = result.get("combined_intermediate_answer", "")
        if steps_raw:
            logger.info("Reasoner (JSON): %d step(s).", len(steps_raw))
    except Exception as exc:
        logger.warning("Reasoner JSON call failed (%s) — trying plain-text.", exc)

    # ── Attempt 2: plain-text fallback ────────────────────────────────────────
    if not steps_raw:
        logger.info("Reasoner falling back to plain-text call.")
        subtask_list = "\n".join(
            f"{i+1}. {st['title']}: {st['description']}"
            for i, st in enumerate(subtasks)
        )
        plain_user = (
            f"Problem: {problem}\n\n"
            f"Subtasks to address:\n{subtask_list}\n\n"
            f"Think through each subtask carefully and provide a complete answer."
        )
        try:
            plain_text = await call_llm_plain(
                _PLAIN_SYSTEM, plain_user, temperature=REASONING_TEMPERATURE
            )
            steps_raw = _parse_plain_text_steps(plain_text, subtasks)
            combined = plain_text.strip()[:2000]
            logger.info("Reasoner (plain-text): %d step(s).", len(steps_raw))
        except Exception as exc2:
            logger.error("Plain-text fallback also failed: %s", exc2)
            steps_raw = [
                {
                    "step_number": 1,
                    "subtask_id": subtasks[0]["id"] if subtasks else "task_1",
                    "thought": f"Unable to reason: {exc2}",
                    "action": "Fallback",
                    "result": f"Error: {exc2}",
                    "confidence": 0.1,
                }
            ]

    validated = [_validate_step(s, i) for i, s in enumerate(steps_raw)]
    if not combined:
        combined = validated[-1]["result"]

    return {
        "reasoning_steps": validated,
        "combined_intermediate_answer": combined,
    }
