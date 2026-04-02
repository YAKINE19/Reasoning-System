"""
Explainer Agent — synthesises all reasoning into a final answer.

Strategy for small models (≤3B):
  1. Try structured JSON call first.
  2. If final_answer / summary are missing or generic, fall back to a plain-text
     call that asks for a direct answer, and use that as the final_answer.
"""
from __future__ import annotations

import logging
from typing import Any

from backend.config import REASONING_TEMPERATURE
from backend.core.llm_client import call_llm_json, call_llm_plain
from backend.prompts.explainer_prompt import build_explainer_prompt

logger = logging.getLogger(__name__)

_GENERIC_SUMMARIES = {
    "see reasoning steps for details.",
    "see reasoning steps.",
    "",
}

_PLAIN_SYSTEM = (
    "You are a helpful assistant. Given the problem and the reasoning steps below, "
    "write a clear, direct, complete answer to the original problem."
)


def _validate_explanation(raw: dict, combined_answer: str) -> dict:
    alt_paths = []
    for ap in raw.get("alternative_paths", []):
        if isinstance(ap, dict):
            alt_paths.append(
                {
                    "description": ap.get("description", ""),
                    "trade_off": ap.get("trade_off", ""),
                }
            )
        elif isinstance(ap, str):
            alt_paths.append({"description": ap, "trade_off": "Not specified."})

    return {
        "final_answer": str(raw.get("final_answer", combined_answer)),
        "summary": str(raw.get("summary", "See reasoning steps for details.")),
        "confidence_score": float(raw.get("confidence_score", 0.7)),
        "assumptions": list(raw.get("assumptions", [])),
        "alternative_paths": alt_paths,
        "key_insights": list(raw.get("key_insights", [])),
    }


def _is_generic(text: str) -> bool:
    return text.strip().lower() in _GENERIC_SUMMARIES or len(text.strip()) < 20


async def run_explainer(
    problem: str,
    reasoning_steps: list[dict],
    verification: dict,
    combined_answer: str,
) -> dict[str, Any]:
    """
    Generate a complete explanation and final answer.

    Returns:
        {
            "final_answer": "...",
            "summary": "...",
            "confidence_score": float,
            "assumptions": [...],
            "alternative_paths": [...],
            "key_insights": [...]
        }
    """
    system_prompt, user_prompt = build_explainer_prompt(
        problem=problem,
        reasoning_steps=reasoning_steps,
        verification=verification,
        combined_answer=combined_answer,
    )

    explanation: dict[str, Any] = {}

    # ── Attempt 1: structured JSON call ───────────────────────────────────────
    try:
        result = await call_llm_json(
            system_prompt, user_prompt, temperature=REASONING_TEMPERATURE
        )
        explanation = _validate_explanation(result, combined_answer)
    except Exception as exc:
        logger.warning("Explainer JSON call failed (%s) — using plain-text.", exc)
        explanation = _validate_explanation({}, combined_answer)

    # ── Attempt 2: plain-text fallback if answer is missing/generic ───────────
    if _is_generic(explanation.get("final_answer", "")) or _is_generic(explanation.get("summary", "")):
        logger.info("Explainer: answer is generic — falling back to plain-text.")

        step_results = "\n".join(
            f"Step {s['step_number']}: {s['result']}"
            for s in reasoning_steps
        )
        plain_user = (
            f"Problem: {problem}\n\n"
            f"Reasoning steps:\n{step_results}\n\n"
            f"Based on this reasoning, what is the final answer to the problem? "
            f"Be specific and direct."
        )
        try:
            plain_text = await call_llm_plain(
                _PLAIN_SYSTEM, plain_user, temperature=REASONING_TEMPERATURE
            )
            plain_text = plain_text.strip()
            if plain_text and not _is_generic(plain_text):
                explanation["final_answer"] = plain_text[:2000]
                explanation["summary"] = plain_text[:500]
                logger.info("Explainer plain-text fallback succeeded.")
        except Exception as exc2:
            logger.error("Explainer plain-text fallback failed: %s", exc2)
            # Use the combined_answer from the reasoner as last resort
            if combined_answer and not _is_generic(combined_answer):
                explanation["final_answer"] = combined_answer
                explanation["summary"] = combined_answer[:500]

    logger.info(
        "Explainer done — confidence %.2f, answer length %d chars",
        explanation.get("confidence_score", 0),
        len(explanation.get("final_answer", "")),
    )
    return explanation
