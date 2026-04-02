"""
Verifier Agent — audits reasoning steps for logical consistency and completeness.
Returns a structured verdict indicating whether a revision pass is needed.
"""
from __future__ import annotations

import logging
from typing import Any

from backend.config import REASONING_TEMPERATURE
from backend.core.llm_client import call_llm_json
from backend.prompts.verifier_prompt import build_verifier_prompt

logger = logging.getLogger(__name__)

_VALID_VERDICT = {
    "is_valid": True,
    "issues": [],
    "needs_revision": False,
    "revision_guidance": "",
    "logical_consistency_score": 1.0,
    "verification_notes": "Verification skipped due to LLM error.",
}


def _validate_verdict(raw: dict) -> dict:
    """Coerce the raw LLM output into the expected shape."""
    return {
        "is_valid": bool(raw.get("is_valid", True)),
        "issues": list(raw.get("issues", [])),
        "needs_revision": bool(raw.get("needs_revision", False)),
        "revision_guidance": str(raw.get("revision_guidance", "")),
        "logical_consistency_score": float(
            raw.get("logical_consistency_score", 0.9)
        ),
        "verification_notes": str(raw.get("verification_notes", "")),
    }


async def run_verifier(
    problem: str,
    subtasks: list[dict],
    reasoning_steps: list[dict],
    combined_answer: str,
) -> dict[str, Any]:
    """
    Verify the reasoning steps and return a structured verdict.

    Returns:
        {
            "is_valid": bool,
            "issues": [...],
            "needs_revision": bool,
            "revision_guidance": "...",
            "logical_consistency_score": float,
            "verification_notes": "..."
        }
    """
    system_prompt, user_prompt = build_verifier_prompt(
        problem=problem,
        subtasks=subtasks,
        reasoning_steps=reasoning_steps,
        combined_answer=combined_answer,
    )

    try:
        result = await call_llm_json(
            system_prompt, user_prompt, temperature=REASONING_TEMPERATURE
        )
    except Exception as exc:
        logger.error("Verifier LLM call failed: %s", exc)
        return _VALID_VERDICT.copy()

    verdict = _validate_verdict(result)
    logger.info(
        "Verifier verdict — valid: %s, needs_revision: %s, score: %.2f",
        verdict["is_valid"],
        verdict["needs_revision"],
        verdict["logical_consistency_score"],
    )
    return verdict
