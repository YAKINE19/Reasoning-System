"""
LangGraph multi-agent workflow for the Smart Reasoning System.

Flow:
  START ──► planner ──► reasoner ──► verifier ──┬──► explainer ──► END
                             ▲                  │ (needs revision
                             └──────────────────┘  & iter < max)

State is a plain TypedDict; each node returns a partial dict that LangGraph
merges into the shared state before calling the next node.
"""
from __future__ import annotations

import logging
import uuid
from typing import Any, TypedDict

from langgraph.graph import END, StateGraph

from backend.agents.explainer import run_explainer
from backend.agents.planner import run_planner
from backend.agents.reasoner import run_reasoner
from backend.agents.verifier import run_verifier
from backend.config import MAX_REASONING_ITERATIONS
from backend.core.llm_client import get_active_model
from backend.core.memory import get_memory

logger = logging.getLogger(__name__)


# ── Shared state ───────────────────────────────────────────────────────────────

class ReasoningState(TypedDict):
    session_id: str
    problem: str
    # Planner output
    subtasks: list[dict[str, Any]]
    execution_strategy: str
    problem_type: str
    # Reasoner output
    reasoning_steps: list[dict[str, Any]]
    combined_intermediate_answer: str
    # Verifier output
    verification_result: dict[str, Any]
    needs_revision: bool
    revision_guidance: str
    # Explainer output
    explanation: dict[str, Any]
    final_answer: str
    # Control
    iterations: int
    model_used: str


# ── Node implementations ───────────────────────────────────────────────────────

async def planner_node(state: ReasoningState) -> dict[str, Any]:
    """Decompose the problem into subtasks using ChromaDB memory for context."""
    logger.info("[Planner] Starting — session %s", state["session_id"])
    memory = get_memory()
    memory_context = memory.get_similar(state["problem"])

    plan = await run_planner(state["problem"], memory_context)

    return {
        "subtasks": plan["subtasks"],
        "execution_strategy": plan.get("execution_strategy", ""),
        "problem_type": plan.get("problem_type", "unknown"),
    }


async def reasoner_node(state: ReasoningState) -> dict[str, Any]:
    """Reason through all subtasks; supports revision loops."""
    iteration = state.get("iterations", 0)
    logger.info("[Reasoner] Iteration %d — session %s", iteration + 1, state["session_id"])

    previous_steps = state.get("reasoning_steps") or None
    revision_guidance = state.get("revision_guidance", "None")

    result = await run_reasoner(
        problem=state["problem"],
        subtasks=state["subtasks"],
        previous_steps=previous_steps,
        revision_guidance=revision_guidance,
    )

    return {
        "reasoning_steps": result["reasoning_steps"],
        "combined_intermediate_answer": result.get("combined_intermediate_answer", ""),
        "iterations": iteration + 1,
        "needs_revision": False,  # reset — verifier will set this again
        "revision_guidance": "",
    }


async def verifier_node(state: ReasoningState) -> dict[str, Any]:
    """Audit reasoning steps and decide if a revision is needed."""
    logger.info("[Verifier] Checking — session %s", state["session_id"])

    verdict = await run_verifier(
        problem=state["problem"],
        subtasks=state["subtasks"],
        reasoning_steps=state["reasoning_steps"],
        combined_answer=state.get("combined_intermediate_answer", ""),
    )

    return {
        "verification_result": verdict,
        "needs_revision": verdict["needs_revision"],
        "revision_guidance": verdict.get("revision_guidance", ""),
    }


async def explainer_node(state: ReasoningState) -> dict[str, Any]:
    """Produce the final answer, explanation, and confidence score."""
    logger.info("[Explainer] Generating explanation — session %s", state["session_id"])

    explanation = await run_explainer(
        problem=state["problem"],
        reasoning_steps=state["reasoning_steps"],
        verification=state.get("verification_result", {}),
        combined_answer=state.get("combined_intermediate_answer", ""),
    )

    final_answer = explanation.pop("final_answer", state.get("combined_intermediate_answer", ""))

    # Persist to memory
    memory = get_memory()
    memory.save_session(
        session_id=state["session_id"],
        problem=state["problem"],
        final_answer=final_answer,
        confidence=explanation.get("confidence_score", 0.0),
        subtasks=state["subtasks"],
        reasoning_steps=state["reasoning_steps"],
    )

    return {
        "explanation": explanation,
        "final_answer": final_answer,
    }


# ── Routing ────────────────────────────────────────────────────────────────────

def route_after_verification(state: ReasoningState) -> str:
    """
    Conditional edge: send back to reasoner if revision needed (and under limit),
    otherwise proceed to explainer.
    """
    if state.get("needs_revision") and state.get("iterations", 0) < MAX_REASONING_ITERATIONS:
        logger.info(
            "[Router] Revision needed (iteration %d/%d)",
            state["iterations"],
            MAX_REASONING_ITERATIONS,
        )
        return "reasoner"
    logger.info("[Router] Sending to explainer.")
    return "explainer"


# ── Graph assembly ─────────────────────────────────────────────────────────────

def build_workflow():
    """Compile and return the LangGraph application."""
    graph = StateGraph(ReasoningState)

    graph.add_node("planner", planner_node)
    graph.add_node("reasoner", reasoner_node)
    graph.add_node("verifier", verifier_node)
    graph.add_node("explainer", explainer_node)

    graph.set_entry_point("planner")
    graph.add_edge("planner", "reasoner")
    graph.add_edge("reasoner", "verifier")
    graph.add_conditional_edges(
        "verifier",
        route_after_verification,
        {"reasoner": "reasoner", "explainer": "explainer"},
    )
    graph.add_edge("explainer", END)

    return graph.compile()


# Singleton compiled graph
_app = None


def get_workflow():
    global _app
    if _app is None:
        _app = build_workflow()
    return _app


# ── Public entry point ─────────────────────────────────────────────────────────

async def run_reasoning(problem: str) -> dict[str, Any]:
    """
    Execute the full reasoning pipeline for a problem.

    Returns a dict matching the ReasoningResponse schema.
    """
    session_id = str(uuid.uuid4())
    model_used = get_active_model()

    initial_state: ReasoningState = {
        "session_id": session_id,
        "problem": problem,
        "subtasks": [],
        "execution_strategy": "",
        "problem_type": "",
        "reasoning_steps": [],
        "combined_intermediate_answer": "",
        "verification_result": {},
        "needs_revision": False,
        "revision_guidance": "",
        "explanation": {},
        "final_answer": "",
        "iterations": 0,
        "model_used": model_used,
    }

    workflow = get_workflow()
    final_state: ReasoningState = await workflow.ainvoke(initial_state)

    # Build the explanation sub-structure for the API response
    explanation_raw = final_state.get("explanation", {})

    return {
        "problem": problem,
        "subtasks": final_state["subtasks"],
        "reasoning_steps": final_state["reasoning_steps"],
        "verification": final_state.get("verification_result", {}),
        "explanation": {
            "summary": explanation_raw.get("summary", ""),
            "confidence_score": explanation_raw.get("confidence_score", 0.7),
            "assumptions": explanation_raw.get("assumptions", []),
            "alternative_paths": explanation_raw.get("alternative_paths", []),
            "key_insights": explanation_raw.get("key_insights", []),
        },
        "final_answer": final_state["final_answer"],
        "iterations": final_state["iterations"],
        "model_used": model_used,
        "session_id": session_id,
    }
