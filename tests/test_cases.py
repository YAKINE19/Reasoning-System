"""
Test suite for the Smart Reasoning System.

Tests are split into:
  - Unit tests: individual agent functions (mock LLM calls)
  - Integration tests: full pipeline (requires running Ollama)

Run unit tests only (no Ollama needed):
    pytest tests/test_cases.py -m unit -v

Run all tests (needs Ollama + a pulled model):
    pytest tests/test_cases.py -v
"""
from __future__ import annotations

import json
import sys
import os
import asyncio
from unittest.mock import AsyncMock, patch, MagicMock

import pytest

# Make sure the project root is on sys.path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


# ── Fixtures ───────────────────────────────────────────────────────────────────

SAMPLE_PROBLEM = (
    "If a train travels at 60 mph and must cover 180 miles, "
    "but stops for 30 minutes at the halfway point, "
    "what is the total journey time?"
)

MOCK_PLAN = {
    "subtasks": [
        {
            "id": "task_1",
            "title": "Calculate first-half time",
            "description": "Time to travel 90 miles at 60 mph",
            "dependencies": [],
            "estimated_complexity": "low",
        },
        {
            "id": "task_2",
            "title": "Add stop duration",
            "description": "30-minute stop at the halfway point",
            "dependencies": ["task_1"],
            "estimated_complexity": "low",
        },
        {
            "id": "task_3",
            "title": "Calculate second-half time",
            "description": "Time to travel the remaining 90 miles at 60 mph",
            "dependencies": ["task_1"],
            "estimated_complexity": "low",
        },
        {
            "id": "task_4",
            "title": "Sum all durations",
            "description": "Add all times for total journey duration",
            "dependencies": ["task_1", "task_2", "task_3"],
            "estimated_complexity": "low",
        },
    ],
    "execution_strategy": "Sequential dependency chain",
    "problem_type": "mathematical",
}

MOCK_REASONING = {
    "reasoning_steps": [
        {
            "step_number": 1,
            "subtask_id": "task_1",
            "thought": "Distance = 90 miles, speed = 60 mph",
            "action": "Apply time = distance / speed",
            "result": "90 / 60 = 1.5 hours",
            "confidence": 0.99,
        },
        {
            "step_number": 2,
            "subtask_id": "task_2",
            "thought": "Stop is 30 minutes = 0.5 hours",
            "action": "Convert minutes to hours",
            "result": "0.5 hours",
            "confidence": 0.99,
        },
        {
            "step_number": 3,
            "subtask_id": "task_3",
            "thought": "Second half is also 90 miles at 60 mph",
            "action": "Apply time = distance / speed",
            "result": "1.5 hours",
            "confidence": 0.99,
        },
        {
            "step_number": 4,
            "subtask_id": "task_4",
            "thought": "Total = 1.5 + 0.5 + 1.5",
            "action": "Addition",
            "result": "3.5 hours (3 hours 30 minutes)",
            "confidence": 0.99,
        },
    ],
    "combined_intermediate_answer": "The total journey time is 3.5 hours (3 hours 30 minutes).",
}

MOCK_VERIFICATION = {
    "is_valid": True,
    "issues": [],
    "needs_revision": False,
    "revision_guidance": "",
    "logical_consistency_score": 1.0,
    "verification_notes": "All steps are logically sound and arithmetically correct.",
}

MOCK_EXPLANATION = {
    "final_answer": "The total journey time is 3 hours and 30 minutes.",
    "summary": (
        "The train takes 1.5 hours for each 90-mile half, plus a 30-minute stop, "
        "totalling 3.5 hours."
    ),
    "confidence_score": 0.99,
    "assumptions": ["Train travels at a constant speed of 60 mph throughout."],
    "alternative_paths": [
        {
            "description": "Calculate total distance / speed first, then add stop",
            "trade_off": "Equivalent result; the chosen approach is more explicit.",
        }
    ],
    "key_insights": [
        "The stop time must be added separately as it contributes to wall-clock time but not distance.",
    ],
}


# ── Unit tests (no Ollama required) ───────────────────────────────────────────

class TestJSONExtraction:
    """Test the LLM response JSON extractor."""

    @pytest.mark.unit
    def test_plain_json(self):
        from backend.core.llm_client import extract_json
        data = extract_json('{"key": "value"}')
        assert data == {"key": "value"}

    @pytest.mark.unit
    def test_markdown_fenced_json(self):
        from backend.core.llm_client import extract_json
        text = '```json\n{"subtasks": [1, 2]}\n```'
        data = extract_json(text)
        assert data["subtasks"] == [1, 2]

    @pytest.mark.unit
    def test_json_with_surrounding_prose(self):
        from backend.core.llm_client import extract_json
        text = 'Here is my answer:\n{"result": 42}\nHope that helps!'
        data = extract_json(text)
        assert data["result"] == 42

    @pytest.mark.unit
    def test_think_tag_stripped(self):
        from backend.core.llm_client import extract_json
        text = '<think>Let me think...</think>\n{"answer": "yes"}'
        data = extract_json(text)
        assert data["answer"] == "yes"

    @pytest.mark.unit
    def test_invalid_raises(self):
        from backend.core.llm_client import extract_json
        with pytest.raises(ValueError):
            extract_json("This is not JSON at all, just plain text.")


class TestPlannerAgent:
    """Unit tests for the Planner agent with mocked LLM."""

    @pytest.mark.unit
    def test_planner_returns_subtasks(self):
        async def run():
            with patch(
                "backend.agents.planner.call_llm_json",
                new_callable=AsyncMock,
                return_value=MOCK_PLAN,
            ):
                from backend.agents.planner import run_planner
                result = await run_planner(SAMPLE_PROBLEM)
                assert "subtasks" in result
                assert len(result["subtasks"]) == 4
                assert result["subtasks"][0]["id"] == "task_1"

        asyncio.run(run())

    @pytest.mark.unit
    def test_planner_validates_subtask_keys(self):
        async def run():
            incomplete_plan = {
                "subtasks": [{"id": "t1", "title": "Solve"}]  # missing keys
            }
            with patch(
                "backend.agents.planner.call_llm_json",
                new_callable=AsyncMock,
                return_value=incomplete_plan,
            ):
                from backend.agents.planner import run_planner

                # Force reimport to avoid caching issues
                import importlib
                import backend.agents.planner as pm
                importlib.reload(pm)

                result = await pm.run_planner(SAMPLE_PROBLEM)
                task = result["subtasks"][0]
                assert "dependencies" in task
                assert "estimated_complexity" in task

        asyncio.run(run())

    @pytest.mark.unit
    def test_planner_graceful_on_llm_error(self):
        async def run():
            with patch(
                "backend.agents.planner.call_llm_json",
                new_callable=AsyncMock,
                side_effect=Exception("LLM timeout"),
            ):
                from backend.agents.planner import run_planner
                result = await run_planner(SAMPLE_PROBLEM)
                # Should fall back to single-task plan
                assert len(result["subtasks"]) == 1

        asyncio.run(run())


class TestReasonerAgent:
    """Unit tests for the Reasoning agent."""

    @pytest.mark.unit
    def test_reasoner_returns_steps(self):
        async def run():
            with patch(
                "backend.agents.reasoner.call_llm_json",
                new_callable=AsyncMock,
                return_value=MOCK_REASONING,
            ):
                from backend.agents.reasoner import run_reasoner
                result = await run_reasoner(SAMPLE_PROBLEM, MOCK_PLAN["subtasks"])
                assert "reasoning_steps" in result
                assert len(result["reasoning_steps"]) == 4

        asyncio.run(run())

    @pytest.mark.unit
    def test_reasoner_step_validation(self):
        async def run():
            raw = {
                "reasoning_steps": [
                    {"thought": "think", "action": "act"}  # missing keys
                ]
            }
            with patch(
                "backend.agents.reasoner.call_llm_json",
                new_callable=AsyncMock,
                return_value=raw,
            ):
                from backend.agents.reasoner import run_reasoner
                result = await run_reasoner(SAMPLE_PROBLEM, MOCK_PLAN["subtasks"])
                step = result["reasoning_steps"][0]
                assert "step_number" in step
                assert "result" in step
                assert "confidence" in step

        asyncio.run(run())


class TestVerifierAgent:
    """Unit tests for the Verifier agent."""

    @pytest.mark.unit
    def test_verifier_valid_reasoning(self):
        async def run():
            with patch(
                "backend.agents.verifier.call_llm_json",
                new_callable=AsyncMock,
                return_value=MOCK_VERIFICATION,
            ):
                from backend.agents.verifier import run_verifier
                result = await run_verifier(
                    SAMPLE_PROBLEM,
                    MOCK_PLAN["subtasks"],
                    MOCK_REASONING["reasoning_steps"],
                    MOCK_REASONING["combined_intermediate_answer"],
                )
                assert result["is_valid"] is True
                assert result["needs_revision"] is False

        asyncio.run(run())

    @pytest.mark.unit
    def test_verifier_graceful_on_error(self):
        async def run():
            with patch(
                "backend.agents.verifier.call_llm_json",
                new_callable=AsyncMock,
                side_effect=Exception("LLM error"),
            ):
                from backend.agents.verifier import run_verifier
                result = await run_verifier(
                    SAMPLE_PROBLEM, [], [], ""
                )
                # Should return a permissive verdict, not crash
                assert "is_valid" in result
                assert result["needs_revision"] is False

        asyncio.run(run())


class TestExplainerAgent:
    """Unit tests for the Explainer agent."""

    @pytest.mark.unit
    def test_explainer_returns_answer(self):
        async def run():
            with patch(
                "backend.agents.explainer.call_llm_json",
                new_callable=AsyncMock,
                return_value=MOCK_EXPLANATION,
            ):
                from backend.agents.explainer import run_explainer
                result = await run_explainer(
                    SAMPLE_PROBLEM,
                    MOCK_REASONING["reasoning_steps"],
                    MOCK_VERIFICATION,
                    MOCK_REASONING["combined_intermediate_answer"],
                )
                assert "summary" in result
                assert "confidence_score" in result
                assert result["confidence_score"] == 0.99

        asyncio.run(run())


class TestWorkflowOrchestration:
    """Test the LangGraph workflow state transitions."""

    @pytest.mark.unit
    def test_route_after_verification_no_revision(self):
        from backend.core.workflow import route_after_verification, ReasoningState
        state: ReasoningState = {
            "session_id": "test",
            "problem": "test",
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
            "iterations": 1,
            "model_used": "test-model",
        }
        assert route_after_verification(state) == "explainer"

    @pytest.mark.unit
    def test_route_after_verification_needs_revision(self):
        from backend.core.workflow import route_after_verification, ReasoningState
        from backend.config import MAX_REASONING_ITERATIONS
        state: ReasoningState = {
            "session_id": "test",
            "problem": "test",
            "subtasks": [],
            "execution_strategy": "",
            "problem_type": "",
            "reasoning_steps": [],
            "combined_intermediate_answer": "",
            "verification_result": {},
            "needs_revision": True,
            "revision_guidance": "Fix step 2.",
            "explanation": {},
            "final_answer": "",
            "iterations": 0,  # under the limit
            "model_used": "test-model",
        }
        assert route_after_verification(state) == "reasoner"

    @pytest.mark.unit
    def test_route_max_iterations_reached(self):
        from backend.core.workflow import route_after_verification, ReasoningState
        from backend.config import MAX_REASONING_ITERATIONS
        state: ReasoningState = {
            "session_id": "test",
            "problem": "test",
            "subtasks": [],
            "execution_strategy": "",
            "problem_type": "",
            "reasoning_steps": [],
            "combined_intermediate_answer": "",
            "verification_result": {},
            "needs_revision": True,
            "revision_guidance": "Fix something.",
            "explanation": {},
            "final_answer": "",
            "iterations": MAX_REASONING_ITERATIONS,  # at the limit → go to explainer
            "model_used": "test-model",
        }
        assert route_after_verification(state) == "explainer"


# ── Integration tests (require Ollama) ────────────────────────────────────────

@pytest.mark.integration
class TestFullPipeline:
    """End-to-end tests — require a running Ollama instance with a pulled model."""

    @pytest.fixture(autouse=True)
    def check_ollama(self):
        from backend.core.llm_client import is_ollama_healthy
        connected, _ = is_ollama_healthy()
        if not connected:
            pytest.skip("Ollama not reachable — skipping integration tests.")

    def test_train_problem(self):
        async def run():
            from backend.core.workflow import run_reasoning
            result = await run_reasoning(SAMPLE_PROBLEM)
            assert result["final_answer"]
            assert len(result["subtasks"]) > 0
            assert len(result["reasoning_steps"]) > 0
            assert result["explanation"]["confidence_score"] > 0

        asyncio.run(run())

    def test_logical_problem(self):
        async def run():
            from backend.core.workflow import run_reasoning
            problem = (
                "All cats are mammals. All mammals are warm-blooded. "
                "Is it true that all cats are warm-blooded? "
                "Show the logical steps."
            )
            result = await run_reasoning(problem)
            assert result["final_answer"]
            # The answer must confirm the conclusion is true
            assert any(
                word in result["final_answer"].lower()
                for word in ["yes", "true", "correct", "warm-blooded"]
            )

        asyncio.run(run())

    def test_iterations_bounded(self):
        async def run():
            from backend.core.workflow import run_reasoning
            from backend.config import MAX_REASONING_ITERATIONS
            result = await run_reasoning(SAMPLE_PROBLEM)
            assert result["iterations"] <= MAX_REASONING_ITERATIONS

        asyncio.run(run())


# ── Prompt tests ──────────────────────────────────────────────────────────────

class TestPromptBuilders:
    @pytest.mark.unit
    def test_planner_prompt_contains_problem(self):
        from backend.prompts.planner_prompt import build_planner_prompt
        system, user = build_planner_prompt("What is 2+2?")
        assert "2+2" in user
        assert "JSON" in system

    @pytest.mark.unit
    def test_reasoner_prompt_contains_subtasks(self):
        from backend.prompts.reasoner_prompt import build_reasoner_prompt
        system, user = build_reasoner_prompt("test", [{"id": "t1"}])
        assert "t1" in user

    @pytest.mark.unit
    def test_verifier_prompt_contains_steps(self):
        from backend.prompts.verifier_prompt import build_verifier_prompt
        system, user = build_verifier_prompt(
            "problem", [], [{"step_number": 1}], "answer"
        )
        assert "step_number" in user

    @pytest.mark.unit
    def test_explainer_prompt_contains_problem(self):
        from backend.prompts.explainer_prompt import build_explainer_prompt
        system, user = build_explainer_prompt(
            "My problem", [], {}, "intermediate answer"
        )
        assert "My problem" in user
