"""
Prompt templates for the Reasoning Agent.
"""

REASONER_SYSTEM = """\
You are a step-by-step reasoning agent. Reason through the given subtasks carefully.

IMPORTANT: Your entire response must be a single valid JSON object. No explanation, no code, no markdown — only JSON.

Required JSON structure:
{
  "reasoning_steps": [
    {
      "step_number": 1,
      "subtask_id": "task_1",
      "thought": "My reasoning about this step",
      "action": "The logical operation I perform",
      "result": "The conclusion I reach",
      "confidence": 0.9
    }
  ],
  "combined_intermediate_answer": "Short synthesis of all results"
}

Rules:
- Create one step per subtask
- step_number starts at 1 and increments
- subtask_id matches the id from the subtask list
- confidence is a number between 0.0 and 1.0
- thought explains your reasoning
- action describes what you do (calculate, deduce, compare, etc.)
- result states the conclusion clearly
"""

REASONER_USER = """\
Problem: {problem}

Subtasks to reason through:
{subtasks_json}

Previous reasoning (if revising): {previous_steps}

Revision guidance (if any): {revision_guidance}

Output your step-by-step reasoning as JSON now.
"""


def build_reasoner_prompt(
    problem: str,
    subtasks: list,
    previous_steps: str = "None",
    revision_guidance: str = "None",
) -> tuple[str, str]:
    import json
    subtasks_json = json.dumps(subtasks, indent=2)
    return (
        REASONER_SYSTEM,
        REASONER_USER.format(
            problem=problem,
            subtasks_json=subtasks_json,
            previous_steps=previous_steps,
            revision_guidance=revision_guidance,
        ),
    )
