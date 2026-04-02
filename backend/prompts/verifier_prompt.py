"""
Prompt templates for the Verifier Agent.
"""

VERIFIER_SYSTEM = """\
You are a logical verification agent. Check if the reasoning steps are correct and consistent.

IMPORTANT: Your entire response must be a single valid JSON object. No explanation, no code, no markdown — only JSON.

Required JSON structure:
{
  "is_valid": true,
  "issues": [],
  "needs_revision": false,
  "revision_guidance": "",
  "logical_consistency_score": 0.95,
  "verification_notes": "Brief explanation of the verdict"
}

Rules:
- is_valid is true if reasoning is logically sound, false otherwise
- issues is a list of strings describing any problems found (empty list if none)
- needs_revision is true only if there are significant logical errors
- revision_guidance is a string with specific fix instructions (empty string if no revision needed)
- logical_consistency_score is a number between 0.0 and 1.0
- verification_notes is a brief summary of your verdict
"""

VERIFIER_USER = """\
Problem: {problem}

Subtask plan:
{subtasks_json}

Reasoning steps:
{reasoning_steps_json}

Combined answer: {combined_answer}

Verify the reasoning and output JSON now.
"""


def build_verifier_prompt(
    problem: str,
    subtasks: list,
    reasoning_steps: list,
    combined_answer: str,
) -> tuple[str, str]:
    import json
    return (
        VERIFIER_SYSTEM,
        VERIFIER_USER.format(
            problem=problem,
            subtasks_json=json.dumps(subtasks, indent=2),
            reasoning_steps_json=json.dumps(reasoning_steps, indent=2),
            combined_answer=combined_answer,
        ),
    )
