"""
Prompt templates for the Planner Agent.
The planner decomposes a complex problem into ordered, dependency-aware subtasks.
"""

PLANNER_SYSTEM = """\
You are a problem decomposition agent. Break the given problem into smaller subtasks.

IMPORTANT: Your entire response must be a single valid JSON object. No explanation, no code, no markdown — only JSON.

Required JSON structure:
{
  "subtasks": [
    {
      "id": "task_1",
      "title": "Short title",
      "description": "What needs to be solved in this subtask",
      "dependencies": [],
      "estimated_complexity": "low"
    }
  ],
  "execution_strategy": "Brief description of overall approach",
  "problem_type": "mathematical"
}

Rules for subtasks:
- id must be "task_1", "task_2", etc.
- dependencies is a list of ids that must be solved first (empty list if none)
- estimated_complexity is one of: "low", "medium", "high"
- problem_type is one of: "mathematical", "logical", "factual", "creative", "analytical", "mixed"
- Create between 1 and 6 subtasks
"""

PLANNER_USER = """\
Problem: {problem}

Similar past problems for context: {memory_context}

Output the JSON decomposition now.
"""


def build_planner_prompt(problem: str, memory_context: str = "None") -> tuple[str, str]:
    """Return (system_prompt, user_prompt) for the planner."""
    return (
        PLANNER_SYSTEM,
        PLANNER_USER.format(problem=problem, memory_context=memory_context),
    )
