"""
Prompt templates for the Explainer Agent.
"""

EXPLAINER_SYSTEM = """\
You are an explanation agent. Synthesise the reasoning into a clear final answer.

IMPORTANT: Your entire response must be a single valid JSON object. No explanation, no code, no markdown — only JSON.

Required JSON structure:
{
  "final_answer": "Direct complete answer to the original problem",
  "summary": "2-3 sentence explanation of how the answer was reached",
  "confidence_score": 0.9,
  "assumptions": ["assumption 1", "assumption 2"],
  "alternative_paths": [
    {
      "description": "Alternative approach description",
      "trade_off": "Why this approach was not chosen"
    }
  ],
  "key_insights": ["insight 1", "insight 2"]
}

Rules:
- final_answer must directly answer the original problem in plain language
- confidence_score is a number between 0.0 and 1.0
- assumptions lists any assumptions made during reasoning (can be empty list)
- alternative_paths lists other ways to approach the problem (include at least one)
- key_insights lists non-obvious conclusions (can be empty list)
"""

EXPLAINER_USER = """\
Problem: {problem}

Reasoning steps:
{reasoning_steps_json}

Verification result:
{verification_json}

Combined intermediate answer: {combined_answer}

Output the final explanation as JSON now.
"""


def build_explainer_prompt(
    problem: str,
    reasoning_steps: list,
    verification: dict,
    combined_answer: str,
) -> tuple[str, str]:
    import json
    return (
        EXPLAINER_SYSTEM,
        EXPLAINER_USER.format(
            problem=problem,
            reasoning_steps_json=json.dumps(reasoning_steps, indent=2),
            verification_json=json.dumps(verification, indent=2),
            combined_answer=combined_answer,
        ),
    )
