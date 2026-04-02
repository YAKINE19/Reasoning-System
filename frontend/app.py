"""
Smart Reasoning System — Streamlit Frontend

Connects to the FastAPI backend and renders the full multi-agent reasoning trace
with subtasks, step-by-step reasoning, verification, and explanation panels.
"""
from __future__ import annotations

import os
import time
from typing import Any

import requests
import streamlit as st

# ── Config ─────────────────────────────────────────────────────────────────────
BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000")
API_REASON = f"{BACKEND_URL}/api/reason"
API_HEALTH = f"{BACKEND_URL}/api/health"
API_HISTORY = f"{BACKEND_URL}/api/history"
API_MODELS = f"{BACKEND_URL}/api/models"

# ── Page setup ─────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Smart Reasoning System",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown(
    """
<style>
    /* Confidence badge */
    .confidence-high   { color: #22c55e; font-weight: 700; }
    .confidence-medium { color: #f59e0b; font-weight: 700; }
    .confidence-low    { color: #ef4444; font-weight: 700; }

    /* Step cards */
    .step-card {
        background: #1e293b;
        border-left: 4px solid #6366f1;
        border-radius: 6px;
        padding: 12px 16px;
        margin-bottom: 10px;
    }
    .step-number {
        font-size: 0.75rem;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }

    /* Section headers */
    .section-header {
        font-size: 1.1rem;
        font-weight: 700;
        letter-spacing: 0.02em;
        padding: 4px 0 8px 0;
        border-bottom: 1px solid #334155;
        margin-bottom: 12px;
    }
</style>
""",
    unsafe_allow_html=True,
)


# ── Helpers ────────────────────────────────────────────────────────────────────

def _confidence_class(score: float) -> str:
    if score >= 0.75:
        return "confidence-high"
    elif score >= 0.5:
        return "confidence-medium"
    return "confidence-low"


def _confidence_emoji(score: float) -> str:
    if score >= 0.75:
        return "🟢"
    elif score >= 0.5:
        return "🟡"
    return "🔴"


def check_health() -> dict[str, Any] | None:
    try:
        r = requests.get(API_HEALTH, timeout=5)
        return r.json() if r.status_code == 200 else None
    except Exception:
        return None


def fetch_history() -> list[dict]:
    try:
        r = requests.get(API_HISTORY, timeout=5)
        if r.status_code == 200:
            return r.json().get("items", [])
    except Exception:
        pass
    return []


def call_reason(problem: str) -> dict[str, Any] | None:
    try:
        r = requests.post(API_REASON, json={"problem": problem}, timeout=300)
        if r.status_code == 200:
            return r.json()
        st.error(f"API error {r.status_code}: {r.text}")
        return None
    except requests.exceptions.ConnectionError:
        st.error("Cannot reach backend. Is the FastAPI server running on port 8000?")
        return None
    except Exception as exc:
        st.error(f"Unexpected error: {exc}")
        return None


# ── Sidebar ────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.title("🧠 Reasoning System")
    st.caption("Multi-agent AI · Fully Local · Free & Open-Source")
    st.divider()

    # Health
    health = check_health()
    if health:
        ollama_ok = health.get("ollama_connected", False)
        model_ok = health.get("model_available", False)
        model_name = health.get("model", "unknown")
        mem_count = health.get("memory_entries", 0)

        st.markdown("**System Status**")
        col1, col2 = st.columns(2)
        col1.metric("Ollama", "✅ Up" if ollama_ok else "❌ Down")
        col2.metric("Model", "✅ Ready" if model_ok else "⚠️ Missing")
        st.caption(f"Model: `{model_name}`")
        st.caption(f"Memory entries: {mem_count}")

        # Warn if model is too small for reliable structured reasoning
        model_params = model_name.split(":")[-1] if ":" in model_name else ""
        is_tiny = any(
            model_name.startswith(prefix)
            for prefix in ("llama3.2:1b", "llama3.1:1b", "tinyllama", "phi3:mini")
        ) or model_params in ("1b", "0.5b")
        if is_tiny:
            st.warning(
                f"**{model_name}** is a 1B parameter model — reasoning quality "
                "will be limited. For best results pull a larger model:\n\n"
                "```\nollama pull llama3.2:3b\n# or\nollama pull mistral:7b\n```",
                icon="⚠️",
            )
    else:
        st.error("Backend offline — start the FastAPI server first.")

    st.divider()

    # Example problems
    st.markdown("**Example Problems**")
    examples = [
        "If a train travels at 60 mph and needs to cover 210 miles, but must stop for 30 minutes at the halfway point, what is the total travel time?",
        "Explain the trolley problem and evaluate each ethical framework's answer (utilitarianism, deontology, virtue ethics).",
        "A farmer has 17 sheep. All but 9 die. How many sheep are left, and why does this problem often confuse people?",
        "Design a strategy for a small coffee shop to increase revenue by 30% in 6 months without raising prices.",
        "If all roses are flowers, and some flowers fade quickly, can we conclude that some roses fade quickly? Explain the logical structure.",
    ]
    for i, ex in enumerate(examples):
        if st.button(f"Example {i+1}", key=f"ex_{i}", use_container_width=True):
            st.session_state["problem_input"] = ex

    st.divider()

    # History
    st.markdown("**Recent Sessions**")
    history = fetch_history()
    if history:
        for item in history[:5]:
            with st.expander(item["problem"][:50] + "…", expanded=False):
                st.caption(f"Confidence: {item['confidence']:.0%}")
                st.write(item["final_answer"][:200] + "…")
    else:
        st.caption("No history yet.")


# ── Main panel ─────────────────────────────────────────────────────────────────

st.title("Smart Reasoning System")
st.markdown(
    "Enter any complex problem. The system will **decompose** it, "
    "**reason step-by-step**, **self-verify**, and **explain** its answer."
)

problem_text = st.text_area(
    "Problem / Question",
    value=st.session_state.get("problem_input", ""),
    height=120,
    placeholder="Type your problem here… e.g. 'If all A are B, and all B are C, what can we conclude about A and C?'",
    key="problem_area",
)

col_btn, col_clear = st.columns([1, 5])
run_clicked = col_btn.button("🚀 Solve", type="primary", use_container_width=True)
if col_clear.button("Clear", use_container_width=False):
    st.session_state["problem_input"] = ""
    st.rerun()

# ── Run pipeline ───────────────────────────────────────────────────────────────

if run_clicked and problem_text.strip():
    st.divider()

    with st.status("Running multi-agent reasoning pipeline…", expanded=True) as status:
        st.write("🗺️ **Planner**: decomposing problem into subtasks…")
        t_start = time.time()
        result = call_reason(problem_text.strip())
        elapsed = time.time() - t_start

        if result is None:
            status.update(label="Pipeline failed.", state="error")
            st.stop()

        st.write("🧠 **Reasoner**: building step-by-step reasoning…")
        st.write("✅ **Verifier**: checking logical consistency…")
        st.write("💡 **Explainer**: generating explanation…")
        status.update(
            label=f"Done in {elapsed:.1f}s — {result['iterations']} reasoning iteration(s)",
            state="complete",
            expanded=False,
        )

    # ── Final answer ──────────────────────────────────────────────────────────
    conf = result["explanation"]["confidence_score"]
    conf_class = _confidence_class(conf)
    conf_emoji = _confidence_emoji(conf)

    st.markdown("## Final Answer")
    st.success(result["final_answer"])

    meta_cols = st.columns(4)
    meta_cols[0].metric("Confidence", f"{conf:.0%}")
    meta_cols[1].metric("Subtasks", len(result["subtasks"]))
    meta_cols[2].metric("Reasoning Steps", len(result["reasoning_steps"]))
    meta_cols[3].metric("Iterations", result["iterations"])

    st.caption(
        f"Model: `{result['model_used']}` · Session: `{result['session_id'][:8]}…`"
    )

    st.divider()

    # ── Tabs ──────────────────────────────────────────────────────────────────
    tab_plan, tab_reason, tab_verify, tab_explain = st.tabs(
        ["🗺️ Plan", "🧠 Reasoning", "✅ Verification", "💡 Explanation"]
    )

    # Plan tab
    with tab_plan:
        st.markdown(
            f"<div class='section-header'>Problem Decomposition</div>",
            unsafe_allow_html=True,
        )
        st.caption(f"Strategy: {result.get('execution_strategy', 'N/A')}")
        st.caption(f"Problem type: {result.get('problem_type', 'unknown').capitalize()}")
        st.markdown("")

        for st_task in result["subtasks"]:
            complexity = st_task.get("estimated_complexity", "medium")
            badge = {"low": "🟢", "medium": "🟡", "high": "🔴"}.get(complexity, "⚪")
            deps = st_task.get("dependencies", [])
            dep_str = f" · Depends on: {', '.join(deps)}" if deps else ""

            with st.expander(
                f"{badge} **{st_task['id']}** — {st_task['title']}", expanded=True
            ):
                st.write(st_task["description"])
                st.caption(f"Complexity: {complexity}{dep_str}")

    # Reasoning tab
    with tab_reason:
        st.markdown(
            "<div class='section-header'>Step-by-Step Reasoning Chain</div>",
            unsafe_allow_html=True,
        )

        for step in result["reasoning_steps"]:
            step_conf = step.get("confidence", 0.8)
            conf_icon = _confidence_emoji(step_conf)

            with st.expander(
                f"Step {step['step_number']} · {step['subtask_id']} {conf_icon}",
                expanded=True,
            ):
                cols = st.columns([1, 1])
                with cols[0]:
                    st.markdown("**💭 Thought**")
                    st.info(step["thought"])
                    st.markdown("**⚙️ Action**")
                    st.write(step["action"])
                with cols[1]:
                    st.markdown("**📌 Result**")
                    st.success(step["result"])
                    st.caption(f"Confidence: {step_conf:.0%}")

    # Verification tab
    with tab_verify:
        vr = result["verification"]
        st.markdown(
            "<div class='section-header'>Logical Consistency Audit</div>",
            unsafe_allow_html=True,
        )

        v_cols = st.columns(3)
        v_cols[0].metric(
            "Valid",
            "Yes ✅" if vr.get("is_valid") else "No ❌",
        )
        v_cols[1].metric(
            "Consistency Score",
            f"{vr.get('logical_consistency_score', 0):.0%}",
        )
        v_cols[2].metric(
            "Revision Needed",
            "Yes" if vr.get("needs_revision") else "No",
        )

        if vr.get("verification_notes"):
            st.markdown("**Verification Notes**")
            st.write(vr["verification_notes"])

        issues = vr.get("issues", [])
        if issues:
            st.markdown("**Issues Found**")
            for issue in issues:
                st.warning(issue)
        else:
            st.success("No logical issues detected.")

        if vr.get("revision_guidance"):
            st.markdown("**Revision Guidance**")
            st.info(vr["revision_guidance"])

    # Explanation tab
    with tab_explain:
        exp = result["explanation"]
        st.markdown(
            "<div class='section-header'>Full Explanation</div>",
            unsafe_allow_html=True,
        )

        st.markdown("**Summary**")
        st.write(exp.get("summary", ""))

        e_cols = st.columns(2)

        with e_cols[0]:
            assumptions = exp.get("assumptions", [])
            if assumptions:
                st.markdown("**Assumptions Made**")
                for a in assumptions:
                    st.markdown(f"- {a}")

            key_insights = exp.get("key_insights", [])
            if key_insights:
                st.markdown("**Key Insights**")
                for ki in key_insights:
                    st.markdown(f"- {ki}")

        with e_cols[1]:
            alt_paths = exp.get("alternative_paths", [])
            if alt_paths:
                st.markdown("**Alternative Reasoning Paths**")
                for ap in alt_paths:
                    with st.expander(ap.get("description", "Alternative"), expanded=False):
                        st.write(ap.get("trade_off", ""))

elif run_clicked and not problem_text.strip():
    st.warning("Please enter a problem first.")

# ── Footer ─────────────────────────────────────────────────────────────────────
st.divider()
st.caption(
    "Smart Reasoning System · Powered by Ollama + LangGraph + numpy vector memory · 100% Free & Local"
)
