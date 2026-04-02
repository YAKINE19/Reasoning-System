"""
Thin wrapper around the Ollama Python client.

Features:
- Auto-detects which model is actually installed.
- Uses Ollama format="json" to force valid JSON output.
- Configurable per-call timeout (OLLAMA_CHAT_TIMEOUT env var, default 180s).
- Robust JSON extraction with brace-balancing.
- Plain-text fallback call for agents that need prose answers.
- Retry logic via tenacity.
- Async-safe: blocking calls run in a thread-pool executor.
"""
from __future__ import annotations

import asyncio
import json
import logging
import re
from functools import lru_cache
from typing import Any

import ollama
from tenacity import retry, stop_after_attempt, wait_exponential

from backend.config import (
    OLLAMA_CHAT_TIMEOUT,
    OLLAMA_EMBED_TIMEOUT,
    OLLAMA_FALLBACK_MODELS,
    OLLAMA_HOST,
    OLLAMA_MODEL,
    PLANNING_TEMPERATURE,
    REASONING_TEMPERATURE,
)

logger = logging.getLogger(__name__)


# ── Model discovery ────────────────────────────────────────────────────────────

@lru_cache(maxsize=1)
def get_active_model() -> str:
    """Return the first model that is actually pulled in Ollama."""
    try:
        client = ollama.Client(host=OLLAMA_HOST, timeout=10)
        available = {m["model"] for m in client.list()["models"]}

        candidates = [OLLAMA_MODEL] + OLLAMA_FALLBACK_MODELS
        for candidate in candidates:
            if candidate in available:
                logger.info("Using Ollama model: %s", candidate)
                return candidate
            base = candidate.split(":")[0]
            for full in available:
                if full.startswith(base):
                    logger.info("Using Ollama model (loose match): %s", full)
                    return full

        logger.warning(
            "None of the configured models are pulled. Falling back to: %s", OLLAMA_MODEL
        )
        return OLLAMA_MODEL
    except Exception as exc:
        logger.error("Could not connect to Ollama: %s", exc)
        return OLLAMA_MODEL


def is_ollama_healthy() -> tuple[bool, bool]:
    """Return (connected, model_available)."""
    try:
        client = ollama.Client(host=OLLAMA_HOST, timeout=10)
        models = {m["model"] for m in client.list()["models"]}
        active = get_active_model()
        model_ok = active in models or any(
            full.startswith(active.split(":")[0]) for full in models
        )
        return True, model_ok
    except Exception:
        return False, False


# ── JSON extraction ────────────────────────────────────────────────────────────

def _fix_trailing_braces(text: str) -> str:
    open_count = text.count("{") - text.count("}")
    if open_count < 0:
        for _ in range(-open_count):
            idx = text.rfind("}")
            if idx == -1:
                break
            text = text[:idx] + text[idx + 1:]
    elif open_count > 0:
        text = text + "}" * open_count
    return text


def extract_json(text: str) -> Any:
    """
    Robustly extract a JSON object or array from an LLM response.
    Handles markdown fences, <think> blocks, and brace imbalances.
    """
    text = re.sub(r"<think>[\s\S]*?</think>", "", text, flags=re.IGNORECASE).strip()

    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text)
    if fence_match:
        candidate = fence_match.group(1).strip()
        for attempt in (candidate, _fix_trailing_braces(candidate)):
            try:
                return json.loads(attempt)
            except json.JSONDecodeError:
                pass

    for attempt in (text, _fix_trailing_braces(text)):
        try:
            return json.loads(attempt)
        except json.JSONDecodeError:
            pass

    for pattern in (r"(\{[\s\S]*\})", r"(\[[\s\S]*\])"):
        match = re.search(pattern, text)
        if match:
            candidate = match.group(1)
            for attempt in (candidate, _fix_trailing_braces(candidate)):
                try:
                    return json.loads(attempt)
                except json.JSONDecodeError:
                    pass

    raise ValueError(f"Could not extract JSON from LLM response:\n{text[:500]}")


# ── LLM calls ─────────────────────────────────────────────────────────────────

def _make_client() -> ollama.Client:
    """Chat client with the configured timeout."""
    return ollama.Client(host=OLLAMA_HOST, timeout=OLLAMA_CHAT_TIMEOUT)


def _make_embed_client() -> ollama.Client:
    return ollama.Client(host=OLLAMA_HOST, timeout=OLLAMA_EMBED_TIMEOUT)


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=10))
def _call_ollama_sync(
    system_prompt: str,
    user_prompt: str,
    temperature: float = REASONING_TEMPERATURE,
) -> str:
    """Blocking JSON-mode call to Ollama with timeout."""
    model = get_active_model()
    logger.debug("Sending JSON chat request to model %s (timeout=%ss)…", model, OLLAMA_CHAT_TIMEOUT)
    response = _make_client().chat(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        format="json",
        options={"temperature": temperature},
    )
    return response["message"]["content"]


@retry(stop=stop_after_attempt(2), wait=wait_exponential(multiplier=1, min=2, max=8))
def _call_ollama_plain_sync(
    system_prompt: str,
    user_prompt: str,
    temperature: float,
) -> str:
    """Blocking plain-text call — no format="json" constraint."""
    model = get_active_model()
    logger.debug("Sending plain-text chat request to model %s…", model)
    response = _make_client().chat(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        options={"temperature": temperature},
    )
    return response["message"]["content"]


# ── Async wrappers ─────────────────────────────────────────────────────────────

async def call_llm(
    system_prompt: str,
    user_prompt: str,
    temperature: float = REASONING_TEMPERATURE,
) -> str:
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(
        None, _call_ollama_sync, system_prompt, user_prompt, temperature
    )


async def call_llm_json(
    system_prompt: str,
    user_prompt: str,
    temperature: float = REASONING_TEMPERATURE,
) -> Any:
    """Call the LLM with format='json' and return parsed JSON."""
    raw = await call_llm(system_prompt, user_prompt, temperature)
    return extract_json(raw)


async def call_llm_plain(
    system_prompt: str,
    user_prompt: str,
    temperature: float = REASONING_TEMPERATURE,
) -> str:
    """Plain-text fallback call — used when structured JSON yields empty results."""
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(
        None, _call_ollama_plain_sync, system_prompt, user_prompt, temperature
    )
