"""
pytest configuration.

Registers custom marks and — critically — patches all Ollama network calls
for unit tests so they never touch a live Ollama instance.
The patch is applied automatically to every test marked @pytest.mark.unit.
"""
from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest


def pytest_configure(config):
    config.addinivalue_line("markers", "unit: fast tests that do not require Ollama")
    config.addinivalue_line(
        "markers", "integration: tests that require a running Ollama instance"
    )


# ── Auto-patch Ollama for all unit tests ──────────────────────────────────────

_FAKE_MODEL = "test-model:mock"
_FAKE_MODELS_RESPONSE = {"models": [{"model": _FAKE_MODEL}]}


@pytest.fixture(autouse=True)
def _mock_ollama_for_unit_tests(request):
    """
    If the test is marked @pytest.mark.unit, patch every Ollama network call
    so tests run in <1 second without a running Ollama daemon.
    """
    if "unit" not in request.keywords:
        yield  # integration tests: no patching
        return

    # Build a fake ollama.Client whose methods return plausible stubs
    fake_client = MagicMock()
    fake_client.list.return_value = _FAKE_MODELS_RESPONSE
    fake_client.embed.return_value = {"embeddings": [[0.1, 0.2, 0.3]]}
    fake_client.chat.return_value = {"message": {"content": "{}"}}

    # Also reset the lru_cache so model discovery re-runs with the patched client
    with (
        patch("ollama.Client", return_value=fake_client),
        patch(
            "backend.core.llm_client.get_active_model",
            return_value=_FAKE_MODEL,
        ),
    ):
        # Clear any cached model from a previous test run
        try:
            from backend.core.llm_client import get_active_model
            get_active_model.cache_clear()
        except Exception:
            pass

        yield

        # Clear again after the test
        try:
            from backend.core.llm_client import get_active_model
            get_active_model.cache_clear()
        except Exception:
            pass
