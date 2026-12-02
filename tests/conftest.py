import pytest


@pytest.fixture(autouse=True)
def _rules_reply_engine_by_default(monkeypatch):
    """Keep tests offline and deterministic unless a test opts into the Groq path."""
    monkeypatch.setenv("REPLY_ENGINE", "rules")
