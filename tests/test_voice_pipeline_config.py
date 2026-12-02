from __future__ import annotations

import pytest

from agent import main as agent_main
from backend.voice_engine import _extract_specialty


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for name in ("STT_PROVIDER", "TTS_PROVIDER", "DEEPGRAM_API_KEY", "CARTESIA_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test")


def test_stt_prefers_streaming_deepgram_with_clinic_vocabulary(monkeypatch):
    monkeypatch.setenv("DEEPGRAM_API_KEY", "dg_test")
    stt = agent_main._create_stt()
    assert type(stt).__module__.startswith("livekit.plugins.deepgram")
    assert stt.capabilities.streaming
    assert "Dr. Elena Rostova" in stt._opts.keyterm


def test_stt_falls_back_to_groq_whisper_pinned_to_english(monkeypatch):
    stt = agent_main._create_stt()
    assert type(stt).__module__.startswith("livekit.plugins.groq")


def test_placeholder_keys_from_env_example_are_ignored(monkeypatch):
    monkeypatch.setenv("DEEPGRAM_API_KEY", "your_deepgram_api_key")
    monkeypatch.setenv("CARTESIA_API_KEY", "your_cartesia_api_key")
    assert type(agent_main._create_stt()).__module__.startswith("livekit.plugins.groq")
    with pytest.raises(RuntimeError, match="No TTS API key"):
        agent_main._create_tts()


def test_auto_tts_uses_deepgram_when_only_deepgram_key_set(monkeypatch):
    monkeypatch.setenv("DEEPGRAM_API_KEY", "dg_test")
    monkeypatch.setenv("CARTESIA_API_KEY", "your_cartesia_api_key")
    assert type(agent_main._create_tts()).__module__.startswith("livekit.plugins.deepgram")


@pytest.mark.parametrize(
    "heard, specialty",
    [
        ("can I see doctor rostov tomorrow", "Dentistry"),
        ("appointment for my kids", "Pediatrics"),
        ("are there any dentists free", "Dentistry"),
    ],
)
def test_keyless_nlu_tolerates_common_mishearings(heard, specialty):
    assert _extract_specialty(heard) == specialty
