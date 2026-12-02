from __future__ import annotations

import json

import httpx
import pytest
from fastapi.testclient import TestClient

from agent.main import ClinicReceptionistAgent
from agent.tools import ClinicAPIClient
from backend import db, voice_engine
from backend.main import app


@pytest.fixture()
def client(tmp_path, monkeypatch):
    db_file = tmp_path / "voice_edge.db"
    monkeypatch.setenv("CLINIC_DB_PATH", str(db_file))
    db.init_db(db_file, force_reset=True)
    voice_engine.reset_sessions()
    with TestClient(app) as test_client:
        yield test_client


def test_keyless_voice_verify_repeat_correction_and_silence(client: TestClient):
    sid = "test-session-1"

    # 1. Silence handling
    silence_resp = client.post(
        "/api/voice/turn",
        json={"session_id": sid, "transcript": "", "event": "silence"},
    )
    assert silence_resp.status_code == 200
    assert "still there" in silence_resp.json()["reply"].lower()
    assert len(client.get("/api/appointments").json()) == 2

    # 2. Check dental slots tomorrow
    t1 = client.post(
        "/api/voice/turn",
        json={"session_id": sid, "transcript": "Do you have dentistry slots tomorrow?"},
    ).json()
    assert t1["tool_events"][0]["name"] == "check_available_slots"
    assert t1["schedule_changed"] is False
    assert len(client.get("/api/appointments").json()) == 2

    # 3. Provide slot + name + phone -> MUST read back and ask "Shall I confirm?" WITHOUT writing DB
    t2 = client.post(
        "/api/voice/turn",
        json={
            "session_id": sid,
            "transcript": "Book the 9 AM slot. My name is Jordan Lee and phone is 555-0184.",
        },
    ).json()
    assert t2["awaiting_confirmation"] is True
    assert t2["schedule_changed"] is False
    assert "Jordan Lee" in t2["reply"]
    assert "Shall I confirm?" in t2["reply"]
    assert len(client.get("/api/appointments").json()) == 2

    # 4. Repeat request -> repeats verification read-back verbatim without booking
    t3 = client.post(
        "/api/voice/turn",
        json={"session_id": sid, "transcript": "Sorry, can you repeat that?"},
    ).json()
    assert "Jordan Lee" in t3["reply"]
    assert "Shall I confirm?" in t3["reply"]
    assert len(client.get("/api/appointments").json()) == 2

    # 5. Caller corrects misheard name -> re-reads back without booking yet
    t4 = client.post(
        "/api/voice/turn",
        json={"session_id": sid, "transcript": "No, my name is Jordan Ray."},
    ).json()
    assert t4["awaiting_confirmation"] is True
    assert "Jordan Ray" in t4["reply"]
    assert "Shall I confirm?" in t4["reply"]
    assert len(client.get("/api/appointments").json()) == 2

    # 6. Caller confirms -> NOW writes booking to SQLite
    t5 = client.post(
        "/api/voice/turn",
        json={"session_id": sid, "transcript": "Yes, confirm it."},
    ).json()
    assert t5["schedule_changed"] is True
    assert t5["awaiting_confirmation"] is False
    assert t5["tool_events"][0]["name"] == "book_appointment"
    appts = client.get("/api/appointments").json()
    assert len(appts) == 3
    assert any(a["patient_name"] == "Jordan Ray" for a in appts)


@pytest.mark.asyncio
async def test_livekit_agent_tool_requires_confirmation(tmp_path, monkeypatch):
    db_file = tmp_path / "lk_confirm.db"
    monkeypatch.setenv("CLINIC_DB_PATH", str(db_file))
    db.init_db(db_file, force_reset=True)

    transport = httpx.ASGITransport(app=app)
    api_client = ClinicAPIClient(base_url="http://testserver", transport=transport)
    agent = ClinicReceptionistAgent(api_client=api_client)
    try:
        slots = await api_client.check_available_slots(specialty="Dentistry")
        slot_id = slots["slots"][0]["id"]

        # Unconfirmed call must NOT write to DB
        unconfirmed_raw = await agent.book_appointment(
            None,  # type: ignore[arg-type]
            slot_id=slot_id,
            patient_name="Taylor Brooks",
            phone="555-0166",
            reason="Dental exam",
            confirmed=False,
        )
        unconfirmed = json.loads(unconfirmed_raw)
        assert unconfirmed["status"] == "awaiting_confirmation"
        assert unconfirmed["database_written"] is False
        assert len(db.list_appointments(db_file)) == 2

        # Confirmed call writes to DB
        confirmed_raw = await agent.book_appointment(
            None,  # type: ignore[arg-type]
            slot_id=slot_id,
            patient_name="Taylor Brooks",
            phone="555-0166",
            reason="Dental exam",
            confirmed=True,
        )
        confirmed = json.loads(confirmed_raw)
        assert confirmed["booking_id"].startswith("BK-")
        assert len(db.list_appointments(db_file)) == 3
    finally:
        await api_client.close()


def test_lowercase_spoken_transcripts_and_specialty_switch(tmp_path, monkeypatch):
    db_file = tmp_path / "voice_nlu.db"
    monkeypatch.setenv("CLINIC_DB_PATH", str(db_file))
    db.init_db(db_file, force_reset=True)
    voice_engine.reset_sessions()

    sid = "nlu-lowercase-1"
    # Offer dentistry slots first
    r1 = voice_engine.process_voice_turn(sid, "do you have dentistry tomorrow")
    assert r1["tool_events"][0]["name"] == "check_available_slots"
    assert "Dentistry" in r1["reply"]

    # Switch specialty mid-flow; must NOT reuse dentistry slots
    r2 = voice_engine.process_voice_turn(sid, "actually dermatology at ten am")
    assert r2["tool_events"][0]["name"] == "check_available_slots"
    assert "Marcus Chen" in r2["reply"] or "Dermatology" in r2["reply"]

    # Lowercase name + trailing 'and' + spoken time
    r3 = voice_engine.process_voice_turn(
        sid,
        "book at nine am my name is jordan lee and phone is five five five zero one eight four",
    )
    assert r3["awaiting_confirmation"] is True
    assert "Jordan Lee" in r3["reply"]
    assert "Jordan Lee And" not in r3["reply"]
    assert "5 5 5, 0 1 8 4" in r3["reply"]
    assert "Dermatology" in r3["reply"]


def test_extract_time_avoids_non_time_numbers():
    assert voice_engine._extract_time_preference("I have 2 teeth hurting") is None
    assert voice_engine._extract_time_preference("nine thirty am") == "09:30"
    assert voice_engine._extract_time_preference("at 2") == "14:00"
    assert voice_engine._extract_name("my name is john") == "John"


def test_local_voice_tts_and_audio_roundtrip(client: TestClient):
    health = client.get("/api/health").json()
    if not health.get("local_stt_available") or not health.get("local_tts_available"):
        pytest.skip("Offline SAPI speech not available on this OS")

    tts_resp = client.post(
        "/api/voice/tts",
        json={"text": "Do you have dentistry slots tomorrow"},
    )
    assert tts_resp.status_code == 200
    assert tts_resp.headers["content-type"].startswith("audio/wav")
    wav_bytes = tts_resp.content
    assert len(wav_bytes) > 44

    audio_resp = client.post(
        "/api/voice/audio?session_id=local-vad-test",
        content=wav_bytes,
        headers={"Content-Type": "audio/wav"},
    )
    assert audio_resp.status_code == 200
    body = audio_resp.json()
    if health.get("faster_whisper_available"):
        assert body["stt_provider"].startswith("faster-whisper:")
    assert "dentistry" in body["transcript"].lower()
    assert body["tool_events"][0]["name"] == "check_available_slots"
    assert "Dentistry" in body["reply"]


def test_faster_whisper_provider_selection_and_livekit_adapter(monkeypatch):
    from livekit.agents import stt
    from livekit.plugins import silero

    from agent.main import FasterWhisperSTT, _create_stt
    from backend import local_speech

    assert local_speech.faster_whisper_supported() is True
    monkeypatch.delenv("STT_PROVIDER", raising=False)
    assert local_speech.active_local_stt_provider() == "faster-whisper"

    monkeypatch.setenv("STT_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test_key_value")
    assert local_speech.active_local_stt_provider() == "groq"

    monkeypatch.setenv("STT_PROVIDER", "faster-whisper")
    assert local_speech.active_local_stt_provider() == "faster-whisper"

    vad = silero.VAD.load()
    lk_stt = _create_stt(vad)
    assert isinstance(lk_stt, stt.StreamAdapter)
    assert isinstance(lk_stt.wrapped_stt, FasterWhisperSTT)
    assert lk_stt.provider == "faster-whisper"


def test_booking_for_doctor_asks_for_patient_name(tmp_path, monkeypatch):
    db_file = tmp_path / "doctor_booking.db"
    monkeypatch.setenv("CLINIC_DB_PATH", str(db_file))
    db.init_db(db_file, force_reset=True)
    voice_engine.reset_sessions()

    sid = "doctor-name-1"
    # "for Dr. Elena Rostova" must NOT extract "Dr" as patient name
    assert voice_engine._extract_name("I would like to book an appointment for Dr. Elena Rostova") is None

    r1 = voice_engine.process_voice_turn(
        sid, "I would like to book an appointment for Dr. Elena Rostova"
    )
    assert "Dr. Elena Rostova" in r1["reply"]
    assert "patient's full name" in r1["reply"].lower()

    # Bare patient name reply should be captured cleanly
    r2 = voice_engine.process_voice_turn(sid, "Alice Morgan")
    assert "Alice Morgan" in r2["reply"]

    r3 = voice_engine.process_voice_turn(sid, "9 AM, phone 555-0199")
    assert r3["awaiting_confirmation"] is True
    assert "Alice Morgan" in r3["reply"]
    assert "Dr. Elena Rostova" in r3["reply"]


def test_all_specialties_and_switching(client: TestClient):
    # DB slot queries work even with variant specialty terms
    for term, expected in [
        ("Dermatologist", "Dermatology"),
        ("Pediatrician", "Pediatrics"),
        ("Dental", "Dentistry"),
        ("General", "General Medicine"),
    ]:
        slots = client.get("/api/slots", params={"specialty": term}).json()
        assert len(slots) > 0
        assert all(s["specialty"] == expected for s in slots)

    sid = "multi-spec-1"
    # Book Dentistry first
    r1 = client.post(
        "/api/voice/turn",
        json={"session_id": sid, "transcript": "Book dentistry at 9 AM, my name is Sam Lee, phone 555-0111"},
    ).json()
    assert r1["awaiting_confirmation"] is True

    # Switch specialty mid-confirmation -> switches to Pediatrics instead of staying stuck on Dentistry
    r2 = client.post(
        "/api/voice/turn",
        json={"session_id": sid, "transcript": "Actually I want pediatrics for my kids"},
    ).json()
    assert "Pediatrics" in r2["reply"]
    assert "Priya Nair" in r2["reply"]

    # Ask for other specialties
    r3 = client.post(
        "/api/voice/turn",
        json={"session_id": sid, "transcript": "What other specialties do you have?"},
    ).json()
    for spec in ("General Medicine", "Dentistry", "Dermatology", "Pediatrics"):
        assert spec in r3["reply"]
