from __future__ import annotations

import asyncio
import json

import pytest

from backend import db, reply_engine, voice_engine


class _FakeResp:
    def __init__(self, message=None, status=200):
        self.status_code = status
        self.headers = {}
        self._message = message
        self.text = "boom" if status >= 400 else ""

    def json(self):
        return {"choices": [{"message": self._message}]}


def _tool_call(name, args, cid="c1"):
    return {"content": None, "tool_calls": [{"id": cid, "type": "function",
            "function": {"name": name, "arguments": json.dumps(args)}}]}


def _install_fake_groq(monkeypatch, scripted):
    """scripted: list of _FakeResp returned in order, one per HTTP call."""
    calls = []

    class FakeClient:
        def __init__(self, *a, **k): pass
        async def __aenter__(self): return self
        async def __aexit__(self, *a): return False
        async def post(self, url, headers=None, json=None):
            calls.append(json)
            return scripted.pop(0)

    monkeypatch.setattr(reply_engine.httpx, "AsyncClient", FakeClient)
    monkeypatch.setenv("REPLY_ENGINE", "groq")
    monkeypatch.setenv("GROQ_API_KEY", "gsk_fake_but_not_placeholder")
    return calls


@pytest.fixture()
def fresh_db(tmp_path, monkeypatch):
    f = tmp_path / "c.db"
    monkeypatch.setenv("CLINIC_DB_PATH", str(f))
    db.init_db(f, force_reset=True)
    voice_engine.reset_sessions()
    reply_engine.reset_sessions()


def test_engine_selection(monkeypatch):
    monkeypatch.setenv("REPLY_ENGINE", "auto")
    monkeypatch.setenv("GROQ_API_KEY", "gsk_your_groq_api_key")
    assert reply_engine.active_reply_engine() == "rules"
    monkeypatch.setenv("GROQ_API_KEY", "gsk_realvalue123")
    assert reply_engine.active_reply_engine() == "groq"
    monkeypatch.setenv("REPLY_ENGINE", "rules")
    assert reply_engine.active_reply_engine() == "rules"


def test_llm_uses_tool_then_replies(fresh_db, monkeypatch):
    _install_fake_groq(monkeypatch, [
        _FakeResp(_tool_call("check_available_slots", {"specialty": "Dentistry", "date": "tomorrow"})),
        _FakeResp({"content": "Dr. Elena Rostova has openings tomorrow. Which time works?"}),
    ])
    out = asyncio.run(reply_engine.respond("s1", "any dentist tomorrow?"))
    assert out["reply_engine"] == "groq"
    assert out["tool_events"][0]["name"] == "check_available_slots"
    assert out["tool_events"][0]["result"]["open_slots_total"] > 0
    assert "Rostova" in out["reply"]


def test_booking_refused_without_readback_and_yes(fresh_db, monkeypatch):
    slot = db.query_slots(specialty="Dentistry", date="tomorrow")[0].id
    args = {"slot_id": slot, "patient_name": "Alice Morgan", "phone": "5550199", "confirmed": True}
    # Turn 1: model tries to book immediately with confirmed=true -> must be refused.
    _install_fake_groq(monkeypatch, [
        _FakeResp(_tool_call("book_appointment", args)),
        _FakeResp({"content": "Shall I confirm that booking?"}),
    ])
    out = asyncio.run(reply_engine.respond("s2", "book it for Alice Morgan 5550199"))
    assert out["tool_events"][0]["success"] is False
    assert out["schedule_changed"] is False
    assert db.query_slots(specialty="Dentistry", date="tomorrow")[0].is_booked is False


def test_booking_happens_after_readback_then_yes(fresh_db, monkeypatch):
    slot = db.query_slots(specialty="Dentistry", date="tomorrow")[0].id
    base = {"slot_id": slot, "patient_name": "Alice Morgan", "phone": "5550199", "reason": "Checkup"}
    _install_fake_groq(monkeypatch, [
        _FakeResp(_tool_call("book_appointment", {**base, "confirmed": False})),
        _FakeResp({"content": "Dentistry tomorrow for Alice Morgan. Shall I confirm?"}),
    ])
    r1 = asyncio.run(reply_engine.respond("s3", "dentist tomorrow, Alice Morgan, 5550199"))
    assert r1["awaiting_confirmation"] is True and r1["schedule_changed"] is False

    _install_fake_groq(monkeypatch, [
        _FakeResp(_tool_call("book_appointment", {**base, "confirmed": True})),
        _FakeResp({"content": "You're booked."}),
    ])
    r2 = asyncio.run(reply_engine.respond("s3", "yes please"))
    assert r2["schedule_changed"] is True
    assert r2["tool_events"][0]["result"]["status"] == "done"
    assert r2["awaiting_confirmation"] is False


def test_falls_back_to_rules_when_groq_fails(fresh_db, monkeypatch):
    async def _no_sleep(_): return None
    monkeypatch.setattr(reply_engine.asyncio, "sleep", _no_sleep)
    _install_fake_groq(monkeypatch, [_FakeResp(status=500)] * 3)
    out = asyncio.run(reply_engine.respond("s4", "do you have dentistry tomorrow"))
    assert out["reply_engine"] == "rules"
    assert out["tool_events"][0]["name"] == "check_available_slots"


def test_rate_limit_is_retried_then_succeeds(fresh_db, monkeypatch):
    async def _no_sleep(_): return None
    monkeypatch.setattr(reply_engine.asyncio, "sleep", _no_sleep)
    calls = _install_fake_groq(monkeypatch, [_FakeResp(status=429), _FakeResp({"content": "Hello there."})])
    out = asyncio.run(reply_engine.respond("s5", "hello"))
    assert out["reply_engine"] == "groq" and out["reply"] == "Hello there."
    assert len(calls) == 2


def test_mid_conversation_failure_does_not_derail_into_rules(fresh_db, monkeypatch):
    async def _no_sleep(_): return None
    monkeypatch.setattr(reply_engine.asyncio, "sleep", _no_sleep)
    _install_fake_groq(monkeypatch, [_FakeResp({"content": "Which specialty?"})])
    asyncio.run(reply_engine.respond("s6", "I want an appointment"))
    _install_fake_groq(monkeypatch, [_FakeResp(status=429)] * 3)
    out = asyncio.run(reply_engine.respond("s6", "dentistry"))
    assert out["reply_engine"] == "groq-retry"
    assert "say that again" in out["reply"]
    assert out["tool_events"] == []


def test_yes_after_plain_text_readback_books(fresh_db, monkeypatch):
    slot = db.query_slots(specialty="Dentistry", date="tomorrow")[0].id
    args = {"slot_id": slot, "patient_name": "Alice Morgan", "phone": "5550199", "reason": "Checkup", "confirmed": True}
    _install_fake_groq(monkeypatch, [_FakeResp({"content": "Alice Morgan, dentistry tomorrow. Shall I confirm?"})])
    asyncio.run(reply_engine.respond("s7", "dentist tomorrow Alice Morgan 5550199"))
    _install_fake_groq(monkeypatch, [_FakeResp(_tool_call("book_appointment", args)), _FakeResp({"content": "Booked."})])
    out = asyncio.run(reply_engine.respond("s7", "yes confirm"))
    assert out["schedule_changed"] is True
