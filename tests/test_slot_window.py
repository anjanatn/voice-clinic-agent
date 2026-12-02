from __future__ import annotations

from datetime import datetime, timedelta

import pytest
from fastapi.testclient import TestClient

from backend import db
from backend.main import app

SLOTS_PER_DAY = len(db.DOCTORS) * len(db.DAILY_TIMES)


class Clock:
    def __init__(self, start: datetime):
        self.now = start

    def __call__(self) -> datetime:
        return self.now


@pytest.fixture()
def clock(monkeypatch):
    c = Clock(datetime(2026, 12, 2, 12, 15))
    monkeypatch.setattr(db, "_now", c)
    db._window_refreshed_on.clear()
    return c


@pytest.fixture()
def db_file(tmp_path, monkeypatch, clock):
    path = tmp_path / "window.db"
    monkeypatch.setenv("CLINIC_DB_PATH", str(path))
    db.init_db(path, force_reset=True)
    return path


def _dates(db_file):
    return sorted({s.date for s in db.query_slots(include_booked=True, include_past=True, db_path=db_file)})


def test_fresh_db_covers_rolling_window(db_file):
    expected = [(datetime(2026, 12, 2) + timedelta(days=i)).date().isoformat() for i in range(db.slot_window_days())]
    assert _dates(db_file) == expected
    all_slots = db.query_slots(include_booked=True, include_past=True, db_path=db_file)
    assert len(all_slots) == SLOTS_PER_DAY * db.slot_window_days()


def test_restart_days_later_extends_window_and_keeps_bookings(db_file, clock):
    before = {s.id for s in db.query_slots(include_booked=True, include_past=True, db_path=db_file)}
    bookings_before = {a.booking_id: a.slot_id for a in db.list_appointments(db_file)}

    clock.now += timedelta(days=3)
    db.init_db(db_file)  # restart against the same clinic.db

    slots = db.query_slots(include_booked=True, include_past=True, db_path=db_file)
    dates = sorted({s.date for s in slots})
    assert dates[-1] == (clock.now.date() + timedelta(days=db.slot_window_days() - 1)).isoformat()
    # Old slots and IDs are untouched, new ones are added with fresh, unique IDs.
    assert before <= {s.id for s in slots}
    assert len(slots) == len({s.id for s in slots}) == SLOTS_PER_DAY * (db.slot_window_days() + 3)
    assert {a.booking_id: a.slot_id for a in db.list_appointments(db_file)} == bookings_before


def test_restart_same_day_adds_nothing(db_file):
    count = len(db.query_slots(include_booked=True, include_past=True, db_path=db_file))
    db.init_db(db_file)
    assert len(db.query_slots(include_booked=True, include_past=True, db_path=db_file)) == count


def test_long_running_server_tops_up_at_day_change(db_file, clock):
    clock.now += timedelta(days=1)
    upcoming = db.query_slots(include_booked=True, db_path=db_file)
    assert max(s.date for s in upcoming) == (clock.now.date() + timedelta(days=db.slot_window_days() - 1)).isoformat()


def test_past_slots_hidden_by_default(db_file, clock):
    today = clock.now.date().isoformat()
    today_open = db.query_slots(date="today", db_path=db_file)
    # Clock is 12:15, so only 14:00, 15:30 and 17:00 remain today.
    assert {s.start_time for s in today_open} == {"14:00", "15:30", "17:00"}
    assert all(s.date == today for s in today_open)

    with_past = db.query_slots(date="today", include_past=True, db_path=db_file)
    assert {s.start_time for s in with_past} == {t for t, _ in db.DAILY_TIMES}


def test_slot_starting_now_counts_as_past(db_file, clock):
    clock.now = clock.now.replace(hour=14, minute=0)
    times = {s.start_time for s in db.query_slots(date="today", db_path=db_file)}
    assert "14:00" not in times
    assert "15:30" in times


def _slot_at(db_file, start_time):
    return next(
        s for s in db.query_slots(date="today", include_past=True, db_path=db_file)
        if s.start_time == start_time and not s.is_booked
    )


def test_booking_past_slot_is_rejected(db_file):
    past = _slot_at(db_file, "09:00")
    with pytest.raises(ValueError, match="already passed"):
        db.book_slot(past.id, "Jordan Lee", "555-0184", "Checkup", db_path=db_file)


def test_reschedule_into_past_slot_is_rejected(db_file):
    past = _slot_at(db_file, "11:30")
    with pytest.raises(ValueError, match="already passed"):
        db.reschedule_appointment("BK-1042", past.id, db_path=db_file)


def test_api_hides_past_and_returns_409_for_past_booking(db_file):
    with TestClient(app) as client:
        today_slots = client.get("/api/slots", params={"date": "today"}).json()
        assert today_slots and all(s["start_time"] > "12:15" for s in today_slots)

        all_today = client.get("/api/slots", params={"date": "today", "include_past": "true"}).json()
        past_id = next(s["id"] for s in all_today if s["start_time"] == "09:00")
        resp = client.post(
            "/api/appointments",
            json={"slot_id": past_id, "patient_name": "Jordan Lee", "phone": "555-0184", "reason": "Checkup"},
        )
        assert resp.status_code == 409
        assert "already passed" in resp.json()["detail"]


def test_seed_bookings_are_upcoming(db_file, clock):
    now_key = clock.now.strftime("%Y-%m-%d %H:%M")
    for appt in db.list_appointments(db_file):
        assert f"{appt.date} {appt.start_time}" > now_key


def test_window_size_is_configurable(tmp_path, monkeypatch, clock):
    monkeypatch.setenv("CLINIC_SLOT_WINDOW_DAYS", "3")
    path = tmp_path / "short.db"
    db.init_db(path, force_reset=True)
    assert len(_dates(path)) == 3
