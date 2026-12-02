"""Reply engine: decides how the agent answers a transcribed customer utterance.

Speech-to-text (offline faster-whisper) is handled elsewhere. This module takes the
transcript and produces the spoken reply text.

Engines (``REPLY_ENGINE`` in .env):
  - ``auto``  (default) use Groq LLM when a real GROQ_API_KEY is set, else rules
  - ``groq``  always try Groq first (still falls back to rules on any failure)
  - ``rules`` always use the keyless rule-based engine in voice_engine.py

The Groq path talks to Groq's OpenAI-compatible chat API directly over httpx and lets
the model call the same clinic database functions the LiveKit agent uses. Writes
(book / reschedule / cancel) are guarded server-side: they only execute after a
read-back turn AND an explicit "yes" from the caller on the following turn.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import httpx

from . import db, voice_engine

logger = logging.getLogger("pulsecare.reply_engine")

GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"
MAX_TOOL_ROUNDS = 4
MAX_HISTORY_MESSAGES = 30


def _is_placeholder(val: str | None) -> bool:
    if not val:
        return True
    lowered = val.strip().lower()
    return not lowered or "your_" in lowered or "your-" in lowered


def active_reply_engine() -> str:
    """Return 'groq' or 'rules' for the current configuration."""
    pref = os.getenv("REPLY_ENGINE", "auto").strip().lower()
    if pref in {"rules", "rule", "keyless", "off"}:
        return "rules"
    if _is_placeholder(os.getenv("GROQ_API_KEY")):
        return "rules"
    return "groq"


@dataclass
class _LlmSession:
    messages: list[dict[str, Any]] = field(default_factory=list)
    # Pending write actions that have been read back but not yet confirmed.
    pending: set[str] = field(default_factory=set)
    # Compact one-line-per-slot memory of the most recently checked slots. Kept out of the
    # chat history (and re-injected into the system prompt) to stay under Groq token limits.
    last_slots: list[str] = field(default_factory=list)


_SESSIONS: dict[str, _LlmSession] = {}


def reset_sessions() -> None:
    _SESSIONS.clear()


TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "check_available_slots",
            "description": "List open appointment slots, optionally filtered by specialty, doctor or date.",
            "parameters": {
                "type": "object",
                "properties": {
                    "specialty": {"type": "string", "description": "General Medicine, Dentistry, Dermatology or Pediatrics"},
                    "doctor_name": {"type": "string", "description": "e.g. Dr. Elena Rostova"},
                    "date": {"type": "string", "description": "YYYY-MM-DD, 'today' or 'tomorrow'"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "book_appointment",
            "description": (
                "Book a slot. First call with confirmed=false to register the read-back; "
                "call with confirmed=true ONLY after the caller said yes to your read-back."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "slot_id": {"type": "string", "description": "e.g. SLOT-031"},
                    "patient_name": {"type": "string"},
                    "phone": {"type": "string"},
                    "reason": {"type": "string"},
                    "confirmed": {"type": "boolean"},
                },
                "required": ["slot_id", "patient_name", "phone", "confirmed"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "lookup_appointment",
            "description": "Find existing bookings by booking ID, phone number or patient name.",
            "parameters": {
                "type": "object",
                "properties": {
                    "booking_id": {"type": "string", "description": "e.g. BK-1042"},
                    "phone": {"type": "string"},
                    "patient_name": {"type": "string"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "reschedule_appointment",
            "description": "Move a booking to a new slot. Same confirmed=false then confirmed=true flow as booking.",
            "parameters": {
                "type": "object",
                "properties": {
                    "booking_id": {"type": "string"},
                    "new_slot_id": {"type": "string"},
                    "confirmed": {"type": "boolean"},
                },
                "required": ["booking_id", "new_slot_id", "confirmed"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "cancel_appointment",
            "description": "Cancel a booking. Same confirmed=false then confirmed=true flow as booking.",
            "parameters": {
                "type": "object",
                "properties": {
                    "booking_id": {"type": "string"},
                    "confirmed": {"type": "boolean"},
                },
                "required": ["booking_id", "confirmed"],
            },
        },
    },
]


def _system_prompt(patient_name: str, last_slots: list[str] | None = None) -> str:
    today = datetime.now().date().isoformat()
    doctors = "; ".join(f"{d.name} ({d.specialty})" for d in db.list_doctors())
    known = f" The caller's name on the form is {patient_name}." if patient_name else ""
    slots_note = (
        " Slots you most recently checked (use these exact IDs): " + " | ".join(last_slots) + "."
        if last_slots
        else ""
    )
    return (
        "You are Maya, the friendly voice receptionist for PulseCare Medical & Dental Clinic. "
        f"Today's date is {today}.{known} Doctors: {doctors}.{slots_note} "
        "Your replies are spoken aloud: use 1 to 2 short natural sentences, no markdown, no lists, no asterisks. "
        "The caller's words come from speech recognition and may be slightly misheard, so be forgiving, "
        "and read back names, phone digits, dates and times before acting. "
        "Always call check_available_slots before offering any time; never invent slots, IDs or bookings. "
        "Offer at most two or three options at a time. "
        "To book, you need the slot, the patient's full name and a phone number. "
        "Before any booking, reschedule or cancellation: call the tool with confirmed=false, read the details back "
        "and ask 'Shall I confirm?'. Only after the caller clearly says yes in their NEXT message, call it again "
        "with confirmed=true. If the caller asks you to repeat, repeat your last message. "
        "If something is out of scope, say so politely and steer back to appointments."
    )


def _jsonable(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump()
    if isinstance(value, list):
        return [_jsonable(v) for v in value]
    return value


def _run_tool(
    name: str,
    args: dict[str, Any],
    sess: _LlmSession,
    transcript: str,
) -> tuple[Any, bool, bool]:
    """Execute a tool. Returns (result, success, schedule_changed)."""
    try:
        if name == "check_available_slots":
            slots = db.query_slots(
                specialty=args.get("specialty"),
                doctor_name=args.get("doctor_name"),
                date=args.get("date"),
            )
            open_slots = [s for s in slots if not s.is_booked]
            compact = [
                f"{s.id}: {s.doctor_name}, {s.specialty}, {s.date} {s.start_time}-{s.end_time}"
                for s in open_slots[:6]
            ]
            sess.last_slots = compact
            return {"open_slots_total": len(open_slots), "showing": compact}, True, False

        if name == "lookup_appointment":
            found = db.lookup_appointments(
                booking_id=args.get("booking_id"),
                phone=args.get("phone"),
                patient_name=args.get("patient_name"),
            )
            compact = [
                f"{a.booking_id} ({a.status}): {a.patient_name}, {a.doctor_name}, {a.date} {a.start_time}-{a.end_time}, slot {a.slot_id}"
                for a in found[:5]
            ]
            return {"count": len(found), "appointments": compact}, True, False

        if name in {"book_appointment", "reschedule_appointment", "cancel_appointment"}:
            if name == "book_appointment":
                key = f"book:{str(args.get('slot_id', '')).strip().upper()}"
            elif name == "reschedule_appointment":
                key = f"resched:{str(args.get('booking_id', '')).strip().upper()}:{str(args.get('new_slot_id', '')).strip().upper()}"
            else:
                key = f"cancel:{str(args.get('booking_id', '')).strip().upper()}"

            if not args.get("confirmed"):
                sess.pending.add(key)
                return (
                    {
                        "status": "awaiting_caller_confirmation",
                        "instruction": "Nothing has been saved yet. Read the details back and ask 'Shall I confirm?'.",
                    },
                    True,
                    False,
                )

            said_yes = voice_engine._is_affirmative(transcript) and not voice_engine._is_negative(transcript)
            last_assistant = next(
                (m.get("content") or "" for m in reversed(sess.messages[:-1]) if m.get("role") == "assistant"),
                "",
            ).lower()
            asked_to_confirm = "confirm" in last_assistant
            if not said_yes or not (key in sess.pending or asked_to_confirm):
                sess.pending.add(key)
                return (
                    {
                        "status": "refused",
                        "error": "The caller has not explicitly confirmed this action in their latest message. "
                        "Read the details back, ask 'Shall I confirm?' and wait for a yes.",
                    },
                    False,
                    False,
                )

            if name == "book_appointment":
                appt = db.book_slot(
                    slot_id=str(args["slot_id"]),
                    patient_name=str(args["patient_name"]),
                    phone=str(args["phone"]),
                    reason=str(args.get("reason") or "General appointment"),
                )
            elif name == "reschedule_appointment":
                appt = db.reschedule_appointment(str(args["booking_id"]), str(args["new_slot_id"]))
            else:
                appt = db.cancel_appointment(str(args["booking_id"]))
            sess.pending.discard(key)
            return {"status": "done", "appointment": _jsonable(appt)}, True, True

        return {"error": f"Unknown tool {name}"}, False, False
    except (ValueError, LookupError, KeyError) as exc:
        return {"error": str(exc)}, False, False


def _trim_history(messages: list[dict[str, Any]]) -> None:
    if len(messages) <= MAX_HISTORY_MESSAGES:
        return
    cut = len(messages) - MAX_HISTORY_MESSAGES
    # Never start history on an orphaned tool/assistant message.
    while cut < len(messages) and messages[cut].get("role") != "user":
        cut += 1
    del messages[:cut]


async def _post_with_retry(client: httpx.AsyncClient, api_key: str, body: dict[str, Any]) -> httpx.Response:
    """POST to Groq, retrying briefly on rate limits (429) and transient 5xx errors."""
    resp = None
    for attempt in range(3):
        resp = await client.post(GROQ_CHAT_URL, headers={"Authorization": f"Bearer {api_key}"}, json=body)
        if resp.status_code != 429 and resp.status_code < 500:
            return resp
        if attempt == 2:
            break
        wait = 1.5 * (attempt + 1)
        try:
            wait = min(4.0, max(wait, float(resp.headers.get("retry-after", 0))))
        except (TypeError, ValueError):
            pass
        logger.warning("Groq HTTP %s, retrying in %.1fs", resp.status_code, wait)
        await asyncio.sleep(wait)
    return resp  # type: ignore[return-value]


async def _groq_turn(
    session_id: str,
    transcript: str,
    patient_name: str,
) -> dict[str, Any]:
    t_start = time.perf_counter()
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    model = os.getenv("GROQ_LLM_MODEL", "openai/gpt-oss-20b").strip() or "openai/gpt-oss-20b"

    sess = _SESSIONS.setdefault(session_id, _LlmSession())
    if sess.pending and voice_engine._is_negative(transcript) and not voice_engine._is_affirmative(transcript):
        sess.pending.clear()

    sess.messages.append({"role": "user", "content": transcript})
    working = list(sess.messages)
    tool_events: list[dict[str, Any]] = []
    schedule_changed = False
    reply = ""

    async with httpx.AsyncClient(timeout=float(os.getenv("GROQ_REPLY_TIMEOUT", "15"))) as client:
        for _ in range(MAX_TOOL_ROUNDS + 1):
            body: dict[str, Any] = {
                "model": model,
                "messages": [
                    {"role": "system", "content": _system_prompt(patient_name, sess.last_slots)},
                    *working,
                ],
                "tools": TOOLS,
                "tool_choice": "auto",
                "temperature": 0.3,
                # Groq counts max_tokens against the per-minute token budget, so keep it small.
                "max_tokens": 250,
            }
            if "gpt-oss" in model:
                body["reasoning_effort"] = "low"  # faster and far fewer tokens per turn
            resp = await _post_with_retry(client, api_key, body)
            if resp.status_code >= 400:
                raise RuntimeError(f"Groq HTTP {resp.status_code}: {resp.text[:200]}")
            msg = resp.json()["choices"][0]["message"]
            calls = msg.get("tool_calls") or []
            entry: dict[str, Any] = {"role": "assistant", "content": msg.get("content") or ""}
            if calls:
                entry["tool_calls"] = calls
            working.append(entry)

            if not calls:
                reply = (msg.get("content") or "").strip()
                break

            for call in calls:
                fn = call.get("function", {})
                name = fn.get("name", "")
                try:
                    args = json.loads(fn.get("arguments") or "{}") or {}
                except json.JSONDecodeError:
                    args = {}
                args = {k: v for k, v in args.items() if v is not None}
                t0 = time.perf_counter()
                result, ok, changed = _run_tool(name, args, sess, transcript)
                schedule_changed = schedule_changed or changed
                tool_events.append(
                    {
                        "type": "tool_call",
                        "name": name,
                        "args": args,
                        "duration_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                        "success": ok,
                        "result": result,
                    }
                )
                working.append(
                    {"role": "tool", "tool_call_id": call.get("id", ""), "content": json.dumps(result, default=str)}
                )

    if not reply:
        raise RuntimeError("Groq returned an empty reply")

    sess.messages.append({"role": "assistant", "content": reply})
    _trim_history(sess.messages)
    return {
        "reply": reply,
        "tool_events": tool_events,
        "tool_total_ms": round(sum(ev["duration_ms"] for ev in tool_events), 1),
        "server_ms": round((time.perf_counter() - t_start) * 1000.0, 1),
        "awaiting_confirmation": bool(sess.pending),
        "schedule_changed": schedule_changed,
    }


async def respond(
    session_id: str,
    transcript: str = "",
    event: str = "speech",
    patient_name: str = "",
) -> dict[str, Any]:
    """Produce the agent's reply for one caller turn."""
    clean = transcript.strip()
    use_llm = active_reply_engine() == "groq" and event != "silence" and bool(clean)
    if use_llm:
        try:
            result = await _groq_turn(session_id, clean, patient_name)
            # Keep the rule engine's "repeat that" memory in sync.
            voice_engine.get_or_create_session(session_id, patient_name).last_reply = result["reply"]
            result["reply_engine"] = "groq"
            return result
        except Exception as exc:  # network, quota, bad key, malformed reply...
            logger.warning("Groq reply failed (%s)", exc)
            # Drop the half-finished user turn so history stays consistent.
            sess = _SESSIONS.get(session_id)
            if sess and sess.messages and sess.messages[-1].get("role") == "user":
                sess.messages.pop()
            if sess and sess.messages:
                # Mid-conversation: don't hand off to the rule engine (it has none of this
                # conversation's context and derails bookings). Ask the caller to retry.
                sorry = "Sorry, I lost my connection for a moment. Could you say that again?"
                voice_engine.get_or_create_session(session_id, patient_name).last_reply = sorry
                return {
                    "reply": sorry,
                    "tool_events": [],
                    "tool_total_ms": 0.0,
                    "server_ms": 0.0,
                    "awaiting_confirmation": bool(sess.pending),
                    "schedule_changed": False,
                    "reply_engine": "groq-retry",
                }

    result = voice_engine.process_voice_turn(
        session_id=session_id,
        transcript=transcript,
        event=event,
        patient_name=patient_name,
    )
    result["reply_engine"] = "rules"
    return result
