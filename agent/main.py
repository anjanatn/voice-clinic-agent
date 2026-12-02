from __future__ import annotations

import asyncio
import json
import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from livekit.agents import (
    Agent,
    AgentSession,
    AgentStateChangedEvent,
    ConversationItemAddedEvent,
    JobContext,
    JobProcess,
    RunContext,
    UserInputTranscribedEvent,
    WorkerOptions,
    cli,
    function_tool,
    metrics,
)
from livekit.agents.metrics import EOUMetrics, LLMMetrics, STTMetrics, TTSMetrics
from livekit.agents.voice import MetricsCollectedEvent
from livekit.plugins import cartesia, deepgram, groq, silero

from agent.metrics_tracker import TurnLatencyTracker
from agent.tools import ClinicAPIClient

ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")
load_dotenv(ROOT_DIR / ".env.local", override=True)

logger = logging.getLogger("pulsecare-voice-agent")
logger.setLevel(logging.INFO)

TELEMETRY_TOPIC = "pulsecare.telemetry"


def _build_instructions() -> str:
    today = datetime.now().date().isoformat()
    return (
        f"You are Maya, the friendly, ultra-responsive voice receptionist for PulseCare Medical & Dental Clinic. "
        f"Today's date is {today}. "
        "Keep every spoken reply concise (1 to 2 short natural sentences), warm, and easy to understand over voice. "
        "Never use markdown, bullet lists, or asterisks in your replies because your text is spoken aloud. "
        "Our specialties are General Medicine (Dr. Maya Patel), Dentistry (Dr. Elena Rostova), "
        "Dermatology (Dr. Marcus Chen), and Pediatrics (Dr. Priya Nair). "
        "VOICE EDGE CASES: "
        "1) Always confirm names, phone numbers (read digits clearly), and exact dates/times back to the caller, "
        "since speech-to-text can mishear them. "
        "2) Before writing any booking or cancellation to the database, read back the slot details, doctor, date, time, "
        "patient name, and phone number and explicitly ask 'Shall I confirm?'. Call book_appointment with confirmed=False "
        "first if you need a structured read-back check, and ONLY pass confirmed=True after the caller explicitly agrees. "
        "3) If the caller says 'sorry, can you repeat that' or 'what did you say', call repeat_last_reply or repeat your "
        "previous message clearly without changing state. "
        "4) Always check real availability with check_available_slots before promising any time."
    )


class ClinicReceptionistAgent(Agent):
    def __init__(self, api_client: ClinicAPIClient) -> None:
        super().__init__(instructions=_build_instructions())
        self.api_client = api_client
        self.last_assistant_reply: str = ""

    @function_tool
    async def check_available_slots(
        self,
        context: RunContext,
        specialty: str | None = None,
        doctor_name: str | None = None,
        date: str | None = None,
    ) -> str:
        """Check open clinic appointment slots filtered by specialty, doctor name, or date.

        Args:
            specialty: Medical specialty such as Dentistry, Dermatology, Pediatrics, or General Medicine.
            doctor_name: Optional doctor name, e.g. Dr. Elena Rostova.
            date: Optional date in YYYY-MM-DD format, or 'today' / 'tomorrow'.
        """
        result = await self.api_client.check_available_slots(
            specialty=specialty,
            doctor_name=doctor_name,
            date=date,
        )
        return json.dumps(result)

    @function_tool
    async def book_appointment(
        self,
        context: RunContext,
        slot_id: str,
        patient_name: str,
        phone: str,
        reason: str = "General consultation",
        confirmed: bool = False,
    ) -> str:
        """Book an available clinic slot for a patient. Always verify with confirmed=False before setting confirmed=True.

        Args:
            slot_id: The slot ID returned by check_available_slots, e.g. SLOT-007.
            patient_name: Patient full name.
            phone: Patient phone number.
            reason: Short reason for the visit.
            confirmed: Must remain False until the agent has read back the slot, name, phone, and date and the caller confirmed.
        """
        if not confirmed:
            slots_res = await self.api_client.check_available_slots()
            matched = [s for s in slots_res.get("slots", []) if s["id"].upper() == slot_id.strip().upper()]
            slot_info = matched[0] if matched else {"id": slot_id}
            return json.dumps(
                {
                    "status": "awaiting_confirmation",
                    "database_written": False,
                    "slot": slot_info,
                    "patient_name": patient_name,
                    "phone": phone,
                    "reason": reason,
                    "instruction": (
                        "Read back the slot, doctor, date, time, patient name, and phone digits to the caller "
                        "and ask 'Shall I confirm?' before calling book_appointment with confirmed=True."
                    ),
                }
            )

        result = await self.api_client.book_appointment(
            slot_id=slot_id,
            patient_name=patient_name,
            phone=phone,
            reason=reason,
        )
        return json.dumps(result)

    @function_tool
    async def lookup_appointment(
        self,
        context: RunContext,
        booking_id: str | None = None,
        phone: str | None = None,
        patient_name: str | None = None,
    ) -> str:
        """Look up an existing clinic appointment by booking ID, phone number, or patient name.

        Args:
            booking_id: Booking reference such as BK-1042.
            phone: Patient phone number.
            patient_name: Patient name.
        """
        result = await self.api_client.lookup_appointment(
            booking_id=booking_id,
            phone=phone,
            patient_name=patient_name,
        )
        return json.dumps(result)

    @function_tool
    async def reschedule_appointment(
        self,
        context: RunContext,
        booking_id: str,
        new_slot_id: str,
        confirmed: bool = False,
    ) -> str:
        """Move an existing appointment to a new open slot after caller confirmation.

        Args:
            booking_id: Existing booking reference such as BK-1042.
            new_slot_id: New slot ID from check_available_slots.
            confirmed: Must remain False until the caller confirms the new date and time.
        """
        if not confirmed:
            return json.dumps(
                {
                    "status": "awaiting_confirmation",
                    "database_written": False,
                    "booking_id": booking_id,
                    "new_slot_id": new_slot_id,
                    "instruction": "Read back the new date/time and ask 'Shall I confirm?' before calling with confirmed=True.",
                }
            )
        result = await self.api_client.reschedule_appointment(
            booking_id=booking_id,
            new_slot_id=new_slot_id,
        )
        return json.dumps(result)

    @function_tool
    async def cancel_appointment(
        self,
        context: RunContext,
        booking_id: str,
        confirmed: bool = False,
    ) -> str:
        """Cancel an existing appointment by booking ID after caller confirmation.

        Args:
            booking_id: Booking reference to cancel, e.g. BK-1042.
            confirmed: Must remain False until the caller confirms cancelling.
        """
        if not confirmed:
            return json.dumps(
                {
                    "status": "awaiting_confirmation",
                    "database_written": False,
                    "booking_id": booking_id,
                    "instruction": "Read back the booking ID and ask 'Shall I confirm cancelling?' before calling with confirmed=True.",
                }
            )
        result = await self.api_client.cancel_appointment(booking_id=booking_id)
        return json.dumps(result)

    @function_tool
    async def repeat_last_reply(self, context: RunContext) -> str:
        """Return the assistant's previous spoken message when the caller asks to repeat."""
        return self.last_assistant_reply or "I asked how I can help with your clinic appointment today."


# Words the caller is likely to say that generic speech-to-text tends to mishear
# ("Rostova" -> "Ross tova", "Nair" -> "near"). Fed to the STT as vocabulary hints.
CLINIC_VOCABULARY = [
    "PulseCare",
    "Maya",
    "Dr. Maya Patel",
    "Dr. Elena Rostova",
    "Dr. Marcus Chen",
    "Dr. Priya Nair",
    "General Medicine",
    "Dentistry",
    "Dermatology",
    "Pediatrics",
    "appointment",
    "reschedule",
    "booking ID",
]


def _has_key(name: str) -> bool:
    """True when an env var holds a real value, not empty or a .env.example placeholder."""
    value = os.getenv(name, "").strip()
    return bool(value) and not value.lower().startswith("your_")


def _create_stt():
    """Pick the speech-to-text engine.

    Deepgram Nova-3 streams words while the caller is still talking and accepts
    clinic vocabulary as key terms, so it is both faster and more accurate here.
    Groq Whisper only starts transcribing after the caller stops (it is not a
    streaming model), so it adds a full upload + decode to every turn; it stays as
    the fallback when no Deepgram key is set.
    """
    provider = os.getenv("STT_PROVIDER", "auto").strip().lower()
    if provider == "auto":
        provider = "deepgram" if _has_key("DEEPGRAM_API_KEY") else "groq"

    if provider == "deepgram":
        if not _has_key("DEEPGRAM_API_KEY"):
            raise RuntimeError("STT_PROVIDER=deepgram but DEEPGRAM_API_KEY is not set in .env")
        return deepgram.STT(
            model=os.getenv("DEEPGRAM_STT_MODEL", "nova-3"),
            language="en-US",
            smart_format=True,
            keyterm=CLINIC_VOCABULARY,
        )

    if provider == "groq":
        return groq.STT(
            model=os.getenv("GROQ_STT_MODEL", "whisper-large-v3-turbo"),
            # Fixed language: auto-detect on short clips is a common cause of garbled
            # or wrong-language transcripts.
            language="en",
            # Whisper uses the prompt as preceding context, which biases spelling of
            # names and clinic terms.
            prompt="PulseCare clinic phone call about appointments. " + ", ".join(CLINIC_VOCABULARY) + ".",
        )

    raise RuntimeError(f"Unknown STT_PROVIDER={provider!r}. Use 'deepgram' or 'groq'.")


def _load_vad():
    # Shorter silence than Silero's 0.55 s default so end-of-turn fires sooner; the
    # endpointing delay below still guards against cutting the caller off mid-phrase.
    return silero.VAD.load(min_silence_duration=0.35)


def prewarm(proc: JobProcess) -> None:
    """Load the VAD model once per worker process instead of on every call."""
    proc.userdata["vad"] = _load_vad()


def _create_tts():
    provider = os.getenv("TTS_PROVIDER", "auto").strip().lower()

    cartesia_key = _has_key("CARTESIA_API_KEY")
    deepgram_key = _has_key("DEEPGRAM_API_KEY")

    # Auto-detect: prefer Cartesia if key set, then Deepgram, then error with clear message
    if provider == "auto":
        if cartesia_key:
            provider = "cartesia"
        elif deepgram_key:
            provider = "deepgram"
        else:
            raise RuntimeError(
                "No TTS API key found. Set CARTESIA_API_KEY or DEEPGRAM_API_KEY in .env. "
                "Get a free Deepgram key at https://console.deepgram.com"
            )

    if provider == "deepgram":
        if not deepgram_key:
            raise RuntimeError("TTS_PROVIDER=deepgram but DEEPGRAM_API_KEY is not set in .env")
        return deepgram.TTS(
            model=os.getenv("DEEPGRAM_TTS_MODEL", "aura-2-thalia-en"),
        )

    if provider == "cartesia":
        if not cartesia_key:
            raise RuntimeError("TTS_PROVIDER=cartesia but CARTESIA_API_KEY is not set in .env")
        return cartesia.TTS(
            model=os.getenv("CARTESIA_MODEL", "sonic-2"),
            voice=os.getenv("CARTESIA_VOICE", "a0e99841-438c-4a64-b679-ae501e7d6091"),
        )

    raise RuntimeError(f"Unknown TTS_PROVIDER={provider!r}. Use 'cartesia' or 'deepgram'.")


async def entrypoint(ctx: JobContext) -> None:
    logger.info("Connecting PulseCare voice agent to room %s", ctx.room.name)
    await ctx.connect()

    tracker = TurnLatencyTracker()

    async def publish_telemetry(payload: dict[str, Any]) -> None:
        try:
            encoded = json.dumps(payload).encode("utf-8")
            await ctx.room.local_participant.publish_data(
                encoded,
                reliable=True,
                topic=TELEMETRY_TOPIC,
            )
        except Exception as exc:
            logger.debug("Telemetry publish failed: %s", exc)

    async def on_tool_event(event: dict[str, Any]) -> None:
        tracker.record_tool(
            name=event["name"],
            duration_ms=event["duration_ms"],
            success=event["success"],
        )
        await publish_telemetry(event)

    api_client = ClinicAPIClient(on_tool_event=on_tool_event)
    agent = ClinicReceptionistAgent(api_client=api_client)

    session = AgentSession(
        stt=_create_stt(),
        llm=groq.LLM(model=os.getenv("GROQ_LLM_MODEL", "llama-3.3-70b-versatile")),
        tts=_create_tts(),
        vad=ctx.proc.userdata.get("vad") or _load_vad(),
        # Start the LLM on the caller's words before the turn is committed, so the
        # reply is usually ready by the time end-of-turn is confirmed.
        preemptive_generation=True,
        allow_interruptions=True,
        # Two words / half a second before Maya stops talking: a cough, "mm-hm" or
        # her own voice leaking back through the mic no longer cuts her off.
        min_interruption_duration=0.5,
        min_interruption_words=2,
        false_interruption_timeout=2.0,
        resume_false_interruption=True,
        # 0.35 s split callers mid-sentence ("my number is 555... 0177"), which sent
        # half-sentences to the LLM and made Maya answer the wrong thing.
        min_endpointing_delay=float(os.getenv("MIN_ENDPOINTING_DELAY", "0.5")),
        max_endpointing_delay=3.0,
        user_away_timeout=12.0,
    )

    usage_collector = metrics.UsageCollector()

    @session.on("user_input_transcribed")
    def _on_user_transcribed(ev: UserInputTranscribedEvent) -> None:
        asyncio.create_task(
            publish_telemetry(
                {
                    "type": "transcript",
                    "role": "user",
                    "text": ev.transcript,
                    "is_final": ev.is_final,
                }
            )
        )

    @session.on("user_state_changed")
    def _on_user_state(ev: Any) -> None:
        if str(getattr(ev, "new_state", "")) == "away":
            asyncio.create_task(
                session.say("Sorry, I didn't hear anything—are you still there? Let me know if you'd like me to repeat that.")
            )

    @session.on("agent_state_changed")
    def _on_agent_state(ev: AgentStateChangedEvent) -> None:
        old_state = str(ev.old_state)
        new_state = str(ev.new_state)
        if old_state == "speaking" and new_state == "listening":
            asyncio.create_task(publish_telemetry({"type": "barge_in"}))
        if new_state == "thinking":
            tracker.mark_thinking_started()
        elif new_state == "speaking":
            turn_summary = tracker.mark_speaking_started()
            if turn_summary is not None:
                asyncio.create_task(
                    publish_telemetry({"type": "latency_turn", **turn_summary})
                )

        asyncio.create_task(
            publish_telemetry(
                {
                    "type": "agent_state",
                    "old_state": old_state,
                    "new_state": new_state,
                }
            )
        )

    @session.on("conversation_item_added")
    def _on_conversation_item(ev: ConversationItemAddedEvent) -> None:
        item = ev.item
        role = getattr(item, "role", None)
        text = getattr(item, "text_content", None)
        if callable(text):
            text = text()
        if role == "assistant" and text:
            agent.last_assistant_reply = text
            asyncio.create_task(
                publish_telemetry(
                    {
                        "type": "transcript",
                        "role": "assistant",
                        "text": text,
                        "is_final": True,
                    }
                )
            )

    @session.on("metrics_collected")
    def _on_metrics_collected(ev: MetricsCollectedEvent) -> None:
        m = ev.metrics
        metrics.log_metrics(m)
        usage_collector.collect(m)

        if isinstance(m, STTMetrics):
            tracker.record_stt(getattr(m, "duration", None))
        elif isinstance(m, EOUMetrics):
            tracker.record_eou(getattr(m, "end_of_utterance_delay", None))
        elif isinstance(m, LLMMetrics):
            tracker.record_llm(
                ttft_sec=getattr(m, "ttft", None),
                duration_sec=getattr(m, "duration", None),
                tokens_per_second=getattr(m, "tokens_per_second", None),
            )
        elif isinstance(m, TTSMetrics):
            tracker.record_tts(
                ttfb_sec=getattr(m, "ttfb", None),
                duration_sec=getattr(m, "duration", None),
            )

    async def _shutdown() -> None:
        summary = usage_collector.get_summary()
        logger.info("PulseCare Session Usage Summary: %s", summary)
        await api_client.close()

    ctx.add_shutdown_callback(_shutdown)

    await session.start(room=ctx.room, agent=agent)

    await session.generate_reply(
        instructions="Greet the caller warmly as Maya from PulseCare Clinic and ask how you can help with appointments today."
    )


if __name__ == "__main__":
    cli.run_app(WorkerOptions(entrypoint_fnc=entrypoint, prewarm_fnc=prewarm))
