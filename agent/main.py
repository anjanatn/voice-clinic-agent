from __future__ import annotations

import asyncio
import json
import logging
import os
import uuid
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
    RunContext,
    UserInputTranscribedEvent,
    WorkerOptions,
    cli,
    function_tool,
    metrics,
    stt,
    utils,
)
from livekit.agents.metrics import EOUMetrics, LLMMetrics, STTMetrics, TTSMetrics
from livekit.agents.types import APIConnectOptions, DEFAULT_API_CONNECT_OPTIONS, NOT_GIVEN, NotGivenOr
from livekit.agents.voice import MetricsCollectedEvent
from livekit.plugins import cartesia, deepgram, groq, silero

from agent.metrics_tracker import TurnLatencyTracker
from agent.tools import ClinicAPIClient
from backend import local_speech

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


class FasterWhisperSTT(stt.STT):
    """LiveKit non-streaming STT adapter backed by local faster-whisper."""

    def __init__(self) -> None:
        super().__init__(
            capabilities=stt.STTCapabilities(streaming=False, interim_results=False)
        )
        self._model_name = os.getenv("FASTER_WHISPER_MODEL", "base.en").strip() or "base.en"

    @property
    def model(self) -> str:
        return self._model_name

    @property
    def provider(self) -> str:
        return "faster-whisper"

    async def _recognize_impl(
        self,
        buffer: utils.AudioBuffer,
        *,
        language: NotGivenOr[str] = NOT_GIVEN,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ) -> stt.SpeechEvent:
        wav_bytes = utils.combine_frames(buffer).to_wav_bytes()
        text, _ = await local_speech.transcribe_wav_bytes(wav_bytes)
        resolved_lang = (
            language
            if isinstance(language, str) and language.strip()
            else os.getenv("FASTER_WHISPER_LANGUAGE", "en")
        )
        return stt.SpeechEvent(
            type=stt.SpeechEventType.FINAL_TRANSCRIPT,
            request_id=uuid.uuid4().hex[:12],
            alternatives=[stt.SpeechData(language=resolved_lang, text=text)],
        )


def _create_stt(vad: silero.VAD) -> stt.STT:
    """
    Build the STT engine — uses local faster-whisper by default, or Groq Whisper
    when STT_PROVIDER=groq (or faster-whisper is unavailable).
    """
    pref = os.getenv("STT_PROVIDER", "").strip().lower()
    use_faster_whisper = (
        pref in {"", "faster-whisper", "faster_whisper", "whisper", "auto"}
        and local_speech.faster_whisper_supported()
        and pref != "groq"
    )
    if use_faster_whisper:
        return stt.StreamAdapter(stt=FasterWhisperSTT(), vad=vad)

    return groq.STT(
        model=os.getenv("GROQ_STT_MODEL", "whisper-large-v3"),
        language=os.getenv("GROQ_STT_LANGUAGE", "en"),
        detect_language=False,   # skip language probe → no leading audio dropped
        prompt=local_speech.CLINIC_WHISPER_PROMPT,
    )


def _create_tts():
    provider = os.getenv("TTS_PROVIDER", "auto").strip().lower()

    cartesia_key = os.getenv("CARTESIA_API_KEY", "").strip()
    deepgram_key = os.getenv("DEEPGRAM_API_KEY", "").strip()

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

    vad = silero.VAD.load(
        min_silence_duration=0.6,
        min_speech_duration=0.15,
        threshold=0.3,
    )
    session = AgentSession(
        stt=_create_stt(vad),
        llm=groq.LLM(model=os.getenv("GROQ_LLM_MODEL", "llama-3.3-70b-versatile")),
        tts=_create_tts(),
        # FIX 1: Lower VAD threshold (0.3 vs default 0.5) so soft/quiet voices
        # are detected. min_silence_duration raised so short pauses mid-sentence
        # don't falsely end the utterance.
        vad=vad,
        allow_interruptions=True,
        min_interruption_duration=0.6,       # FIX 1b: was 0.4 — prevents background noise barge-in
        min_interruption_words=2,            # FIX 1c: was 1 — single-word noise no longer interrupts
        false_interruption_timeout=2.0,
        resume_false_interruption=True,
        min_endpointing_delay=0.6,           # FIX 1d: was 0.35 — gives slow speakers time to finish
        max_endpointing_delay=5.0,           # FIX 1e: was 3.0 — catches longer pauses mid-thought
        user_away_timeout=15.0,              # FIX 1f: was 12.0 — slightly more patience before check-in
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
    cli.run_app(WorkerOptions(entrypoint_fnc=entrypoint))
