# PulseCare Voice Desk (Offline Whisper + Groq + FastAPI)

**Talk to an AI clinic receptionist. Your speech is transcribed offline by faster-whisper, Groq writes the reply and runs the booking tools, and the browser speaks it back, while the clinic schedule updates live.**

![PulseCare Voice Desk demo: caller asks for slots, Maya reads the booking back, the caller confirms, and the schedule updates](docs/demo.gif)

---

## How It Works

```text
Mic → browser VAD → WAV → POST /api/voice/audio
        → faster-whisper (offline, local)        speech → text
        → Reply engine (Groq LLM + clinic tools) text → reply
        → browser speechSynthesis                reply → voice
        → SQLite + live schedule over SSE
```

| Stage | What is used | Needs internet / key? |
|---|---|---|
| Speech-to-text | **faster-whisper** (`small.en` by default, int8 on CPU), clinic-vocabulary prompt, low-confidence/hallucination filter | No. Offline, audio never leaves the machine |
| Reply + tool choice | **Groq** chat API (`GROQ_LLM_MODEL`) with 5 clinic tools | Yes, `GROQ_API_KEY` (transcript text only, never audio) |
| Fallback reply | Keyless rule-based engine (`backend/voice_engine.py`) | No |
| Speech output | Browser `speechSynthesis` (Windows SAPI WAV endpoint as fallback) | No |
| Data | SQLite (doctors, slots, bookings) | No |

### Reply engines (`REPLY_ENGINE` in `.env`)
- `auto` (default): use Groq when a real `GROQ_API_KEY` is set, otherwise the rule-based engine.
- `groq`: always try Groq first.
- `rules`: fully offline and keyless, no LLM at all.

If Groq is rate-limited or down, requests are retried. Mid-conversation, Maya asks the caller to repeat instead of switching engines and losing context.

> The repo also contains an unused, optional LiveKit worker in `agent/`. The app described here does not need LiveKit or any LiveKit keys.

---

## Safety Guards & Voice Edge Cases

| Edge Case | How It Is Handled |
|---|---|
| **Verify before booking** | Booking, rescheduling and cancelling need a read-back ("Shall I confirm?") **and** an explicit "yes" in the caller's next message. This is enforced **server-side** in [backend/reply_engine.py](backend/reply_engine.py), so the LLM cannot skip it. The keyless engine and the LiveKit agent have equivalent guards. |
| **Mishearings (names, digits, dates)** | Names, phone digits and resolved dates are read back before any write. Corrections update the draft without touching the database. |
| **Whisper hallucinations on noise** | Segments Whisper marks as non-speech or low confidence are dropped, along with known filler ("Thank you", "Bye") on very short clips. |
| **Agent hearing itself** | The mic is ignored for the first 0.9 s of agent speech, and barge-in needs about 0.4 s of clearly loud speech. A manual **Interrupt** button is always available. Headphones remove echo completely. |
| **Silence** | A 10-second timer sends a gentle check-in without changing booking state. |
| **Repeat requests** | "Sorry, can you repeat that?" replays or restates the last reply. |
| **Rate limits** | Compact tool results, low reasoning effort and short history keep each Groq call small; 429s are retried with backoff. |

---

## Project Structure

```text
voice-clinic-agent/
├── agent/
│   ├── main.py             # Optional LiveKit worker (not used by this setup)
│   ├── metrics_tracker.py  # Per-turn latency aggregator
│   └── tools.py            # HTTPX client calling the FastAPI tools
├── backend/
│   ├── db.py               # SQLite schema + seeded doctors/slots/bookings
│   ├── local_speech.py     # faster-whisper STT (offline), Groq/SAPI fallbacks, SAPI TTS
│   ├── main.py             # FastAPI REST API, SSE, /api/voice/audio, /api/voice/turn, LiveKit token
│   ├── models.py           # Pydantic schemas
│   ├── reply_engine.py     # Groq reply engine + confirmation guard + fallback
│   └── voice_engine.py     # Keyless rule-based voice engine
├── docs/demo.gif           # Demo recording of the current UI
├── frontend/               # Voice console (index.html, styles.css, app.js)
├── scripts/                # run.py launcher, benchmark_tools.py
├── tests/                  # backend, voice edge cases, reply engine
├── .env.example
└── requirements.txt
```

---

## Setup (macOS, Linux, Windows)

### 1. Install

**macOS / Linux**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

**Windows (PowerShell)**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
```

### 2. Download the Whisper model (one time)
Whisper runs **offline by default** (`FASTER_WHISPER_OFFLINE=true`) and only loads a locally cached model. Download it once:

```bash
python -c "from faster_whisper import WhisperModel; WhisperModel('small.en', device='cpu', compute_type='int8')"
```
Models are cached in your Hugging Face cache folder and never downloaded again. Use `base.en` for speed or `small.en` for accuracy via `FASTER_WHISPER_MODEL`.

### 3. Configure `.env`
```env
STT_PROVIDER=faster-whisper
FASTER_WHISPER_MODEL=small.en
FASTER_WHISPER_OFFLINE=true
GROQ_API_KEY=gsk_...           # for LLM replies (omit to use the keyless rule engine)
REPLY_ENGINE=auto
```

### 4. Run
```bash
python scripts/run.py serve
```
Open [http://127.0.0.1:8000](http://127.0.0.1:8000) and click the **mic** button, or type in the box and press **Send**. Swagger docs are at `/docs`.

### 5. Test
```bash
python scripts/run.py test
python scripts/run.py bench
```

---

## Measured Latency

### FastAPI + SQLite tool calls (loopback, `python scripts/benchmark_tools.py`)

| Tool / Endpoint | Mean | p50 | p95 |
|---|---:|---:|---:|
| `check_available_slots` (`GET /api/slots`) | 2.18 ms | 2.10 ms | 2.60 ms |
| `book_appointment` (`POST /api/appointments`) | 6.14 ms | 6.10 ms | 7.40 ms |
| `lookup_appointment` (`GET /api/appointments/lookup`) | 2.41 ms | 2.30 ms | 2.90 ms |
| `reschedule_appointment` (`PATCH .../reschedule`) | 6.01 ms | 6.00 ms | 6.60 ms |
| `cancel_appointment` (`DELETE /api/appointments/{id}`) | 5.15 ms | 5.00 ms | 6.00 ms |

### End-to-end voice turn (typical, CPU-only machine)
- **Whisper `small.en`**: roughly 1 to 3 s per utterance (first turn after startup is slower while the model loads); `base.en` is faster.
- **Groq reply**: about 1.5 to 2.5 s per turn including tool calls.
- **Tools + TTS start**: a few milliseconds each.

The UI shows the per-turn breakdown (EOU, engine, tool, TTS) under each reply.

---

## Design Decisions & Tradeoffs

1. **Offline Whisper for speech, cloud LLM for language.** Audio stays on the machine and needs no STT key; only the transcript text goes to Groq. Tradeoff: CPU transcription adds latency and accuracy depends on the model size and mic.
2. **Server-side confirmation guard instead of prompt-only.** The server refuses writes unless a read-back happened and the caller said yes, so a mishearing or an over-eager LLM cannot create bad bookings. Tradeoff: one extra conversational turn.
3. **Groq with a rule-based fallback.** Natural conversation when Groq is available, deterministic behavior when it is not, with no context-losing hand-offs mid-booking.
4. **Browser Voice instead of LiveKit by default.** No streaming service or extra keys. Tradeoff: less robust echo cancellation and barge-in than WebRTC.
5. **SQLite with `BEGIN IMMEDIATE` and a single worker.** Zero setup and 2 to 6 ms tools, limited to single-host writes.

---

## Known Limitations

- **Echo without headphones:** speaker audio can leak into the mic; mitigated but not eliminated.
- **Accent/noise sensitivity:** `small.en` is far better than `base.en` but can still mishear. Typing in the box always works.
- **Groq free-tier limits:** about 8k tokens per minute on `gpt-oss-20b`; heavy use can trigger retries.
- **Single-instance state:** SQLite locking and in-memory SSE/session state assume one worker.
- **No auth or PII protection:** names and phone numbers are stored unencrypted for demo visibility.

---

## Add-On Ideas

**Voice & accuracy**
- GPU Whisper (`FASTER_WHISPER_DEVICE=cuda`, `float16`) or `medium.en` / `large-v3` for higher accuracy.
- Streaming transcription so words appear while the caller is still speaking.
- Neural offline TTS (Piper or Kokoro) for a more natural voice than the browser/SAPI voice.
- Hands-free wake word, and proper acoustic echo cancellation for speakers.
- Multilingual support (Hindi, Kannada, Spanish) with Whisper multilingual models.

**LLM & conversation**
- Fully local LLM through Ollama so nothing leaves the machine.
- Streaming LLM replies, starting TTS on the first sentence to cut perceived latency.
- Smarter conversation memory and caller profiles (returning-patient recognition).

**Clinic features**
- Multi-doctor and multi-clinic scheduling, waitlist, and automatic rebooking of cancelled slots.
- SMS / WhatsApp / email confirmations and reminders.
- Calendar sync (Google or Outlook) and a patient self-service portal.
- Insurance and symptom triage questions with escalation to a human receptionist.

**Telephony & scale**
- Real phone line via LiveKit SIP or Twilio.
- PostgreSQL + Redis pub/sub for multi-worker deployments.
- Docker image and one-command deploy.

**Security & operations**
- Caller verification (DOB or OTP), role-based staff dashboard, audit log.
- PII masking in logs, encrypted storage, HIPAA/GDPR review.
- Analytics dashboard (call volume, booking conversion, latency trends) and OpenTelemetry tracing.
- Voice/text transcript export and call recordings with consent.
