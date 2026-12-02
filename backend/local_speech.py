from __future__ import annotations

import asyncio
import importlib.util
import io
import json
import os
import subprocess
import tempfile
import threading
import wave
from pathlib import Path
from typing import Any

import httpx
import numpy as np

CLINIC_WHISPER_PROMPT = (
    "PulseCare Medical and Dental Clinic appointment desk. "
    "Doctors: Dr. Maya Patel, Dr. Elena Rostova, Dr. Marcus Chen, Dr. Priya Nair. "
    "Specialties: Dentistry, Dermatology, Pediatrics, General Medicine. "
    "Terms: book an appointment, check available slots, slot, SLOT-001, "
    "booking ID, BK-1042, confirm, reschedule, cancel, today, tomorrow."
)

_WHISPER_HALLUCINATIONS = {
    "you", "thank you", "thanks", "thanks for watching", "bye", "goodbye", "college",
    "okay", "so", "the end", "subtitles by the amara org community",
}


def _normalize_for_hallucination(text: str) -> str:
    return "".join(ch for ch in text.lower() if ch.isalnum() or ch == " ").strip()


_PS_WORKER_SCRIPT = r"""
$ErrorActionPreference = 'Stop'
[Console]::InputEncoding = [System.Text.Encoding]::UTF8
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
Add-Type -AssemblyName System.Speech

$recognizer = $null
$synthesizer = $null
try {
    $recognizer = New-Object System.Speech.Recognition.SpeechRecognitionEngine
    $recognizer.LoadGrammar((New-Object System.Speech.Recognition.DictationGrammar))
} catch {
    $recognizer = $null
}
try {
    $synthesizer = New-Object System.Speech.Synthesis.SpeechSynthesizer
} catch {
    $synthesizer = $null
}

[Console]::Out.WriteLine('{"ready":true}')
[Console]::Out.Flush()

while ($null -ne ($line = [Console]::In.ReadLine())) {
    if ([string]::IsNullOrWhiteSpace($line)) { continue }
    try {
        $req = $line | ConvertFrom-Json
        if ($req.op -eq 'ping') {
            $resp = @{ ok = ($null -ne $recognizer); stt = ($null -ne $recognizer); tts = ($null -ne $synthesizer) } | ConvertTo-Json -Compress
            [Console]::Out.WriteLine($resp)
            [Console]::Out.Flush()
        } elseif ($req.op -eq 'stt') {
            if ($null -eq $recognizer) {
                throw 'Windows SpeechRecognitionEngine is unavailable.'
            }
            $recognizer.SetInputToWaveFile([string]$req.path)
            $parts = New-Object System.Collections.Generic.List[string]
            for ($i = 0; $i -lt 32; $i++) {
                try {
                    $res = $recognizer.Recognize()
                    if ($null -eq $res) { break }
                    if (-not [string]::IsNullOrWhiteSpace($res.Text)) {
                        $parts.Add($res.Text.Trim())
                    }
                } catch {
                    break
                }
            }
            try { $recognizer.SetInputToNull() } catch {}
            $text = ($parts -join ' ').Trim()
            $resp = @{ ok = $true; text = $text } | ConvertTo-Json -Compress
            [Console]::Out.WriteLine($resp)
            [Console]::Out.Flush()
        } elseif ($req.op -eq 'tts') {
            if ($null -eq $synthesizer) {
                throw 'Windows SpeechSynthesizer is unavailable.'
            }
            $synthesizer.Rate = 1
            $synthesizer.SetOutputToWaveFile([string]$req.path)
            $synthesizer.Speak([string]$req.text)
            $synthesizer.SetOutputToNull()
            $resp = @{ ok = $true } | ConvertTo-Json -Compress
            [Console]::Out.WriteLine($resp)
            [Console]::Out.Flush()
        } else {
            $resp = @{ ok = $false; error = "Unknown op" } | ConvertTo-Json -Compress
            [Console]::Out.WriteLine($resp)
            [Console]::Out.Flush()
        }
    } catch {
        try { if ($null -ne $recognizer) { $recognizer.SetInputToNull() } } catch {}
        try { if ($null -ne $synthesizer) { $synthesizer.SetOutputToNull() } } catch {}
        $errMsg = $_.Exception.Message
        $resp = @{ ok = $false; error = $errMsg } | ConvertTo-Json -Compress
        [Console]::Out.WriteLine($resp)
        [Console]::Out.Flush()
    }
}
"""

_worker_proc: subprocess.Popen[str] | None = None
_worker_lock = asyncio.Lock()
_fw_model: Any | None = None
_fw_model_config: tuple[str, str, str] | None = None
_fw_lock = threading.Lock()


def _is_placeholder(val: str | None) -> bool:
    if not val:
        return True
    lowered = val.strip().lower()
    return (
        not lowered
        or "your_" in lowered
        or "your-" in lowered
        or lowered == "gsk_your_groq_api_key"
    )


def faster_whisper_supported() -> bool:
    return importlib.util.find_spec("faster_whisper") is not None


def local_sapi_supported() -> bool:
    return os.name == "nt"


def active_local_stt_provider() -> str:
    """Return the active STT provider name for /api/voice/audio."""
    pref = os.getenv("STT_PROVIDER", "").strip().lower()
    if pref in {"faster-whisper", "faster_whisper", "whisper"} and faster_whisper_supported():
        return "faster-whisper"
    if pref == "groq" and not _is_placeholder(os.getenv("GROQ_API_KEY")):
        return "groq"
    if pref == "sapi" and local_sapi_supported():
        return "windows-sapi"
    if faster_whisper_supported():
        return "faster-whisper"
    if not _is_placeholder(os.getenv("GROQ_API_KEY")):
        return "groq"
    if local_sapi_supported():
        return "windows-sapi"
    return "none"


def _ensure_worker_sync() -> subprocess.Popen[str]:
    global _worker_proc
    if _worker_proc is not None and _worker_proc.poll() is None:
        return _worker_proc

    if not local_sapi_supported():
        raise RuntimeError("Offline SAPI speech engine is only supported on Windows.")

    proc = subprocess.Popen(
        [
            "powershell",
            "-NoProfile",
            "-NonInteractive",
            "-ExecutionPolicy",
            "Bypass",
            "-Command",
            _PS_WORKER_SCRIPT,
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        bufsize=1,
    )
    assert proc.stdout is not None
    ready_line = proc.stdout.readline().strip()
    if not ready_line:
        stderr_out = proc.stderr.read() if proc.stderr else ""
        proc.kill()
        raise RuntimeError(f"Failed to start local speech worker: {stderr_out}")
    _worker_proc = proc
    return proc


def _call_worker_sync(payload: dict) -> dict:
    proc = _ensure_worker_sync()
    assert proc.stdin is not None and proc.stdout is not None
    proc.stdin.write(json.dumps(payload) + "\n")
    proc.stdin.flush()
    raw = proc.stdout.readline().strip()
    if not raw:
        close_worker_sync()
        raise RuntimeError("Local speech worker exited unexpectedly.")
    return json.loads(raw)


def close_worker_sync() -> None:
    global _worker_proc
    if _worker_proc is not None:
        try:
            _worker_proc.terminate()
            _worker_proc.wait(timeout=2)
        except Exception:
            try:
                _worker_proc.kill()
            except Exception:
                pass
        _worker_proc = None


def _get_faster_whisper_model():
    global _fw_model, _fw_model_config
    from faster_whisper import WhisperModel

    model_size = os.getenv("FASTER_WHISPER_MODEL", "base.en").strip() or "base.en"
    device = os.getenv("FASTER_WHISPER_DEVICE", "cpu").strip() or "cpu"
    compute_type = os.getenv("FASTER_WHISPER_COMPUTE_TYPE", "int8").strip() or "int8"
    cfg = (model_size, device, compute_type)

    if _fw_model is None or _fw_model_config != cfg:
        # Offline by default: only use the locally cached model, never download.
        # Set FASTER_WHISPER_OFFLINE=false to allow a one-time download.
        offline = os.getenv("FASTER_WHISPER_OFFLINE", "true").strip().lower() not in {"0", "false", "no"}
        try:
            _fw_model = WhisperModel(
                model_size,
                device=device,
                compute_type=compute_type,
                local_files_only=offline,
            )
        except Exception as exc:
            if offline:
                raise RuntimeError(
                    f"faster-whisper model '{model_size}' is not cached locally. "
                    "Run it once with FASTER_WHISPER_OFFLINE=false to download it."
                ) from exc
            raise
        _fw_model_config = cfg
    return _fw_model, model_size


def _wav_bytes_to_float32_16k(wav_bytes: bytes) -> np.ndarray:
    """Decode PCM WAV bytes to a 16 kHz mono float32 numpy array without PyAV."""
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sample_rate = wf.getframerate()
        raw = wf.readframes(wf.getnframes())

    if not raw:
        return np.empty(0, dtype=np.float32)

    if sampwidth == 1:
        samples = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sampwidth == 2:
        samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sampwidth == 4:
        samples = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        raise RuntimeError(f"Unsupported WAV sample width: {sampwidth} bytes")

    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1)

    if sample_rate != 16000 and samples.size > 0:
        new_len = max(1, int(round(samples.size * 16000.0 / sample_rate)))
        x_old = np.linspace(0.0, 1.0, num=samples.size, endpoint=False)
        x_new = np.linspace(0.0, 1.0, num=new_len, endpoint=False)
        samples = np.interp(x_new, x_old, samples).astype(np.float32)

    return np.ascontiguousarray(samples, dtype=np.float32)


def _transcribe_faster_whisper_sync(wav_bytes: bytes) -> tuple[str, str]:
    with _fw_lock:
        model, model_size = _get_faster_whisper_model()
        audio = _wav_bytes_to_float32_16k(wav_bytes)
        if audio.size == 0:
            return "", f"faster-whisper:{model_size}"
        language = os.getenv("FASTER_WHISPER_LANGUAGE", "en").strip() or "en"
        segments, _ = model.transcribe(
            audio,
            language=language,
            beam_size=1,
            vad_filter=True,
            initial_prompt=CLINIC_WHISPER_PROMPT,
        )
        kept: list[str] = []
        for seg in segments:
            seg_text = (seg.text or "").strip()
            if not seg_text:
                continue
            # Drop segments Whisper itself flags as non-speech / low confidence
            # (typical hallucinations such as "Bye." or "Thank you." on noise/echo).
            if getattr(seg, "no_speech_prob", 0.0) > 0.6 and getattr(seg, "avg_logprob", 0.0) < -0.7:
                continue
            if getattr(seg, "avg_logprob", 0.0) < -1.3:
                continue
            kept.append(seg_text)
        text = " ".join(kept).strip()
        if _normalize_for_hallucination(text) in _WHISPER_HALLUCINATIONS and audio.size < 16000 * 1.2:
            text = ""
        return text, f"faster-whisper:{model_size}"


async def _transcribe_groq(wav_bytes: bytes) -> tuple[str, str]:
    groq_key = os.getenv("GROQ_API_KEY", "").strip()
    model = os.getenv("GROQ_STT_MODEL", "whisper-large-v3-turbo")
    async with httpx.AsyncClient(timeout=15.0) as client:
        resp = await client.post(
            "https://api.groq.com/openai/v1/audio/transcriptions",
            headers={"Authorization": f"Bearer {groq_key}"},
            data={
                "model": model,
                "language": "en",
                "prompt": CLINIC_WHISPER_PROMPT,
                "response_format": "json",
            },
            files={"file": ("speech.wav", wav_bytes, "audio/wav")},
        )
        if resp.status_code >= 400:
            raise RuntimeError(f"Groq Whisper HTTP {resp.status_code}")
        text = (resp.json().get("text") or "").strip()
        return text, f"groq:{model}"


async def _transcribe_sapi(wav_bytes: bytes) -> tuple[str, str]:
    tmp_fd, tmp_name = tempfile.mkstemp(suffix=".wav")
    os.close(tmp_fd)
    tmp_path = Path(tmp_name)
    try:
        tmp_path.write_bytes(wav_bytes)
        async with _worker_lock:
            result = await asyncio.to_thread(
                _call_worker_sync,
                {"op": "stt", "path": str(tmp_path)},
            )
        if not result.get("ok"):
            raise RuntimeError(result.get("error", "Local STT failed"))
        return (result.get("text") or "").strip(), "windows-sapi"
    finally:
        tmp_path.unlink(missing_ok=True)


async def transcribe_wav_bytes(wav_bytes: bytes) -> tuple[str, str]:
    """Transcribe WAV audio bytes using faster-whisper, Groq Whisper, or Windows SAPI."""
    provider = active_local_stt_provider()
    if provider == "faster-whisper":
        return await asyncio.to_thread(_transcribe_faster_whisper_sync, wav_bytes)
    if provider == "groq":
        return await _transcribe_groq(wav_bytes)
    if provider == "windows-sapi":
        return await _transcribe_sapi(wav_bytes)
    raise RuntimeError(
        "No STT backend available (install faster-whisper, set GROQ_API_KEY, or run on Windows for offline SAPI)."
    )


async def synthesize_wav_bytes(text: str) -> bytes:
    """Synthesize spoken WAV audio bytes offline using Windows SAPI."""
    if not local_sapi_supported():
        raise RuntimeError("Offline SAPI TTS is only supported on Windows.")

    tmp_fd, tmp_name = tempfile.mkstemp(suffix=".wav")
    os.close(tmp_fd)
    tmp_path = Path(tmp_name)
    try:
        async with _worker_lock:
            result = await asyncio.to_thread(
                _call_worker_sync,
                {"op": "tts", "text": text, "path": str(tmp_path)},
            )
        if not result.get("ok"):
            raise RuntimeError(result.get("error", "Local TTS failed"))
        return tmp_path.read_bytes()
    finally:
        tmp_path.unlink(missing_ok=True)
