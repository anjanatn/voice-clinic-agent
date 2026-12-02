from __future__ import annotations

import asyncio
import json
import os
import subprocess
import tempfile
from pathlib import Path

import httpx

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


def local_sapi_supported() -> bool:
    return os.name == "nt"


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


async def transcribe_wav_bytes(wav_bytes: bytes) -> tuple[str, str]:
    """Transcribe WAV audio bytes using Groq Whisper (if key set) or local Windows SAPI."""
    groq_key = os.getenv("GROQ_API_KEY", "").strip()
    if not _is_placeholder(groq_key):
        model = os.getenv("GROQ_STT_MODEL", "whisper-large-v3-turbo")
        whisper_prompt = (
            "PulseCare Medical and Dental Clinic appointment desk. "
            "Doctors: Dr. Maya Patel, Dr. Elena Rostova, Dr. Marcus Chen, Dr. Priya Nair. "
            "Specialties: Dentistry, Dermatology, Pediatrics, General Medicine. "
            "Terms: book an appointment, check available slots, slot, SLOT-001, "
            "booking ID, BK-1042, confirm, reschedule, cancel, today, tomorrow."
        )
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.post(
                "https://api.groq.com/openai/v1/audio/transcriptions",
                headers={"Authorization": f"Bearer {groq_key}"},
                data={
                    "model": model,
                    "language": "en",
                    "prompt": whisper_prompt,
                    "response_format": "json",
                },
                files={"file": ("speech.wav", wav_bytes, "audio/wav")},
            )
            if resp.status_code < 400:
                text = (resp.json().get("text") or "").strip()
                return text, f"groq:{model}"

    if not local_sapi_supported():
        raise RuntimeError("No STT backend available (set GROQ_API_KEY or run on Windows for offline SAPI).")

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
