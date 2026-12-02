(() => {
  const TELEMETRY_TOPIC = "pulsecare.telemetry";
  const SpeechRecognitionCtor = window.SpeechRecognition || window.webkitSpeechRecognition;

  const el = {
    pillApi: document.getElementById("pill-api"),
    pillGroq: document.getElementById("pill-groq"),
    pillTts: document.getElementById("pill-tts"),
    pillLivekit: document.getElementById("pill-livekit"),
    pillWebSpeech: document.getElementById("pill-webspeech"),
    ttsProviderLabel: document.getElementById("tts-provider-label"),
    roomName: document.getElementById("room-name"),
    patientName: document.getElementById("patient-name"),
    btnBrowserVoice: document.getElementById("btn-browser-voice"),
    btnConnect: document.getElementById("btn-connect"),
    btnBargeIn: document.getElementById("btn-barge-in"),
    btnMute: document.getElementById("btn-mute"),
    btnDemo: document.getElementById("btn-demo"),
    btnReset: document.getElementById("btn-reset"),
    btnClearChat: document.getElementById("btn-clear-chat"),
    voiceTextForm: document.getElementById("voice-text-form"),
    voiceTextInput: document.getElementById("voice-text-input"),
    metricLastTotal: document.getElementById("metric-last-total"),
    metricModeBadge: document.getElementById("metric-mode-badge"),
    metricAvgTotal: document.getElementById("metric-avg-total"),
    metricTurnCount: document.getElementById("metric-turn-count"),
    metricLlmTtft: document.getElementById("metric-llm-ttft"),
    metricTps: document.getElementById("metric-tps"),
    metricTtsTtfb: document.getElementById("metric-tts-ttfb"),
    metricEou: document.getElementById("metric-eou"),
    metricToolLast: document.getElementById("metric-tool-last"),
    agentStateBadge: document.getElementById("agent-state-badge"),
    waveform: document.getElementById("waveform"),
    chatFeed: document.getElementById("chat-feed"),
    waterfallList: document.getElementById("waterfall-list"),
    sseIndicator: document.getElementById("sse-indicator"),
    apptCount: document.getElementById("appt-count"),
    appointmentsList: document.getElementById("appointments-list"),
    slotsList: document.getElementById("slots-list"),
    specialtyFilter: document.getElementById("specialty-filter"),
    remoteAudioContainer: document.getElementById("remote-audio-container"),
  };

  let room = null;
  let livekitConnecting = false;
  let isMuted = false;
  let interimUserMsg = null;
  let lastAssistantMsgEl = null;
  const turnHistory = [];
  let latestBookingId = null;

  // Keyless Browser Voice state (Web Speech API + Local Mic VAD fallback)
  const browserSessionId = `browser-${Math.random().toString(36).slice(2, 10)}`;
  let browserVoiceActive = false;
  let sttMode = SpeechRecognitionCtor ? "webspeech" : "local-vad";
  let localSttAvailable = false;
  let localSttProvider = "";
  let fasterWhisperAvailable = false;
  let localTtsAvailable = false;
  let recognition = null;
  let recognitionRunning = false;
  let recognitionRestartTimer = null;
  let micStream = null;
  let audioCtx = null;
  let micSource = null;
  let vadAnalyser = null;
  let vadProcessor = null;
  let vadGain = null;
  let vadRafId = null;
  let silenceTimer = null;
  let browserMute = false;
  let turnInFlight = false;
  let activeUtterance = null;
  let activeAudioEl = null;
  let activeAudioUrl = null;
  let activeSpokenText = "";
  let ttsCancelTimer = null;
  let ttsEndFallbackTimer = null;
  let ttsFallbackTimer = null;
  let audioPlayTimeoutTimer = null;
  let audioEndFallbackTimer = null;
  let lastVadResetAt = 0;
  let webspeechAbortCount = 0;
  let webspeechHasResult = false;
  let webspeechSpeechHeardAt = 0;

  // Local VAD recording state
  let vadRecording = false;
  let vadSamples = [];
  let vadSampleCount = 0;
  let vadPreRoll = [];
  let vadSpeechStartAt = 0;
  let vadLastVoiceAt = 0;
  let vadActiveFrames = 0;
  let vadBargeInFrames = 0;
  let vadTtsBusySince = 0;
  let greetedOnce = false;
  const MIC_ICON = `<svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="9" y="2" width="6" height="12" rx="3"/><path d="M5 11a7 7 0 0 0 14 0M12 18v4M8 22h8"/></svg>`;
  const STOP_ICON = `<svg viewBox="0 0 24 24" width="18" height="18" fill="currentColor" aria-hidden="true"><rect x="6" y="6" width="12" height="12" rx="2"/></svg>`;

  function setPill(node, label, ok) {
    node.textContent = label;
    node.className = `pill ${ok ? "pill-ok" : "pill-warn"}`;
  }

  function initWebSpeechPill() {
    const hasRec = Boolean(SpeechRecognitionCtor);
    const hasTts = "speechSynthesis" in window;
    if (fasterWhisperAvailable) {
      setPill(el.pillWebSpeech, "Browser Voice: Faster-Whisper STT", true);
    } else if (hasRec && hasTts) {
      setPill(el.pillWebSpeech, "Browser Voice: ready (keyless)", true);
    } else if (localSttAvailable) {
      setPill(el.pillWebSpeech, "Browser Voice: Local Mic VAD (offline)", true);
    } else if (hasTts) {
      setPill(el.pillWebSpeech, "Browser Voice: TTS + text (no STT)", false);
    } else {
      setPill(el.pillWebSpeech, "Browser Voice: unsupported", false);
    }
  }

  async function refreshHealth() {
    try {
      const resp = await fetch("/api/health");
      const data = await resp.json();
      localSttAvailable = Boolean(data.local_stt_available);
      localSttProvider = String(data.local_stt_provider || "");
      fasterWhisperAvailable = Boolean(data.faster_whisper_available);
      localTtsAvailable = Boolean(data.local_tts_available);
      if (fasterWhisperAvailable && !browserVoiceActive) {
        sttMode = "local-vad";
      }
      setPill(el.pillApi, `FastAPI: ${data.available_slots} open slots`, true);
      setPill(el.pillGroq, `Groq: ${data.groq_configured ? data.llm_model : "key needed"}`, data.groq_configured);
      setPill(
        el.pillTts,
        `${data.tts_provider.toUpperCase()}: ${data.tts_configured ? "ready" : "key needed"}`,
        data.tts_configured
      );
      // LiveKit is optional: hide its pill and button entirely unless credentials exist.
      setPill(el.pillLivekit, "LiveKit: ready", true);
      el.pillLivekit.hidden = !data.livekit_configured;
      el.btnConnect.hidden = !data.livekit_configured;
      if (el.ttsProviderLabel) {
        el.ttsProviderLabel.textContent = data.tts_provider === "deepgram" ? "Deepgram" : "Cartesia";
      }
      initWebSpeechPill();
    } catch {
      setPill(el.pillApi, "FastAPI: offline", false);
    }
  }

  async function refreshSchedule() {
    const specialty = el.specialtyFilter.value;
    const slotsUrl = specialty
      ? `/api/slots?specialty=${encodeURIComponent(specialty)}`
      : "/api/slots";

    const [apptsResp, slotsResp] = await Promise.all([
      fetch("/api/appointments"),
      fetch(slotsUrl),
    ]);
    const appointments = await apptsResp.json();
    const slots = await slotsResp.json();

    el.apptCount.textContent = String(appointments.length);
    el.appointmentsList.innerHTML = appointments.length
      ? appointments
          .map(
            (a) => `
          <div class="appt-item ${a.booking_id === latestBookingId ? "highlight" : ""}">
            <div>
              <div><span class="appt-id">${escapeHtml(a.booking_id)}</span> · <strong>${escapeHtml(a.patient_name)}</strong></div>
              <div class="appt-meta">${escapeHtml(a.doctor_name)} (${escapeHtml(a.specialty)}) · ${escapeHtml(a.date)} ${escapeHtml(a.start_time)}</div>
              <div class="appt-meta">Phone: ${escapeHtml(a.phone)} · ${escapeHtml(a.reason)}</div>
            </div>
            <span class="slot-tag">${escapeHtml(a.status.toUpperCase())}</span>
          </div>`
          )
          .join("")
      : `<p class="muted-note">No confirmed appointments.</p>`;

    el.slotsList.innerHTML = slots.slice(0, 12).length
      ? slots
          .slice(0, 12)
          .map(
            (s) => `
          <div class="slot-item">
            <div>
              <div><strong>${escapeHtml(s.doctor_name)}</strong> · ${escapeHtml(s.specialty)}</div>
              <div class="slot-meta">${escapeHtml(s.date)} · ${escapeHtml(s.start_time)}–${escapeHtml(s.end_time)}</div>
            </div>
            <span class="slot-tag">${escapeHtml(s.id)}</span>
          </div>`
          )
          .join("")
      : `<p class="muted-note">No open slots match filter.</p>`;
  }

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function clearEmptyState() {
    const empty = el.chatFeed.querySelector(".empty-state");
    if (empty) empty.remove();
  }

  function setAgentState(state) {
    const normalized = String(state || "idle").toLowerCase();
    el.agentStateBadge.textContent = normalized.toUpperCase();
    el.agentStateBadge.className = `state-badge state-${normalized}`;
    if (normalized === "listening" || normalized === "speaking") {
      el.waveform.classList.add("active");
    } else {
      el.waveform.classList.remove("active");
    }
    el.btnBargeIn.disabled = !(browserVoiceActive && normalized === "speaking");
  }

  function appendTranscript(role, text, isFinal = true, customMeta = "") {
    if (!text) return;
    clearEmptyState();

    if (role === "user" && !isFinal) {
      if (!interimUserMsg) {
        interimUserMsg = document.createElement("div");
        interimUserMsg.className = "msg msg-user msg-interim";
        interimUserMsg.innerHTML = `<div class="msg-meta">Caller (listening...)</div><div class="msg-bubble"></div>`;
        el.chatFeed.appendChild(interimUserMsg);
      }
      interimUserMsg.querySelector(".msg-bubble").textContent = text;
      el.chatFeed.scrollTop = el.chatFeed.scrollHeight;
      return;
    }

    if (role === "user" && isFinal && interimUserMsg) {
      interimUserMsg.remove();
      interimUserMsg = null;
    }

    const msgEl = document.createElement("div");
    msgEl.className = `msg msg-${role}`;
    const label = role === "user" ? "Caller (Voice)" : "Maya (PulseCare AI)";
    msgEl.innerHTML = `
      <div class="msg-meta">
        <span>${label}</span>
        <span class="msg-badge-slot">${customMeta}</span>
      </div>
      <div class="msg-bubble">${escapeHtml(text)}</div>
    `;
    el.chatFeed.appendChild(msgEl);
    if (role === "assistant") {
      lastAssistantMsgEl = msgEl;
    }
    el.chatFeed.scrollTop = el.chatFeed.scrollHeight;
  }

  function appendSystemNote(text) {
    clearEmptyState();
    const note = document.createElement("div");
    note.className = "msg-meta";
    note.textContent = text;
    el.chatFeed.appendChild(note);
    el.chatFeed.scrollTop = el.chatFeed.scrollHeight;
  }

  function appendToolCard(toolEvent) {
    clearEmptyState();
    const card = document.createElement("div");
    card.className = "tool-card";
    const statusText = toolEvent.success ? "OK" : "ERR";
    const summary = JSON.stringify(toolEvent.result, null, 2);
    card.innerHTML = `
      <div class="tool-card-header">
        <span>TOOL: ${escapeHtml(toolEvent.name)}(${escapeHtml(JSON.stringify(toolEvent.args))})</span>
        <span>${statusText} · ${toolEvent.duration_ms} ms</span>
      </div>
      <pre>${escapeHtml(summary.length > 340 ? summary.slice(0, 340) + "\n..." : summary)}</pre>
    `;
    el.chatFeed.appendChild(card);
    el.chatFeed.scrollTop = el.chatFeed.scrollHeight;
    el.metricToolLast.textContent = `Tool API (${toolEvent.name}): ${toolEvent.duration_ms} ms`;

    if (toolEvent.result && toolEvent.result.booking_id) {
      latestBookingId = toolEvent.result.booking_id;
    }
  }

  function recordLatencyTurn(turn, modeLabel = "Live WebRTC", awaitingConfirm = false) {
    const totalMs =
      turn.perceived_total_ms !== null && turn.perceived_total_ms !== undefined
        ? turn.perceived_total_ms
        : turn.pipeline_sum_ms;
    if (totalMs == null) return;

    turnHistory.push({ ...turn, totalMs, modeLabel });
    const avg = turnHistory.reduce((acc, t) => acc + t.totalMs, 0) / turnHistory.length;

    el.metricLastTotal.innerHTML = `${Math.round(totalMs)} <small>ms</small>`;
    el.metricModeBadge.textContent = modeLabel;
    el.metricAvgTotal.innerHTML = `${Math.round(avg)} <small>ms</small>`;
    el.metricTurnCount.textContent = `${turnHistory.length} turn${turnHistory.length === 1 ? "" : "s"} measured`;

    if (turn.llm_ttft_ms != null) {
      el.metricLlmTtft.innerHTML = `${Math.round(turn.llm_ttft_ms)} <small>ms</small>`;
    }
    if (turn.tokens_per_sec != null) {
      el.metricTps.textContent = `${turn.tokens_per_sec}`;
    }
    if (turn.tts_ttfb_ms != null) {
      el.metricTtsTtfb.innerHTML = `${Math.round(turn.tts_ttfb_ms)} <small>ms</small>`;
    }
    if (turn.eou_ms != null) {
      el.metricEou.textContent = `EOU: ${Math.round(turn.eou_ms)} ms`;
    }

    const parts = [];
    if (turn.eou_ms != null) parts.push(`EOU ${Math.round(turn.eou_ms)}ms`);
    if (turn.llm_ttft_ms != null) parts.push(`Engine ${Math.round(turn.llm_ttft_ms)}ms`);
    if (turn.tool_total_ms > 0) parts.push(`Tool ${Math.round(turn.tool_total_ms)}ms`);
    if (turn.tts_ttfb_ms != null) parts.push(`TTS ${Math.round(turn.tts_ttfb_ms)}ms`);

    const isSim = modeLabel.toLowerCase().includes("sim");
    const confirmTag = awaitingConfirm
      ? `<span class="latency-pill confirm">Verify Before Booking</span> `
      : "";
    const badgeHtml = `${confirmTag}<span class="latency-pill ${isSim ? "sim" : ""}">${Math.round(totalMs)} ms${
      parts.length ? " · " + parts.join(" · ") : ""
    }</span>`;

    if (lastAssistantMsgEl) {
      const slot = lastAssistantMsgEl.querySelector(".msg-badge-slot");
      if (slot && !slot.innerHTML) {
        slot.innerHTML = badgeHtml;
      }
    }

    renderWaterfall();
  }

  function renderWaterfall() {
    if (!turnHistory.length) {
      el.waterfallList.innerHTML = `<p class="muted-note">No turns recorded yet.</p>`;
      return;
    }
    const maxTotal = Math.max(...turnHistory.map((t) => t.totalMs), 250);
    el.waterfallList.innerHTML = turnHistory
      .slice(-6)
      .map((t) => {
        const eou = t.eou_ms || 0;
        const llm = t.llm_ttft_ms || 0;
        const tool = t.tool_total_ms || 0;
        const tts = t.tts_ttfb_ms || 0;
        const pct = (v) => `${Math.max(0, Math.min(100, (v / maxTotal) * 100)).toFixed(1)}%`;
        return `
          <div class="wf-row">
            <span>Turn #${t.turn_id}</span>
            <div class="wf-bar" title="EOU ${eou}ms | Engine ${llm}ms | Tool ${tool}ms | TTS ${tts}ms">
              <div class="wf-seg sw-eou" style="width:${pct(eou)}"></div>
              <div class="wf-seg sw-llm" style="width:${pct(llm)}"></div>
              <div class="wf-seg sw-tool" style="width:${pct(tool)}"></div>
              <div class="wf-seg sw-tts" style="width:${pct(tts)}"></div>
            </div>
            <span>${Math.round(t.totalMs)} ms</span>
          </div>
        `;
      })
      .join("");
  }

  // ---- Keyless Browser Voice Mode (Web Speech API + Local Mic VAD Fallback) ----
  function isTtsSpeaking() {
    const synthBusy = Boolean(
      "speechSynthesis" in window &&
        (window.speechSynthesis.speaking || window.speechSynthesis.pending || activeUtterance)
    );
    const audioBusy = Boolean(activeAudioEl && !activeAudioEl.paused);
    return synthBusy || audioBusy;
  }

  function isEchoOfAssistant(transcript) {
    if (!isTtsSpeaking() || !activeSpokenText) return false;
    const norm = (s) =>
      String(s || "")
        .toLowerCase()
        .replace(/[^a-z0-9\s]/g, " ")
        .replace(/\s+/g, " ")
        .trim();
    const spoken = norm(activeSpokenText);
    const heard = norm(transcript);
    if (!heard || heard.length < 3) return false;
    if (/^(stop|wait|hold on|excuse me|no|cancel|repeat)\b/.test(heard)) {
      return false;
    }
    const heardWords = heard.split(" ").filter(Boolean);
    if (heardWords.length < 3 && heard.length < 18) {
      return false;
    }
    return spoken.includes(heard);
  }

  function resetSilenceTimer() {
    clearTimeout(silenceTimer);
    if (!browserVoiceActive || browserMute) return;
    silenceTimer = setTimeout(() => {
      if (browserVoiceActive && !browserMute && !turnInFlight && !isTtsSpeaking() && !vadRecording) {
        sendBrowserVoiceTurn("", "silence");
      } else if (browserVoiceActive && !browserMute) {
        resetSilenceTimer();
      }
    }, 10000);
  }

  function cancelSpeechSynthesis() {
    clearTimeout(ttsCancelTimer);
    clearTimeout(ttsEndFallbackTimer);
    clearTimeout(ttsFallbackTimer);
    clearTimeout(audioPlayTimeoutTimer);
    clearTimeout(audioEndFallbackTimer);
    activeUtterance = null;
    activeSpokenText = "";
    if ("speechSynthesis" in window) {
      try {
        window.speechSynthesis.cancel();
      } catch {}
    }
    if (activeAudioEl) {
      try {
        activeAudioEl.onplay = null;
        activeAudioEl.onended = null;
        activeAudioEl.onerror = null;
        activeAudioEl.pause();
        activeAudioEl.src = "";
      } catch {}
      activeAudioEl = null;
    }
    if (activeAudioUrl) {
      URL.revokeObjectURL(activeAudioUrl);
      activeAudioUrl = null;
    }
  }

  function interruptSpeech(reason = "Barge-in") {
    if (isTtsSpeaking()) {
      cancelSpeechSynthesis();
      appendSystemNote(`⚡ ${reason}: caller interrupted agent`);
      if (browserVoiceActive) {
        setAgentState("listening");
        resetSilenceTimer();
      }
    }
  }

  async function playBackendTtsFallback(text, t0, resolveOnce) {
    clearTimeout(audioPlayTimeoutTimer);
    clearTimeout(audioEndFallbackTimer);
    if (!localTtsAvailable) {
      if (browserVoiceActive) {
        setAgentState("listening");
        resetSilenceTimer();
      } else {
        setAgentState("idle");
      }
      resolveOnce(0);
      return;
    }
    let audio = null;
    let url = null;
    const cleanupAudio = () => {
      clearTimeout(audioPlayTimeoutTimer);
      clearTimeout(audioEndFallbackTimer);
      if (audio && activeAudioEl !== audio) return;
      if (activeAudioEl) {
        try {
          activeAudioEl.onplay = null;
          activeAudioEl.onended = null;
          activeAudioEl.onerror = null;
          activeAudioEl.pause();
        } catch {}
        activeAudioEl = null;
      }
      if (activeAudioUrl && (!url || activeAudioUrl === url)) {
        URL.revokeObjectURL(activeAudioUrl);
        activeAudioUrl = null;
      }
      activeSpokenText = "";
      if (browserVoiceActive) {
        setAgentState("listening");
        resetSilenceTimer();
      } else {
        setAgentState("idle");
      }
      resolveOnce(0);
    };

    try {
      const resp = await fetch("/api/voice/tts", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text }),
      });
      if (!resp.ok) {
        throw new Error(`TTS HTTP ${resp.status}`);
      }
      const blob = await resp.blob();
      url = URL.createObjectURL(blob);
      audio = new Audio(url);
      activeAudioEl = audio;
      activeAudioUrl = url;
      activeSpokenText = text;

      audio.onplay = () => {
        if (activeAudioEl !== audio) return;
        clearTimeout(audioPlayTimeoutTimer);
        setAgentState("speaking");
        clearTimeout(audioEndFallbackTimer);
        audioEndFallbackTimer = setTimeout(cleanupAudio, Math.max(5000, text.length * 90 + 2000));
        resolveOnce(Math.round(performance.now() - t0));
      };
      audio.onended = cleanupAudio;
      audio.onerror = cleanupAudio;

      audioPlayTimeoutTimer = setTimeout(() => {
        if (activeAudioEl === audio && audio.paused) {
          cleanupAudio();
        }
      }, 2500);

      await audio.play();
    } catch {
      cleanupAudio();
    }
  }

  function speakBrowserText(text) {
    return new Promise((resolve) => {
      if (!text) {
        resolve(0);
        return;
      }

      clearTimeout(ttsCancelTimer);
      clearTimeout(ttsEndFallbackTimer);
      clearTimeout(ttsFallbackTimer);
      clearTimeout(audioPlayTimeoutTimer);
      clearTimeout(audioEndFallbackTimer);

      const t0 = performance.now();
      let resolved = false;
      const resolveOnce = (ms) => {
        if (!resolved) {
          resolved = true;
          resolve(ms);
        }
      };

      if (!("speechSynthesis" in window)) {
        playBackendTtsFallback(text, t0, resolveOnce);
        return;
      }

      const utter = new SpeechSynthesisUtterance(text);
      utter.rate = 1.04;
      activeUtterance = utter;
      activeSpokenText = text;
      let started = false;

      const finishUtterance = (cancelSynth = false) => {
        if (activeUtterance !== utter) return;
        clearTimeout(ttsEndFallbackTimer);
        clearTimeout(ttsFallbackTimer);
        activeUtterance = null;
        activeSpokenText = "";
        if (cancelSynth && "speechSynthesis" in window) {
          try {
            window.speechSynthesis.cancel();
          } catch {}
        }
        if (browserVoiceActive) {
          setAgentState("listening");
          resetSilenceTimer();
        } else {
          setAgentState("idle");
        }
        resolveOnce(started ? Math.round(performance.now() - t0) : 0);
      };

      utter.onstart = () => {
        if (activeUtterance !== utter) return;
        started = true;
        clearTimeout(ttsFallbackTimer);
        setAgentState("speaking");
        clearTimeout(ttsEndFallbackTimer);
        ttsEndFallbackTimer = setTimeout(
          () => finishUtterance(true),
          Math.max(4500, text.length * 80 + 1500)
        );
        resolveOnce(Math.round(performance.now() - t0));
      };
      utter.onend = () => finishUtterance(false);
      utter.onerror = () => {
        if (activeUtterance !== utter) return;
        if (!started && localTtsAvailable) {
          activeUtterance = null;
          clearTimeout(ttsEndFallbackTimer);
          clearTimeout(ttsFallbackTimer);
          playBackendTtsFallback(text, t0, resolveOnce);
          return;
        }
        finishUtterance(true);
      };

      const startSpeaking = () => {
        if (activeUtterance !== utter) {
          resolveOnce(0);
          return;
        }
        if (window.speechSynthesis.paused) {
          window.speechSynthesis.resume();
        }
        window.speechSynthesis.speak(utter);

        // If browser speechSynthesis silently fails to start, fall back to offline SAPI WAV TTS
        ttsFallbackTimer = setTimeout(() => {
          if (!started && activeUtterance === utter) {
            if (localTtsAvailable) {
              activeUtterance = null;
              window.speechSynthesis.cancel();
              playBackendTtsFallback(text, t0, resolveOnce);
            } else {
              resolveOnce(Math.round(performance.now() - t0));
              finishUtterance(true);
            }
          }
        }, 650);
      };

      if (activeAudioEl) {
        try {
          activeAudioEl.onplay = null;
          activeAudioEl.onended = null;
          activeAudioEl.onerror = null;
          activeAudioEl.pause();
        } catch {}
        activeAudioEl = null;
      }

      // Chrome/Edge can silently drop speak() if called in the same tick as cancel()
      if (window.speechSynthesis.speaking || window.speechSynthesis.pending) {
        window.speechSynthesis.cancel();
        ttsCancelTimer = setTimeout(startSpeaking, 40);
      } else {
        startSpeaking();
      }
    });
  }

  function encodeWav16k(floatChunks, inputSampleRate) {
    let totalLen = 0;
    for (const c of floatChunks) totalLen += c.length;
    const merged = new Float32Array(totalLen);
    let offset = 0;
    for (const c of floatChunks) {
      merged.set(c, offset);
      offset += c.length;
    }

    const targetRate = 16000;
    let resampled = merged;
    if (inputSampleRate !== targetRate && totalLen > 0) {
      const ratio = inputSampleRate / targetRate;
      const newLen = Math.max(1, Math.round(totalLen / ratio));
      resampled = new Float32Array(newLen);
      for (let i = 0; i < newLen; i++) {
        const srcIdx = i * ratio;
        const lo = Math.floor(srcIdx);
        const hi = Math.min(totalLen - 1, lo + 1);
        const frac = srcIdx - lo;
        resampled[i] = merged[lo] * (1 - frac) + merged[hi] * frac;
      }
    }

    const dataBytes = resampled.length * 2;
    const buffer = new ArrayBuffer(44 + dataBytes);
    const view = new DataView(buffer);
    const writeStr = (pos, s) => {
      for (let i = 0; i < s.length; i++) view.setUint8(pos + i, s.charCodeAt(i));
    };

    writeStr(0, "RIFF");
    view.setUint32(4, 36 + dataBytes, true);
    writeStr(8, "WAVE");
    writeStr(12, "fmt ");
    view.setUint32(16, 16, true);
    view.setUint16(20, 1, true); // PCM
    view.setUint16(22, 1, true); // mono
    view.setUint32(24, targetRate, true);
    view.setUint32(28, targetRate * 2, true);
    view.setUint16(32, 2, true);
    view.setUint16(34, 16, true);
    writeStr(36, "data");
    view.setUint32(40, dataBytes, true);

    let bytePos = 44;
    for (let i = 0; i < resampled.length; i++) {
      const s = Math.max(-1, Math.min(1, resampled[i]));
      view.setInt16(bytePos, s < 0 ? s * 0x8000 : s * 0x7fff, true);
      bytePos += 2;
    }
    return new Blob([buffer], { type: "audio/wav" });
  }

  async function sendLocalAudioTurn(wavBlob) {
    if (turnInFlight || !browserVoiceActive) return;
    clearTimeout(silenceTimer);
    turnInFlight = true;
    setAgentState("thinking");

    const t0 = performance.now();
    try {
      const url = `/api/voice/audio?session_id=${encodeURIComponent(browserSessionId)}&patient_name=${encodeURIComponent(
        el.patientName.value.trim()
      )}`;
      const resp = await fetch(url, {
        method: "POST",
        headers: { "Content-Type": "audio/wav" },
        body: wavBlob,
      });
      if (!resp.ok) {
        throw new Error(`Voice audio API failed (${resp.status})`);
      }
      const data = await resp.json();
      const apiRoundTripMs = performance.now() - t0;

      if (!data.transcript || !data.transcript.trim()) {
        if (interimUserMsg) {
          interimUserMsg.remove();
          interimUserMsg = null;
        }
        if (browserVoiceActive && !isTtsSpeaking()) {
          setAgentState("listening");
          resetSilenceTimer();
        }
        return;
      }

      appendTranscript("user", data.transcript.trim(), true);

      for (const ev of data.tool_events || []) {
        appendToolCard(ev);
      }
      if (data.schedule_changed) {
        refreshSchedule();
      }

      appendTranscript("assistant", data.reply, true);
      const ttsStartMs = await speakBrowserText(data.reply);
      const engineMs = Math.max(0.5, Number((data.server_ms - data.tool_total_ms).toFixed(1)));

      const sttProviderLabel = data.stt_provider || localSttProvider || "local-stt";
      recordLatencyTurn(
        {
          turn_id: turnHistory.length + 1,
          eou_ms: 750,
          llm_ttft_ms: Math.round(data.stt_ms + engineMs),
          tokens_per_sec: `STT (${sttProviderLabel})`,
          tool_total_ms: data.tool_total_ms,
          tts_ttfb_ms: ttsStartMs,
          perceived_total_ms: Math.round(apiRoundTripMs + ttsStartMs),
        },
        fasterWhisperAvailable ? "Local Mic VAD + Faster-Whisper" : "Local Mic VAD + Offline STT",
        data.awaiting_confirmation
      );
    } catch (err) {
      if (interimUserMsg) {
        interimUserMsg.remove();
        interimUserMsg = null;
      }
      appendSystemNote(`⚠ Local voice turn failed: ${err.message}`);
      setAgentState(browserVoiceActive ? "listening" : "idle");
      if (browserVoiceActive) resetSilenceTimer();
    } finally {
      turnInFlight = false;
    }
  }

  async function sendBrowserVoiceTurn(transcript, event = "speech") {
    clearTimeout(silenceTimer);
    if (event === "silence" && (turnInFlight || browserMute || isTtsSpeaking() || vadRecording)) {
      return;
    }

    if (event === "speech" && transcript.trim()) {
      appendTranscript("user", transcript.trim(), true);
    } else if (event === "silence") {
      appendSystemNote("⏱ Silence detected (10s) — prompting caller...");
    }

    turnInFlight = true;
    setAgentState("thinking");
    const t0 = performance.now();
    try {
      const resp = await fetch("/api/voice/turn", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          session_id: browserSessionId,
          transcript,
          event,
          patient_name: el.patientName.value.trim(),
        }),
      });
      if (!resp.ok) {
        throw new Error(`Voice turn API failed (${resp.status})`);
      }
      const data = await resp.json();
      const apiRoundTripMs = performance.now() - t0;

      for (const ev of data.tool_events || []) {
        appendToolCard(ev);
      }
      if (data.schedule_changed) {
        refreshSchedule();
      }

      appendTranscript("assistant", data.reply, true);
      const ttsStartMs = await speakBrowserText(data.reply);
      const engineMs = Math.max(0.5, Number((apiRoundTripMs - data.tool_total_ms).toFixed(1)));

      recordLatencyTurn(
        {
          turn_id: turnHistory.length + 1,
          eou_ms: 0,
          llm_ttft_ms: engineMs,
          tokens_per_sec: "Keyless NLU",
          tool_total_ms: data.tool_total_ms,
          tts_ttfb_ms: ttsStartMs,
          perceived_total_ms: Math.round(apiRoundTripMs + ttsStartMs),
        },
        sttMode === "local-vad" ? "Local Mic VAD + Offline STT" : "Browser Voice (Web Speech)",
        data.awaiting_confirmation
      );
    } catch (err) {
      appendSystemNote(`⚠ Voice turn failed: ${err.message}`);
      setAgentState(browserVoiceActive ? "listening" : "idle");
      if (browserVoiceActive) resetSilenceTimer();
    } finally {
      turnInFlight = false;
    }
  }

  function resetVadBuffers() {
    vadRecording = false;
    vadSamples = [];
    vadSampleCount = 0;
    vadPreRoll = [];
    vadActiveFrames = 0;
    vadBargeInFrames = 0;
  }

  async function startMicVisualizer() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      throw new Error("Microphone capture (getUserMedia) is unavailable in this browser.");
    }
    micStream = await navigator.mediaDevices.getUserMedia({
      audio: {
        echoCancellation: true,
        noiseSuppression: true,
        autoGainControl: true,
      },
    });
    const Ctx = window.AudioContext || window.webkitAudioContext;
    if (!Ctx) return;
    audioCtx = new Ctx();
    if (audioCtx.state === "suspended") {
      await audioCtx.resume().catch(() => {});
    }
    micSource = audioCtx.createMediaStreamSource(micStream);
    vadAnalyser = audioCtx.createAnalyser();
    vadAnalyser.fftSize = 64;
    micSource.connect(vadAnalyser);

    // Local VAD PCM recorder (captures audio cleanly when sttMode === "local-vad")
    vadProcessor = audioCtx.createScriptProcessor(2048, 1, 1);
    vadGain = audioCtx.createGain();
    vadGain.gain.value = 0;
    micSource.connect(vadProcessor);
    vadProcessor.connect(vadGain);
    vadGain.connect(audioCtx.destination);

    resetVadBuffers();
    const inputRate = audioCtx.sampleRate;
    const maxSamples = inputRate * 12;

    vadProcessor.onaudioprocess = (ev) => {
      if (!browserVoiceActive || browserMute || sttMode !== "local-vad") {
        if (vadRecording) resetVadBuffers();
        return;
      }
      const ch = ev.inputBuffer.getChannelData(0);
      let sumSq = 0;
      for (let i = 0; i < ch.length; i++) {
        sumSq += ch[i] * ch[i];
      }
      const rms = Math.sqrt(sumSq / ch.length);
      const now = performance.now();
      const ttsBusy = isTtsSpeaking();

      if (!vadRecording) {
        vadPreRoll.push(new Float32Array(ch));
        if (vadPreRoll.length > 6) vadPreRoll.shift();

        if (!ttsBusy) {
          vadTtsBusySince = 0;
        }
        if (ttsBusy) {
          // Speaker bleed-through tripped barge-in on the agent's own voice.
          // Ignore the mic for the first 900 ms of agent speech and then
          // require ~370 ms of clearly loud speech before interrupting.
          if (!vadTtsBusySince) vadTtsBusySince = now;
          if (now - vadTtsBusySince < 900) {
            vadBargeInFrames = 0;
            return;
          }
          if (rms > 0.12) {
            vadBargeInFrames += 1;
            if (vadBargeInFrames >= 8) {
              interruptSpeech("Barge-in");
              vadRecording = true;
              vadSamples = vadPreRoll.slice();
              vadSampleCount = vadSamples.reduce((n, a) => n + a.length, 0);
              vadSpeechStartAt = now;
              vadLastVoiceAt = now;
              vadActiveFrames = 3;
              vadBargeInFrames = 0;
              appendTranscript("user", "Listening...", false);
            }
          } else {
            vadBargeInFrames = 0;
          }
          return;
        }

        if (!turnInFlight && rms > 0.014) {
          vadRecording = true;
          vadSamples = vadPreRoll.slice();
          vadSampleCount = vadSamples.reduce((n, a) => n + a.length, 0);
          vadSpeechStartAt = now;
          vadLastVoiceAt = now;
          vadActiveFrames = 1;
          resetSilenceTimer();
          appendTranscript("user", "Listening...", false);
        }
        return;
      }

      vadSamples.push(new Float32Array(ch));
      vadSampleCount += ch.length;

      if (rms > 0.011) {
        vadLastVoiceAt = now;
        vadActiveFrames += 1;
        resetSilenceTimer();
      }

      if (now - vadLastVoiceAt >= 750 || vadSampleCount >= maxSamples) {
        const chunks = vadSamples;
        const speechMs = vadLastVoiceAt - vadSpeechStartAt;
        const activeFrames = vadActiveFrames;
        resetVadBuffers();
        if (speechMs < 60 && activeFrames < 2) {
          if (interimUserMsg) {
            interimUserMsg.remove();
            interimUserMsg = null;
          }
          return;
        }
        const wavBlob = encodeWav16k(chunks, inputRate);
        sendLocalAudioTurn(wavBlob);
      }
    };

    const freqBuf = new Uint8Array(vadAnalyser.frequencyBinCount);
    const timeBuf = new Uint8Array(vadAnalyser.fftSize);
    const bars = el.waveform.querySelectorAll("span");
    el.waveform.classList.add("mic-live");

    const loop = () => {
      if (!browserVoiceActive) return;
      if (audioCtx && audioCtx.state === "suspended") {
        audioCtx.resume().catch(() => {});
      }
      vadAnalyser.getByteFrequencyData(freqBuf);
      vadAnalyser.getByteTimeDomainData(timeBuf);

      let sumSq = 0;
      for (let i = 0; i < timeBuf.length; i++) {
        const centered = (timeBuf[i] - 128) / 128;
        sumSq += centered * centered;
      }
      const rms = Math.sqrt(sumSq / timeBuf.length);
      const speakingDetected = !browserMute && rms > 0.025;
      const now = performance.now();

      if (speakingDetected) {
        el.waveform.classList.add("vad-speaking");
        if (!isTtsSpeaking() && now - lastVadResetAt > 500) {
          lastVadResetAt = now;
          resetSilenceTimer();
        }
        if (
          sttMode === "webspeech" &&
          !webspeechHasResult &&
          !isTtsSpeaking() &&
          !turnInFlight &&
          localSttAvailable
        ) {
          if (!webspeechSpeechHeardAt) {
            webspeechSpeechHeardAt = now;
          } else if (now - webspeechSpeechHeardAt > 2500) {
            switchToLocalVad("no-webspeech-results");
            return;
          }
        }
      } else {
        el.waveform.classList.remove("vad-speaking");
        if (
          sttMode === "webspeech" &&
          !webspeechHasResult &&
          webspeechSpeechHeardAt &&
          !isTtsSpeaking() &&
          !turnInFlight &&
          localSttAvailable &&
          now - webspeechSpeechHeardAt > 3000
        ) {
          switchToLocalVad("no-webspeech-results");
          return;
        }
      }

      bars.forEach((bar, idx) => {
        const val = browserMute ? 0 : freqBuf[idx % freqBuf.length] || 0;
        bar.style.height = `${Math.max(5, Math.min(22, Math.round(val / 10)))}px`;
      });
      vadRafId = requestAnimationFrame(loop);
    };
    loop();
  }

  function stopMicVisualizer() {
    if (vadRafId) cancelAnimationFrame(vadRafId);
    vadRafId = null;
    resetVadBuffers();
    if (vadProcessor) {
      try {
        vadProcessor.onaudioprocess = null;
        vadProcessor.disconnect();
      } catch {}
      vadProcessor = null;
    }
    if (vadGain) {
      try {
        vadGain.disconnect();
      } catch {}
      vadGain = null;
    }
    if (vadAnalyser) {
      try {
        vadAnalyser.disconnect();
      } catch {}
      vadAnalyser = null;
    }
    if (micSource) {
      try {
        micSource.disconnect();
      } catch {}
      micSource = null;
    }
    if (audioCtx) {
      audioCtx.close().catch(() => {});
      audioCtx = null;
    }
    if (micStream) {
      micStream.getTracks().forEach((t) => t.stop());
      micStream = null;
    }
    el.waveform.classList.remove("mic-live", "vad-speaking");
    el.waveform.querySelectorAll("span").forEach((b) => (b.style.height = ""));
  }

  function teardownRecognition() {
    recognitionRunning = false;
    if (!recognition) return;
    const old = recognition;
    recognition = null;
    old.onstart = null;
    old.onspeechstart = null;
    old.onresult = null;
    old.onerror = null;
    old.onend = null;
    try {
      old.abort();
    } catch {}
  }

  function scheduleRecognitionRestart(delayMs = 180, attempt = 0) {
    clearTimeout(recognitionRestartTimer);
    if (!browserVoiceActive || browserMute || sttMode !== "webspeech") return;
    recognitionRestartTimer = setTimeout(() => {
      if (!browserVoiceActive || browserMute || sttMode !== "webspeech" || recognitionRunning) return;
      startWebSpeechRecognition(attempt);
    }, delayMs);
  }

  function startWebSpeechRecognition(attempt = 0) {
    if (!browserVoiceActive || browserMute || sttMode !== "webspeech" || !SpeechRecognitionCtor) return;
    teardownRecognition();

    const rec = new SpeechRecognitionCtor();
    recognition = rec;
    rec.continuous = true;
    rec.interimResults = true;
    rec.maxAlternatives = 1;
    rec.lang = "en-US";

    rec.onstart = () => {
      if (recognition !== rec) return;
      recognitionRunning = true;
      webspeechAbortCount = 0;
      if (browserVoiceActive && !isTtsSpeaking() && !turnInFlight) {
        setAgentState("listening");
      }
    };

    rec.onspeechstart = () => {
      if (recognition !== rec || browserMute || !browserVoiceActive) return;
      resetSilenceTimer();
      interruptSpeech("Barge-in");
    };

    rec.onresult = (event) => {
      if (recognition !== rec || browserMute || !browserVoiceActive) return;
      webspeechAbortCount = 0;
      let interim = "";
      let finalText = "";
      for (let i = event.resultIndex; i < event.results.length; i++) {
        const res = event.results[i];
        if (res.isFinal) {
          finalText += res[0].transcript;
        } else {
          interim += res[0].transcript;
        }
      }
      if (interim.trim() || finalText.trim()) {
        webspeechHasResult = true;
        webspeechSpeechHeardAt = 0;
      }
      if (interim.trim()) {
        if (isEchoOfAssistant(interim)) return;
        resetSilenceTimer();
        interruptSpeech("Barge-in");
        appendTranscript("user", interim.trim(), false);
      }
      if (finalText.trim()) {
        if (isEchoOfAssistant(finalText)) return;
        webspeechHasResult = false;
        webspeechSpeechHeardAt = 0;
        resetSilenceTimer();
        interruptSpeech("Barge-in");
        sendBrowserVoiceTurn(finalText.trim(), "speech");
      }
    };

    rec.onerror = (ev) => {
      if (recognition !== rec || !browserVoiceActive) return;
      const errCode = ev.error;
      if (errCode === "no-speech") {
        if (!webspeechHasResult && webspeechSpeechHeardAt && localSttAvailable && micStream) {
          switchToLocalVad("no-speech");
        }
        return;
      }
      if (errCode === "aborted") {
        webspeechAbortCount += 1;
        if (webspeechAbortCount >= 3 && localSttAvailable && micStream) {
          switchToLocalVad("aborted");
        }
        return;
      }
      if (errCode === "audio-capture") {
        if (localSttAvailable && micStream) {
          switchToLocalVad("audio-capture");
        } else {
          stopBrowserVoice("⚠ No microphone detected. Check audio/site permissions.");
        }
        return;
      }
      if (errCode === "not-allowed") {
        stopBrowserVoice("⚠ Microphone permission denied or no microphone detected. Check audio/site permissions.");
        return;
      }
      if (errCode === "network" || errCode === "service-not-allowed" || errCode === "language-not-supported") {
        switchToLocalVad(errCode);
      }
    };

    rec.onend = () => {
      if (recognition !== rec) return;
      recognitionRunning = false;
      if (browserVoiceActive && !browserMute && sttMode === "webspeech") {
        scheduleRecognitionRestart(180, 0);
      }
    };

    try {
      rec.start();
    } catch (err) {
      if (recognition !== rec) return;
      if (err && err.name === "InvalidStateError" && attempt < 5) {
        scheduleRecognitionRestart(300, attempt + 1);
      } else if (localSttAvailable && micStream) {
        switchToLocalVad(err?.message || err?.name || "start-failed");
      } else {
        appendSystemNote(`⚠ Voice recognition restart failed: ${err?.message || err}`);
      }
    }
  }

  function switchToLocalVad(reason) {
    clearTimeout(recognitionRestartTimer);
    teardownRecognition();
    if (!localSttAvailable) {
      stopBrowserVoice(`⚠ Browser SpeechRecognition ${reason} error and no offline STT backend is available. Use the text turn box below.`);
      return;
    }
    if (!micStream) {
      stopBrowserVoice(`⚠ Microphone stream unavailable for Local VAD after SpeechRecognition ${reason} error.`);
      return;
    }
    sttMode = "local-vad";
    resetVadBuffers();
    appendSystemNote(`🎙 Switched to Local Mic VAD + Offline Speech Recognition (${reason} bypass). Speak normally!`);
    if (!isTtsSpeaking() && !turnInFlight) {
      setAgentState("listening");
    }
    resetSilenceTimer();
  }

  function stopBrowserVoice(reasonNote = "") {
    browserVoiceActive = false;
    browserMute = false;
    webspeechAbortCount = 0;
    webspeechHasResult = false;
    webspeechSpeechHeardAt = 0;
    clearTimeout(silenceTimer);
    clearTimeout(recognitionRestartTimer);
    if (interimUserMsg) {
      interimUserMsg.remove();
      interimUserMsg = null;
    }
    teardownRecognition();
    cancelSpeechSynthesis();
    stopMicVisualizer();
    el.btnBrowserVoice.classList.remove("active-voice");
    el.btnBrowserVoice.innerHTML = MIC_ICON;
    el.btnBrowserVoice.title = "Start voice (mic)";
    el.btnMute.disabled = true;
    el.btnMute.textContent = "Mute Mic";
    setAgentState("idle");
    if (reasonNote) {
      appendSystemNote(reasonNote);
    }
  }

  async function toggleBrowserVoice() {
    if (browserVoiceActive) {
      stopBrowserVoice();
      return;
    }

    if (room) {
      await connectLiveKit();
    }

    if (!SpeechRecognitionCtor && !localSttAvailable) {
      appendTranscript(
        "assistant",
        "Neither Web SpeechRecognition nor offline backend STT is available here. Use the turn box below to test the keyless agent.",
        true
      );
      return;
    }

    browserVoiceActive = true;
    browserMute = false;
    webspeechAbortCount = 0;
    webspeechHasResult = false;
    webspeechSpeechHeardAt = 0;
    sttMode = fasterWhisperAvailable || !SpeechRecognitionCtor ? "local-vad" : "webspeech";
    el.btnBrowserVoice.classList.add("active-voice");
    el.btnBrowserVoice.innerHTML = STOP_ICON;
    el.btnBrowserVoice.title = "Stop voice";
    el.btnMute.disabled = false;
    el.btnMute.textContent = "Mute Mic";

    try {
      await startMicVisualizer();
    } catch (err) {
      stopBrowserVoice(`⚠ Microphone access failed: ${err.message}. Allow microphone permission and try again.`);
      return;
    }
    if (!browserVoiceActive) return;

    if (sttMode === "webspeech") {
      startWebSpeechRecognition(0);
    } else {
      appendSystemNote(
        fasterWhisperAvailable
          ? "🎙 Local Mic VAD + Faster-Whisper STT active. Speak into your microphone!"
          : "🎙 Local Mic VAD + Offline Speech Recognition active. Speak into your microphone!"
      );
      setAgentState("listening");
      resetSilenceTimer();
    }

    // Greet once per conversation. Re-starting the mic (or the mic restarting after an
    // error) must not make Maya introduce herself again and again.
    if (!greetedOnce) {
      greetedOnce = true;
      const greeting = "Hi, I'm Maya from PulseCare Clinic. Ask me for open slots, or say a booking ID.";
      appendTranscript("assistant", greeting, true);
      await speakBrowserText(greeting);
    }
  }

  // ---- LiveKit + Groq WebRTC Voice Mode ----
  async function connectLiveKit() {
    if (livekitConnecting) return;

    if (room) {
      el.btnConnect.disabled = true;
      try {
        await room.disconnect();
      } finally {
        room = null;
        el.remoteAudioContainer.innerHTML = "";
        el.btnConnect.classList.remove("connected");
        el.btnConnect.innerHTML = `<span class="dot"></span> Connect LiveKit Voice`;
        el.btnConnect.disabled = false;
        el.btnMute.disabled = true;
        setAgentState("idle");
      }
      return;
    }

    if (browserVoiceActive) {
      stopBrowserVoice();
    }

    const LiveKit = window.LivekitClient;
    if (!LiveKit) {
      appendSystemNote("⚠ LiveKit client SDK failed to load. Check network access or use the mic button or the text box.");
      return;
    }

    livekitConnecting = true;
    el.btnConnect.disabled = true;
    el.btnConnect.innerHTML = `<span class="dot"></span> Connecting...`;
    let candidateRoom = null;

    try {
      const tokenResp = await fetch("/api/livekit-token", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          room_name: el.roomName.value.trim() || "pulsecare-clinic-room",
          participant_name: el.patientName.value.trim() || "Patient",
        }),
      });
      if (!tokenResp.ok) {
        throw new Error(`Token request failed (${tokenResp.status})`);
      }
      const tokenData = await tokenResp.json();
      if (!tokenData.configured) {
        appendTranscript(
          "assistant",
          "LiveKit is not used here. Click the mic button to talk with offline Whisper.",
          true
        );
        return;
      }

      candidateRoom = new LiveKit.Room({ adaptiveStream: true, dynacast: true });

      candidateRoom.on(LiveKit.RoomEvent.TrackSubscribed, (track) => {
        if (track.kind === LiveKit.Track.Kind.Audio) {
          const audioEl = track.attach();
          audioEl.autoplay = true;
          el.remoteAudioContainer.appendChild(audioEl);
          audioEl.play().catch(() => {});
        }
      });

      candidateRoom.on(LiveKit.RoomEvent.TrackUnsubscribed, (track) => {
        if (track.kind === LiveKit.Track.Kind.Audio) {
          track.detach().forEach((node) => node.remove());
        }
      });

      candidateRoom.on(LiveKit.RoomEvent.DataReceived, (payload, _participant, _kind, topic) => {
        if (topic !== TELEMETRY_TOPIC) return;
        try {
          const msg = JSON.parse(new TextDecoder().decode(payload));
          if (msg.type === "agent_state") {
            setAgentState(msg.new_state);
          } else if (msg.type === "barge_in") {
            appendSystemNote("⚡ Barge-in detected: caller interrupted agent");
          } else if (msg.type === "transcript") {
            appendTranscript(msg.role, msg.text, msg.is_final);
          } else if (msg.type === "tool_call") {
            appendToolCard(msg);
            refreshSchedule();
          } else if (msg.type === "latency_turn") {
            recordLatencyTurn(msg, "LiveKit + Groq WebRTC");
          }
        } catch (err) {
          console.error("Failed to parse telemetry:", err);
        }
      });

      candidateRoom.on(LiveKit.RoomEvent.Disconnected, (reason) => {
        if (room !== candidateRoom) return;
        room = null;
        el.remoteAudioContainer.innerHTML = "";
        el.btnConnect.classList.remove("connected");
        el.btnConnect.innerHTML = `<span class="dot"></span> Connect LiveKit Voice`;
        el.btnConnect.disabled = false;
        el.btnMute.disabled = true;
        setAgentState("idle");
        if (reason && reason !== LiveKit.DisconnectReason?.CLIENT_INITIATED) {
          appendSystemNote(`LiveKit disconnected (${reason}).`);
        }
      });

      await candidateRoom.connect(tokenData.url, tokenData.token);
      room = candidateRoom;

      if (typeof room.startAudio === "function") {
        await room.startAudio().catch(() => {});
      }

      try {
        await room.localParticipant.setMicrophoneEnabled(true);
      } catch (micErr) {
        appendSystemNote(`⚠ Connected to LiveKit, but microphone could not be enabled: ${micErr.message}`);
      }

      el.btnConnect.classList.add("connected");
      el.btnConnect.innerHTML = `<span class="dot"></span> Disconnect`;
      el.btnMute.disabled = false;
      isMuted = false;
      el.btnMute.textContent = "Mute Mic";
      setAgentState("listening");
      appendSystemNote(`🔊 Connected to LiveKit room "${tokenData.room_name}".`);
    } catch (err) {
      if (candidateRoom) {
        try {
          await candidateRoom.disconnect();
        } catch {}
      }
      room = null;
      el.btnConnect.classList.remove("connected");
      el.btnConnect.innerHTML = `<span class="dot"></span> Connect LiveKit Voice`;
      el.btnMute.disabled = true;
      setAgentState("idle");
      appendSystemNote(`⚠ LiveKit connection failed: ${err.message}`);
    } finally {
      livekitConnecting = false;
      el.btnConnect.disabled = false;
      if (!room) {
        el.btnConnect.innerHTML = `<span class="dot"></span> Connect LiveKit Voice`;
      }
    }
  }

  async function toggleMute() {
    if (browserVoiceActive) {
      browserMute = !browserMute;
      el.btnMute.textContent = browserMute ? "Unmute Mic" : "Mute Mic";
      if (micStream) {
        micStream.getAudioTracks().forEach((t) => {
          t.enabled = !browserMute;
        });
      }
      if (browserMute) {
        clearTimeout(silenceTimer);
        clearTimeout(recognitionRestartTimer);
        if (recognition && recognitionRunning) {
          try {
            recognition.stop();
          } catch {}
        }
      } else {
        scheduleRecognitionRestart();
        resetSilenceTimer();
      }
      return;
    }
    if (!room) return;
    isMuted = !isMuted;
    await room.localParticipant.setMicrophoneEnabled(!isMuted);
    el.btnMute.textContent = isMuted ? "Unmute Mic" : "Mute Mic";
  }

  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

  async function runSimulatedLiveCall() {
    el.btnDemo.disabled = true;
    const patient = el.patientName.value.trim() || "Jordan Lee";
    const phone = "555-0184";

    try {
      setAgentState("listening");
      appendTranscript("user", "Hi, do you have any dental appointments available tomorrow?", true);
      await sleep(300);
      setAgentState("thinking");

      const t1 = performance.now();
      const slotsResp = await fetch("/api/slots?specialty=Dentistry&date=tomorrow");
      const slots = await slotsResp.json();
      const tool1Ms = Number((performance.now() - t1).toFixed(1));
      const chosenSlot = slots[0];

      appendToolCard({
        name: "check_available_slots",
        args: { specialty: "Dentistry", date: "tomorrow" },
        duration_ms: tool1Ms,
        success: slotsResp.ok,
        result: { count: slots.length, first_slot: chosenSlot || null },
      });

      setAgentState("speaking");
      const reply1 = chosenSlot
        ? `Hi ${patient}! Dr. Elena Rostova has an opening tomorrow at ${chosenSlot.start_time} in slot ${chosenSlot.id}. Would you like that time?`
        : "I checked Dentistry for tomorrow, and those slots are currently full.";
      appendTranscript("assistant", reply1, true);
      recordLatencyTurn(
        {
          turn_id: turnHistory.length + 1,
          eou_ms: 95,
          llm_ttft_ms: 128,
          tokens_per_sec: "265 tok/s",
          tool_total_ms: tool1Ms,
          tts_ttfb_ms: 108,
          perceived_total_ms: 331 + tool1Ms,
        },
        "Keyless Fallback Simulation"
      );
      await sleep(750);

      if (chosenSlot) {
        // Verify before booking read-back turn
        appendTranscript("user", `Yes, hold ${chosenSlot.id} for ${patient}, phone ${phone}.`, true);
        await sleep(300);
        appendTranscript(
          "assistant",
          `Let me verify before booking: Dentistry with ${chosenSlot.doctor_name} on ${chosenSlot.date} at ${chosenSlot.start_time} for ${patient}, phone 5 5 5, 0 1 8 4. Shall I confirm?`,
          true
        );
        recordLatencyTurn(
          {
            turn_id: turnHistory.length + 1,
            eou_ms: 86,
            llm_ttft_ms: 115,
            tokens_per_sec: "278 tok/s",
            tool_total_ms: 0,
            tts_ttfb_ms: 101,
            perceived_total_ms: 302,
          },
          "Keyless Fallback Simulation",
          true
        );
        await sleep(750);

        appendTranscript("user", "Yes, confirm it.", true);
        await sleep(300);
        setAgentState("thinking");

        const t2 = performance.now();
        const bookResp = await fetch("/api/appointments", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            slot_id: chosenSlot.id,
            patient_name: patient,
            phone,
            reason: "Dental checkup",
          }),
        });
        const booked = await bookResp.json();
        const tool2Ms = Number((performance.now() - t2).toFixed(1));

        appendToolCard({
          name: "book_appointment",
          args: { slot_id: chosenSlot.id, patient_name: patient, phone, confirmed: true },
          duration_ms: tool2Ms,
          success: bookResp.ok,
          result: booked,
        });

        setAgentState("speaking");
        appendTranscript(
          "assistant",
          `Confirmed! Booking ${booked.booking_id} is booked with ${booked.doctor_name} on ${booked.date} at ${booked.start_time}.`,
          true
        );
        recordLatencyTurn(
          {
            turn_id: turnHistory.length + 1,
            eou_ms: 88,
            llm_ttft_ms: 119,
            tokens_per_sec: "282 tok/s",
            tool_total_ms: tool2Ms,
            tts_ttfb_ms: 102,
            perceived_total_ms: 309 + tool2Ms,
          },
          "Keyless Fallback Simulation"
        );
      }
    } finally {
      await sleep(350);
      setAgentState("idle");
      el.btnDemo.disabled = false;
      refreshSchedule();
    }
  }

  function connectSse() {
    const sse = new EventSource("/api/events");
    sse.addEventListener("connected", () => {
      el.sseIndicator.textContent = "SSE: live";
    });
    sse.addEventListener("schedule_updated", () => {
      refreshSchedule();
      refreshHealth();
    });
    sse.onerror = () => {
      el.sseIndicator.textContent = "SSE: reconnecting";
    };
  }

  el.btnBrowserVoice.addEventListener("click", toggleBrowserVoice);
  el.btnConnect.addEventListener("click", connectLiveKit);
  el.btnBargeIn.addEventListener("click", () => interruptSpeech("Manual barge-in"));
  el.btnMute.addEventListener("click", toggleMute);
  el.btnDemo.addEventListener("click", runSimulatedLiveCall);
  el.voiceTextForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    const text = el.voiceTextInput.value.trim();
    if (!text) return;
    el.voiceTextInput.value = "";
    if (room) {
      appendSystemNote("LiveKit voice call is active — speak into your microphone or disconnect to use the keyless text turn box.");
      return;
    }
    interruptSpeech("Barge-in");
    await sendBrowserVoiceTurn(text, "speech");
    if (!browserVoiceActive && !isTtsSpeaking()) setAgentState("idle");
  });
  el.btnReset.addEventListener("click", async () => {
    greetedOnce = false;
    latestBookingId = null;
    await fetch("/api/reset", { method: "POST" });
    await refreshSchedule();
    await refreshHealth();
  });
  el.btnClearChat.addEventListener("click", () => {
    greetedOnce = false;
    el.chatFeed.innerHTML = `<div class="empty-state">Conversation log cleared.</div>`;
    turnHistory.length = 0;
    lastAssistantMsgEl = null;
    renderWaterfall();
  });
  el.specialtyFilter.addEventListener("change", refreshSchedule);

  initWebSpeechPill();
  refreshHealth();
  refreshSchedule();
  connectSse();
})();
