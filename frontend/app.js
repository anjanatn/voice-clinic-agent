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
  let isMuted = false;
  let interimUserMsg = null;
  let lastAssistantMsgEl = null;
  const turnHistory = [];
  let latestBookingId = null;

  // Keyless Browser Voice state (Web Speech API)
  const browserSessionId = `browser-${Math.random().toString(36).slice(2, 10)}`;
  let browserVoiceActive = false;
  let recognition = null;
  let micStream = null;
  let audioCtx = null;
  let vadRafId = null;
  let silenceTimer = null;
  // Browser-voice turn handling: what Maya is saying right now (to filter her own
  // voice leaking back into the mic), final speech waiting to be sent as one turn,
  // and whether a turn request is already in flight.
  let agentSpokenText = "";
  let agentSpeechEndedAt = 0;
  let pendingFinalText = "";
  let finalFlushTimer = null;
  let turnInFlight = false;
  let queuedTurnText = "";
  const FINAL_MERGE_MS = 650;
  const ECHO_TAIL_MS = 900;
  let browserMute = false;

  function setPill(node, label, ok) {
    node.textContent = label;
    node.className = `pill ${ok ? "pill-ok" : "pill-warn"}`;
  }

  function initWebSpeechPill() {
    const hasRec = Boolean(SpeechRecognitionCtor);
    const hasTts = "speechSynthesis" in window;
    if (hasRec && hasTts) {
      setPill(el.pillWebSpeech, "Browser Voice: ready (keyless)", true);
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
      setPill(el.pillApi, `FastAPI: ${data.available_slots} open slots`, true);
      setPill(el.pillGroq, `Groq: ${data.groq_configured ? data.llm_model : "key needed"}`, data.groq_configured);
      setPill(
        el.pillTts,
        `${data.tts_provider.toUpperCase()}: ${data.tts_configured ? "ready" : "key needed"}`,
        data.tts_configured
      );
      setPill(el.pillLivekit, `LiveKit: ${data.livekit_configured ? "ready" : "key needed"}`, data.livekit_configured);
      el.ttsProviderLabel.textContent = data.tts_provider === "deepgram" ? "Deepgram" : "Cartesia";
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

  // ---- Keyless Browser Voice Mode (Web Speech API) ----
  function resetSilenceTimer() {
    clearTimeout(silenceTimer);
    if (!browserVoiceActive) return;
    silenceTimer = setTimeout(() => {
      if (browserVoiceActive && !(window.speechSynthesis && window.speechSynthesis.speaking)) {
        sendBrowserVoiceTurn("", "silence");
      }
    }, 10000);
  }

  function normalizeWords(text) {
    return (text || "")
      .toLowerCase()
      .replace(/[^a-z0-9\s']/g, " ")
      .split(/\s+/)
      .filter(Boolean);
  }

  // True when recognized text is mostly Maya's own words picked up from the speakers.
  function isLikelyEcho(text) {
    const speakingNow = "speechSynthesis" in window && window.speechSynthesis.speaking;
    if (!speakingNow && performance.now() - agentSpeechEndedAt > ECHO_TAIL_MS) return false;
    const heard = normalizeWords(text);
    if (!heard.length) return true;
    const spoken = new Set(normalizeWords(agentSpokenText));
    if (!spoken.size) return false;
    const overlap = heard.filter((w) => spoken.has(w)).length;
    return overlap / heard.length >= 0.6;
  }

  function flushPendingFinal() {
    clearTimeout(finalFlushTimer);
    finalFlushTimer = null;
    const text = pendingFinalText.trim();
    pendingFinalText = "";
    if (!text || !browserVoiceActive) return;
    if (turnInFlight) {
      queuedTurnText = `${queuedTurnText} ${text}`.trim();
      return;
    }
    sendBrowserVoiceTurn(text, "speech");
  }

  function interruptSpeech(reason = "Barge-in") {
    if ("speechSynthesis" in window && window.speechSynthesis.speaking) {
      window.speechSynthesis.cancel();
      appendSystemNote(`⚡ ${reason}: caller interrupted agent`);
      if (browserVoiceActive) setAgentState("listening");
    }
  }

  function speakBrowserText(text) {
    return new Promise((resolve) => {
      if (!("speechSynthesis" in window)) {
        resolve(0);
        return;
      }
      window.speechSynthesis.cancel();
      const utter = new SpeechSynthesisUtterance(text);
      utter.rate = 1.04;
      agentSpokenText = text;
      const t0 = performance.now();
      let started = false;
      utter.onstart = () => {
        started = true;
        setAgentState("speaking");
        resolve(Math.round(performance.now() - t0));
      };
      utter.onend = () => {
        agentSpeechEndedAt = performance.now();
        if (browserVoiceActive) {
          setAgentState("listening");
          resetSilenceTimer();
        } else {
          setAgentState("idle");
        }
        if (!started) resolve(0);
      };
      utter.onerror = () => {
        agentSpeechEndedAt = performance.now();
        if (browserVoiceActive) setAgentState("listening");
        if (!started) resolve(0);
      };
      window.speechSynthesis.speak(utter);
      setTimeout(() => {
        if (!started) resolve(Math.round(performance.now() - t0));
      }, 600);
    });
  }

  async function sendBrowserVoiceTurn(transcript, event = "speech") {
    clearTimeout(silenceTimer);
    if (turnInFlight) {
      // Never run two turns at once: the second reply would cut off the first and
      // the server-side dialogue state would see the turns out of order.
      if (event === "speech") queuedTurnText = `${queuedTurnText} ${transcript}`.trim();
      return;
    }
    turnInFlight = true;
    try {
      await runBrowserVoiceTurn(transcript, event);
    } finally {
      turnInFlight = false;
    }
    if (queuedTurnText && browserVoiceActive) {
      const next = queuedTurnText;
      queuedTurnText = "";
      sendBrowserVoiceTurn(next, "speech");
    }
  }

  async function runBrowserVoiceTurn(transcript, event) {
    if (event === "speech" && transcript.trim()) {
      appendTranscript("user", transcript.trim(), true);
    } else if (event === "silence") {
      appendSystemNote("⏱ Silence detected (10s) — prompting caller...");
    }

    setAgentState("thinking");
    const t0 = performance.now();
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
      "Keyless Browser Voice (Web Speech)",
      data.awaiting_confirmation
    );
  }

  async function startMicVisualizer() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) return;
    try {
      micStream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const Ctx = window.AudioContext || window.webkitAudioContext;
      if (!Ctx) return;
      audioCtx = new Ctx();
      const source = audioCtx.createMediaStreamSource(micStream);
      const analyser = audioCtx.createAnalyser();
      analyser.fftSize = 32;
      source.connect(analyser);
      const buf = new Uint8Array(analyser.frequencyBinCount);
      const bars = el.waveform.querySelectorAll("span");
      const loop = () => {
        if (!browserVoiceActive) return;
        analyser.getByteFrequencyData(buf);
        bars.forEach((bar, idx) => {
          const val = buf[idx % buf.length] || 0;
          bar.style.height = `${Math.max(5, Math.min(22, Math.round(val / 10)))}px`;
        });
        vadRafId = requestAnimationFrame(loop);
      };
      loop();
    } catch {
      // Mic visualizer optional if blocked
    }
  }

  function stopMicVisualizer() {
    if (vadRafId) cancelAnimationFrame(vadRafId);
    vadRafId = null;
    if (audioCtx) {
      audioCtx.close().catch(() => {});
      audioCtx = null;
    }
    if (micStream) {
      micStream.getTracks().forEach((t) => t.stop());
      micStream = null;
    }
    el.waveform.querySelectorAll("span").forEach((b) => (b.style.height = ""));
  }

  async function toggleBrowserVoice() {
    if (browserVoiceActive) {
      browserVoiceActive = false;
      clearTimeout(silenceTimer);
      clearTimeout(finalFlushTimer);
      finalFlushTimer = null;
      pendingFinalText = "";
      queuedTurnText = "";
      if (recognition) {
        try {
          recognition.stop();
        } catch {}
        recognition = null;
      }
      if ("speechSynthesis" in window) window.speechSynthesis.cancel();
      stopMicVisualizer();
      el.btnBrowserVoice.classList.remove("active-voice");
      el.btnBrowserVoice.innerHTML = `<span class="dot"></span> Talk Now (Keyless Browser Voice)`;
      el.btnMute.disabled = true;
      setAgentState("idle");
      return;
    }

    if (!SpeechRecognitionCtor) {
      appendTranscript(
        "assistant",
        "Web SpeechRecognition is not supported in this browser (use Chrome or Edge for mic input, or type into the turn box below to test the keyless agent).",
        true
      );
      return;
    }

    browserVoiceActive = true;
    browserMute = false;
    el.btnBrowserVoice.classList.add("active-voice");
    el.btnBrowserVoice.innerHTML = `<span class="dot"></span> Stop Browser Voice`;
    el.btnMute.disabled = false;
    el.btnMute.textContent = "Mute Mic";

    await startMicVisualizer();

    recognition = new SpeechRecognitionCtor();
    recognition.continuous = true;
    recognition.interimResults = true;
    recognition.lang = "en-US";


    recognition.onresult = (event) => {
      if (browserMute) return;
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
      // Drop Maya's own voice coming back through the mic; only real caller speech
      // can barge in or become a turn.
      if (interim.trim() && !isLikelyEcho(interim)) {
        if (normalizeWords(interim).length >= 2) interruptSpeech("Barge-in");
        appendTranscript("user", `${pendingFinalText} ${interim}`.trim(), false);
        clearTimeout(silenceTimer);
        // Caller is still talking: hold back any final text collected so far.
        if (finalFlushTimer) {
          clearTimeout(finalFlushTimer);
          finalFlushTimer = setTimeout(flushPendingFinal, FINAL_MERGE_MS);
        }
      }
      if (finalText.trim() && !isLikelyEcho(finalText)) {
        interruptSpeech("Barge-in");
        // Chrome often splits one sentence into several final results at short
        // pauses; merge them so the agent sees "book dentistry tomorrow at 10" as one turn.
        pendingFinalText = `${pendingFinalText} ${finalText.trim()}`.trim();
        clearTimeout(finalFlushTimer);
        finalFlushTimer = setTimeout(flushPendingFinal, FINAL_MERGE_MS);
      }
    };

    recognition.onerror = (ev) => {
      // "no-speech" fires after a few seconds of quiet, often while Maya is still
      // talking; the 10 s silence timer already handles real silence, so ignore it.
      if (ev.error !== "no-speech" && ev.error !== "aborted") {
        appendSystemNote(`Speech recognition error: ${ev.error}`);
      }
    };

    recognition.onend = () => {
      if (browserVoiceActive && !browserMute) {
        try {
          recognition.start();
        } catch {}
      }
    };

    try {
      recognition.start();
      const greeting = "Hi, I'm Maya from PulseCare Clinic. Ask me for open slots, or say a booking ID.";
      appendTranscript("assistant", greeting, true);
      await speakBrowserText(greeting);
      setAgentState("listening");
      resetSilenceTimer();
    } catch (err) {
      appendSystemNote(`Microphone start failed: ${err.message}`);
    }
  }

  // ---- LiveKit + Groq WebRTC Voice Mode ----
  async function connectLiveKit() {
    if (room) {
      await room.disconnect();
      room = null;
      el.btnConnect.classList.remove("connected");
      el.btnConnect.innerHTML = `<span class="dot"></span> Connect LiveKit Voice`;
      el.btnMute.disabled = true;
      setAgentState("idle");
      return;
    }

    const tokenResp = await fetch("/api/livekit-token", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        room_name: el.roomName.value.trim() || "pulsecare-clinic-room",
        participant_name: el.patientName.value.trim() || "Patient",
      }),
    });
    const tokenData = await tokenResp.json();
    if (!tokenData.configured) {
      appendTranscript(
        "assistant",
        "LiveKit credentials are not configured in .env yet. Click 'Talk Now (Keyless Browser Voice)' to speak immediately with zero API keys, or add LIVEKIT_*, GROQ_API_KEY, and CARTESIA_API_KEY to .env.",
        true
      );
      return;
    }

    const LiveKit = window.LivekitClient;
    room = new LiveKit.Room({ adaptiveStream: true, dynacast: true });

    room.on(LiveKit.RoomEvent.TrackSubscribed, (track) => {
      if (track.kind === LiveKit.Track.Kind.Audio) {
        const audioEl = track.attach();
        el.remoteAudioContainer.appendChild(audioEl);
      }
    });

    room.on(LiveKit.RoomEvent.DataReceived, (payload, _participant, _kind, topic) => {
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

    room.on(LiveKit.RoomEvent.Disconnected, () => {
      room = null;
      el.btnConnect.classList.remove("connected");
      el.btnConnect.innerHTML = `<span class="dot"></span> Connect LiveKit Voice`;
      el.btnMute.disabled = true;
      setAgentState("idle");
    });

    await room.connect(tokenData.url, tokenData.token);
    await room.localParticipant.setMicrophoneEnabled(true);
    el.btnConnect.classList.add("connected");
    el.btnConnect.innerHTML = `<span class="dot"></span> Disconnect`;
    el.btnMute.disabled = false;
    isMuted = false;
    el.btnMute.textContent = "Mute Mic";
    setAgentState("listening");
  }

  async function toggleMute() {
    if (browserVoiceActive) {
      browserMute = !browserMute;
      el.btnMute.textContent = browserMute ? "Unmute Mic" : "Mute Mic";
      if (browserMute && recognition) {
        try { recognition.stop(); } catch {}
      } else if (!browserMute && recognition) {
        try { recognition.start(); } catch {}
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
    interruptSpeech("Barge-in");
    await sendBrowserVoiceTurn(text, "speech");
    if (!browserVoiceActive) setAgentState("idle");
  });
  el.btnReset.addEventListener("click", async () => {
    latestBookingId = null;
    await fetch("/api/reset", { method: "POST" });
    await refreshSchedule();
    await refreshHealth();
  });
  el.btnClearChat.addEventListener("click", () => {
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
