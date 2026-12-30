/* SchemeSense — Unified Frontend Wiring (Voice Agent + 3,397-Scheme Search + ML Analyzer + Insights) */
(() => {
  const API_BASE = window.location.protocol === "file:" ? "http://127.0.0.1:8000" : "";

  // Shared Elements
  const navLang = document.getElementById("navLang");
  const navStatusPill = document.getElementById("navStatusPill");
  const serviceBadges = document.getElementById("serviceBadges");

  // Search Elements
  const heroSearchForm = document.getElementById("heroSearchForm");
  const heroSearchInput = document.getElementById("heroSearchInput");
  const heroLevelFilter = document.getElementById("heroLevelFilter");
  const searchResultsPanel = document.getElementById("searchResultsPanel");
  const searchResultsTitle = document.getElementById("searchResultsTitle");
  const searchResultsGrid = document.getElementById("searchResultsGrid");
  const closeResultsBtn = document.getElementById("closeResultsBtn");
  const viewAllCats = document.getElementById("viewAllCats");
  const catCards = Array.from(document.querySelectorAll(".cat-card"));

  // Voice Agent Elements
  const voiceLang = document.getElementById("voiceLang");
  const voiceCity = document.getElementById("voiceCity");
  const micBtn = document.getElementById("micBtn");
  const recBtn = document.getElementById("recBtn");
  const voiceInput = document.getElementById("voiceInput");
  const voiceSendBtn = document.getElementById("voiceSendBtn");
  const stopAudioBtn = document.getElementById("stopAudioBtn");
  const typeInsteadBtn = document.getElementById("typeInsteadBtn");
  const voiceTypeDrawer = document.getElementById("voiceTypeDrawer");

  if (typeInsteadBtn && voiceTypeDrawer) {
    typeInsteadBtn.addEventListener("click", () => {
      voiceTypeDrawer.classList.toggle("hidden");
      if (!voiceTypeDrawer.classList.contains("hidden")) {
        voiceInput.focus();
      }
    });
  }
  const autoSpeak = document.getElementById("autoSpeak");
  const waveform = document.getElementById("waveform");
  const micStatus = document.getElementById("micStatus");
  const voiceAnswer = document.getElementById("voiceAnswer");
  const voiceMeta = document.getElementById("voiceMeta");
  const transcriptText = document.getElementById("transcriptText");
  const transcriptBadge = document.getElementById("transcriptBadge");

  function setTranscript(text, status = "Transcribed", cls = "ok") {
    if (transcriptText) {
      transcriptText.textContent = text || "Your spoken words will appear here live as you speak...";
      transcriptText.classList.toggle("muted", !text);
    }
    if (transcriptBadge) {
      transcriptBadge.textContent = status;
      transcriptBadge.className = "badge-chip" + (cls ? ` ${cls}` : "");
    }
  }

  // Sync navbar language with voice selector & translate whole website
  function setAppLanguage(langCode) {
    navLang.value = langCode;
    voiceLang.value = langCode;
    if (window.SchemeSenseI18N) {
      window.SchemeSenseI18N.applyLanguage(langCode);
    }
  }
  navLang.addEventListener("change", () => setAppLanguage(navLang.value));
  voiceLang.addEventListener("change", () => setAppLanguage(voiceLang.value));

  try {
    const savedLang = localStorage.getItem("schemesense_lang");
    if (savedLang) setAppLanguage(savedLang);
  } catch { }

  function esc(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  // ---- Health & Service Badges ----
  async function loadHealth() {
    try {
      const res = await fetch(`${API_BASE}/health`);
      const data = await res.json();
      const loaded = data.models_loaded || {};
      const allOk = Object.values(loaded).every(Boolean);
      navStatusPill.textContent = allOk ? "● All Models Live" : "● Partial Models";
      navStatusPill.className = "status-dot-pill" + (allOk ? "" : " warn");

      const bhashini = data.services?.bhashini_asr_tts || "fallback";
      const llm = data.services?.llm || "offline_grounded";
      const weather = data.services?.weather_api || "fallback";
      serviceBadges.innerHTML = `
        <span class="badge-chip ${bhashini === "live" ? "ok" : "warn"}">Bhashini: ${esc(bhashini)}</span>
        <span class="badge-chip ${llm === "live" ? "ok" : "warn"}">LLM: ${esc(llm)}</span>
        <span class="badge-chip ${weather.includes("live") ? "ok" : "warn"}">Weather: ${esc(weather)}</span>
      `;
    } catch {
      navStatusPill.textContent = "● Backend Offline";
      navStatusPill.className = "status-dot-pill warn";
    }
  }

  // ---- Recent Scheme Searches & Brief Pointers History ----
  const HISTORY_KEY = "schemesense_search_history_v1";
  const recentSearchesPanel = document.getElementById("recentSearchesPanel");
  const recentSearchesGrid = document.getElementById("recentSearchesGrid");
  const clearHistoryBtn = document.getElementById("clearHistoryBtn");

  function loadHistory() {
    try {
      const raw = localStorage.getItem(HISTORY_KEY);
      return raw ? JSON.parse(raw) : [];
    } catch {
      return [];
    }
  }

  function bindHistAsk(container) {
    if (!container) return;
    container.querySelectorAll("[data-hist-ask]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const title = btn.getAttribute("data-hist-ask");
        voiceInput.value = `Explain ${title}: benefits, eligibility, and required documents`;
        document.getElementById("voice-agent").scrollIntoView({ behavior: "smooth" });
        sendVoiceQuery(voiceInput.value, false);
      });
    });
  }

  function renderHistoryCard(entry) {
    return `
      <div class="history-card">
        <div>
          <div class="pill-row">
            <span class="mini-pill">${esc(entry.source)}</span>
            <span class="muted" style="font-size:0.75rem;">${esc(entry.time)}</span>
          </div>
          <h4>${esc(entry.title)}</h4>
          <ul class="brief-points">
            ${(entry.points || []).map((pt) => `<li>${esc(pt)}</li>`).join("")}
          </ul>
        </div>
        <div class="history-actions">
          ${entry.url ? `<a href="${esc(entry.url)}" target="_blank" rel="noopener noreferrer" class="btn btn-saffron btn-sm">🌐 Know More ↗</a>` : ""}
          <button type="button" class="btn btn-outline btn-sm" data-hist-ask="${esc(entry.title)}">🎤 Ask AI</button>
        </div>
      </div>`;
  }

  function renderHistory() {
    const latestBriefPanel = document.getElementById("latestBriefPanel");
    const latestBriefSlot = document.getElementById("latestBriefSlot");
    const list = loadHistory();

    // Latest result goes neatly into the left column below the submit button
    if (latestBriefPanel && latestBriefSlot) {
      if (list.length) {
        latestBriefPanel.classList.remove("hidden");
        latestBriefSlot.innerHTML = renderHistoryCard(list[0]);
        bindHistAsk(latestBriefSlot);
      } else {
        latestBriefPanel.classList.add("hidden");
        latestBriefSlot.innerHTML = "";
      }
    }

    // Older / previous searches stay neatly below like before
    if (!recentSearchesPanel || !recentSearchesGrid) return;
    const older = list.slice(1);
    if (!older.length) {
      recentSearchesPanel.classList.add("hidden");
      recentSearchesGrid.innerHTML = "";
      return;
    }
    recentSearchesPanel.classList.remove("hidden");
    recentSearchesGrid.innerHTML = older.map(renderHistoryCard).join("");
    bindHistAsk(recentSearchesGrid);
  }

  function addSearchHistory(entry) {
    const list = loadHistory().filter((item) => item.title.toLowerCase() !== entry.title.toLowerCase());
    list.unshift({
      ...entry,
      time: new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }),
    });
    const trimmed = list.slice(0, 8);
    try {
      localStorage.setItem(HISTORY_KEY, JSON.stringify(trimmed));
    } catch { }
    renderHistory();
  }

  if (clearHistoryBtn) {
    clearHistoryBtn.addEventListener("click", () => {
      try { localStorage.removeItem(HISTORY_KEY); } catch { }
      renderHistory();
    });
  }

  // ---- Real 3,397-Scheme Search & Category Filtering ----
  async function runSchemeSearch(query = "", category = "", level = "") {
    searchResultsPanel.classList.remove("hidden");
    searchResultsTitle.textContent = "Searching 3,397+ schemes...";
    searchResultsGrid.innerHTML = "";
    const params = new URLSearchParams();
    if (query) params.set("q", query);
    if (category) params.set("category", category);
    if (level) params.set("level", level);
    params.set("limit", "12");

    try {
      const res = await fetch(`${API_BASE}/api/v1/schemes/search?${params.toString()}`);
      const data = await res.json();
      const label = [query && `"${query}"`, category, level].filter(Boolean).join(" · ") || "All Schemes";
      searchResultsTitle.textContent = `Showing ${data.returned} of ${data.total} schemes (${label})`;

      if (!data.items.length) {
        searchResultsGrid.innerHTML = `<p class="muted">No schemes matched. Try a broader term like "Scholarship", "Farmer", "Pension", or "Health".</p>`;
        addSearchHistory({
          source: "Search",
          title: label,
          points: ["0 matching schemes found — try broader terms like Scholarship, Pension, or Farmer."],
          url: `https://www.myscheme.gov.in/search?q=${encodeURIComponent(query || category || "")}`,
        });
        return;
      }

      const topNames = data.items.slice(0, 2).map((x) => x.scheme_name).join("; ");
      const levels = [...new Set(data.items.map((x) => x.level).filter(Boolean))].join(" / ") || "Central / State";
      const topCat = data.items[0]?.primary_category || category || "General";
      addSearchHistory({
        source: category ? "Category" : "Search",
        title: label,
        points: [
          `Total matches: ${data.total} verified scheme(s).`,
          `Government level: ${levels}.`,
          `Main category: ${topCat}.`,
          `Top scheme: ${data.items[0]?.scheme_name || "—"}.`,
          `Second match: ${data.items[1]?.scheme_name || "Click Know More to browse all"}.`,
          `Next step: Tap Ask AI to hear eligibility & required documents.`,
        ],
        url: `https://www.myscheme.gov.in/search?q=${encodeURIComponent(query || category || "")}`,
      });

      searchResultsGrid.innerHTML = data.items
        .map((item) => {
          const officialUrl =
            item.official_url ||
            `https://www.myscheme.gov.in/search?q=${encodeURIComponent(item.scheme_name)}`;
          return `
          <div class="scheme-item">
            <div class="pill-row">
              <span class="mini-pill ${item.level.toLowerCase() === "central" ? "central" : "state"}">${esc(item.level || "Scheme")}</span>
              <span class="mini-pill">${esc(item.primary_category)}</span>
            </div>
            <h4>${esc(item.scheme_name)}</h4>
            <p>${esc(item.details)}${item.details.length >= 258 ? "..." : ""}</p>
            <div style="margin-top:auto;display:flex;gap:8px;flex-wrap:wrap;">
              <button type="button" class="btn btn-outline btn-sm" data-explain="${esc(item.scheme_name)}">Ask AI →</button>
              <a class="btn btn-saffron btn-sm" href="${esc(officialUrl)}" target="_blank" rel="noopener noreferrer">Check Docs &amp; Details ↗</a>
            </div>
          </div>`;
        })
        .join("");

      searchResultsGrid.querySelectorAll("[data-explain]").forEach((btn) => {
        btn.addEventListener("click", () => {
          const name = btn.getAttribute("data-explain");
          voiceInput.value = `Explain ${name} eligibility, benefits, and how to apply`;
          document.getElementById("voice-agent").scrollIntoView({ behavior: "smooth" });
          sendVoiceQuery(voiceInput.value, false);
        });
      });
    } catch (err) {
      searchResultsTitle.textContent = "Search failed: " + err.message;
    }
  }

  heroSearchForm.addEventListener("submit", (e) => {
    e.preventDefault();
    catCards.forEach((c) => c.classList.remove("active"));
    runSchemeSearch(heroSearchInput.value.trim(), "", heroLevelFilter.value);
    document.getElementById("categories").scrollIntoView({ behavior: "smooth" });
  });

  catCards.forEach((card) => {
    card.addEventListener("click", () => {
      catCards.forEach((c) => c.classList.remove("active"));
      card.classList.add("active");
      const cat = card.getAttribute("data-cat") || "";
      runSchemeSearch("", cat, heroLevelFilter.value);
    });
  });

  viewAllCats.addEventListener("click", (e) => {
    e.preventDefault();
    catCards.forEach((c) => c.classList.remove("active"));
    runSchemeSearch("", "", "");
  });

  closeResultsBtn.addEventListener("click", () => {
    searchResultsPanel.classList.add("hidden");
    catCards.forEach((c) => c.classList.remove("active"));
  });

  // ---- Voice Agent (Web Speech + IndicWhisper + SSE Streaming + TTS) ----
  let recognition = null;
  let isListening = false;
  let activeAudio = null;
  let mediaRecorder = null;
  let recordedChunks = [];
  let isRecording = false;

  function setStage(id, cls, text) {
    const el = document.getElementById(id);
    if (!el) return;
    el.className = "stage-pill " + (cls || "");
    el.querySelector("span").textContent = text;
  }

  function resetStages() {
    ["st-asr", "st-mod", "st-intent", "st-context", "st-llm", "st-tts"].forEach((id) => setStage(id, "", "waiting"));
  }

  const voiceFloatBar = document.getElementById("voiceFloatBar");
  const vfLabel = document.getElementById("vfLabel");
  const vfLine = document.getElementById("vfLine");
  const vfPauseBtn = document.getElementById("vfPauseBtn");
  const vfCloseBtn = document.getElementById("vfCloseBtn");
  const vfProgressBar = document.getElementById("vfProgressBar");
  let isVoicePaused = false;

  function setProgress(pct) {
    if (vfProgressBar) vfProgressBar.style.width = `${Math.max(0, Math.min(100, pct))}%`;
  }

  function setPausedUI(paused) {
    isVoicePaused = paused;
    if (voiceFloatBar) voiceFloatBar.classList.toggle("paused", paused);
    if (vfLabel) vfLabel.textContent = paused ? "Voice paused" : "AI is speaking...";
    if (vfPauseBtn) {
      vfPauseBtn.textContent = paused ? "▶ Continue" : "⏸ Pause";
      vfPauseBtn.classList.toggle("is-paused", paused);
    }
  }

  function showVoiceBar(lineText, labelText = "AI is speaking...") {
    if (!voiceFloatBar) return;
    setPausedUI(false);
    if (vfLabel) vfLabel.textContent = labelText;
    if (vfLine) vfLine.textContent = lineText || "Speaking response...";
    setProgress(5);
    voiceFloatBar.classList.remove("hidden");
  }

  function hideVoiceBar() {
    isVoicePaused = false;
    setProgress(0);
    if (voiceFloatBar) {
      voiceFloatBar.classList.add("hidden");
      voiceFloatBar.classList.remove("paused");
    }
  }

  if (vfPauseBtn) {
    vfPauseBtn.addEventListener("click", () => {
      if (activeAudio) {
        if (isVoicePaused) {
          activeAudio.play().catch(() => { });
          setPausedUI(false);
        } else {
          activeAudio.pause();
          setPausedUI(true);
        }
        return;
      }
      if ("speechSynthesis" in window && (window.speechSynthesis.speaking || window.speechSynthesis.paused)) {
        if (isVoicePaused) {
          window.speechSynthesis.resume();
          setPausedUI(false);
        } else {
          window.speechSynthesis.pause();
          setPausedUI(true);
        }
      }
    });
  }

  if (vfCloseBtn) {
    vfCloseBtn.addEventListener("click", () => {
      stopAudio();
      hideVoiceBar();
    });
  }

  function stopAudio() {
    if (activeAudio) {
      activeAudio.pause();
      activeAudio = null;
    }
    if ("speechSynthesis" in window) {
      window.speechSynthesis.cancel();
    }
    hideVoiceBar();
  }

  function cleanForSpeech(raw) {
    return String(raw || "")
      .replace(/\*\*/g, "")
      .replace(/\*/g, "")
      .replace(/[#_`]/g, "")
      .replace(/\s+/g, " ")
      .trim();
  }

  function speakText(text, ttsPayload, langCode) {
    if (!autoSpeak.checked || !text) return;
    stopAudio();
    const preview = cleanForSpeech(text);
    if (ttsPayload && ttsPayload.audio_base64) {
      const mime = ttsPayload.mime_type || "audio/wav";
      activeAudio = new Audio(`data:${mime};base64,${ttsPayload.audio_base64}`);
      activeAudio.ontimeupdate = () => {
        if (activeAudio && activeAudio.duration) {
          setProgress((activeAudio.currentTime / activeAudio.duration) * 100);
        }
      };
      activeAudio.onended = hideVoiceBar;
      activeAudio.onerror = hideVoiceBar;
      showVoiceBar(preview, "AI is speaking (Bhashini)...");
      activeAudio.play().catch(hideVoiceBar);
      setStage("st-tts", "done", "Bhashini audio");
      return;
    }
    if ("speechSynthesis" in window) {
      const targetLang = langCode || voiceLang.value || "en-IN";
      const targetPrefix = targetLang.toLowerCase().split("-")[0];
      const u = new SpeechSynthesisUtterance(preview);
      u.lang = targetLang;

      // Pick the best installed regional voice matching the selected language
      const voices = window.speechSynthesis.getVoices() || [];
      const exactVoice = voices.find((v) => v.lang && v.lang.toLowerCase() === targetLang.toLowerCase());
      const prefixVoice = voices.find((v) => v.lang && v.lang.toLowerCase().startsWith(targetPrefix));
      const picked = exactVoice || prefixVoice || null;
      if (picked) {
        u.voice = picked;
        u.lang = picked.lang;
      }

      const voiceLabel = picked ? `AI is speaking (${picked.name.slice(0, 22)})...` : `AI is speaking (${targetLang})...`;
      u.onstart = () => showVoiceBar(preview.slice(0, 140), voiceLabel);
      u.onboundary = (ev) => {
        if (typeof ev.charIndex === "number" && preview.length > 0) {
          const slice = preview.slice(ev.charIndex, ev.charIndex + 110);
          if (slice && vfLine) vfLine.textContent = slice;
          setProgress((ev.charIndex / preview.length) * 100);
        }
      };
      u.onend = () => {
        setProgress(100);
        setTimeout(hideVoiceBar, 350);
      };
      u.onerror = hideVoiceBar;
      showVoiceBar(preview.slice(0, 140), voiceLabel);
      window.speechSynthesis.speak(u);
      setStage("st-tts", "done", picked ? `${targetPrefix.toUpperCase()} Voice` : `Browser TTS (${targetLang})`);
    } else {
      setStage("st-tts", "active", "unavailable");
    }
  }

  async function sendVoiceQuery(text, fromVoice = false) {
    const cleaned = (text || "").trim();
    if (!cleaned) return;
    resetStages();
    setStage("st-asr", "done", fromVoice ? `voice (${voiceLang.value})` : "text input");
    setTranscript(cleaned, fromVoice ? `Voice (${voiceLang.value})` : "Text Query", "ok");
    voiceAnswer.textContent = "";
    voiceMeta.textContent = "Processing pipeline...";

    try {
      const res = await fetch(`${API_BASE}/api/v1/query/stream`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          query: cleaned,
          language: (voiceLang.value || navLang.value || "en-IN").split("-")[0],
          location: voiceCity.value,
          include_tts: true,
        }),
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);

      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const blocks = buffer.split("\n\n");
        buffer = blocks.pop() || "";

        for (const block of blocks) {
          let eventName = "message";
          let dataStr = "";
          for (const line of block.split("\n")) {
            if (line.startsWith("event:")) eventName = line.slice(6).trim();
            if (line.startsWith("data:")) dataStr += line.slice(5).trim();
          }
          if (!dataStr) continue;
          const payload = JSON.parse(dataStr);

          if (eventName === "moderation") {
            setStage("st-mod", payload.allowed ? "done" : "blocked", payload.label);
          } else if (eventName === "intent") {
            setStage("st-intent", "done", `${payload.intent} (${Math.round(payload.confidence * 100)}%)`);
          } else if (eventName === "context") {
            const g = (payload.glossary_hits || []).length;
            const r = (payload.rag_hits || []).length;
            const t = (payload.tool_outputs || []).length;
            setStage("st-context", "done", `G:${g} RAG:${r} API:${t}`);
          } else if (eventName === "token") {
            voiceAnswer.textContent += payload.text;
            setStage("st-llm", "active", "streaming...");
          } else if (eventName === "tts") {
            setStage("st-tts", "active", payload.mode);
          } else if (eventName === "done") {
            setStage("st-llm", "done", payload.answer_mode);
            voiceMeta.textContent =
              `Language: ${payload.language} · Latency: ${payload.latencies?.total_ms} ms` +
              (payload.warnings?.length ? ` · ${payload.warnings.join(" ; ")}` : "");
            speakText(payload.answer, payload.tts, voiceLang.value);
          }
        }
      }
    } catch (err) {
      voiceAnswer.textContent = "Error reaching backend: " + err.message;
      voiceMeta.textContent = "Make sure uvicorn is running at http://127.0.0.1:8000";
    }
  }

  // Browser Web Speech Recognition
  const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
  if (SR) {
    recognition = new SR();
    recognition.continuous = false;
    recognition.interimResults = true;
    recognition.onstart = () => {
      isListening = true;
      micBtn.textContent = "⏹ Listening...";
      waveform.classList.add("active");
      micStatus.textContent = `Listening in ${voiceLang.value}... speak now.`;
      setTranscript("", "Listening...", "warn");
      setStage("st-asr", "active", "listening...");
    };
    recognition.onresult = (event) => {
      let transcript = "";
      let isFinal = false;
      for (let i = event.resultIndex; i < event.results.length; i++) {
        transcript += event.results[i][0].transcript;
        if (event.results[i].isFinal) isFinal = true;
      }
      voiceInput.value = transcript;
      setTranscript(transcript, isFinal ? `Voice (${voiceLang.value})` : "Listening...", isFinal ? "ok" : "warn");
      if (isFinal) {
        micStatus.textContent = `Heard: "${transcript}"`;
        sendVoiceQuery(transcript, true);
      }
    };
    recognition.onerror = (e) => {
      micStatus.textContent = "Mic error: " + e.error;
    };
    recognition.onend = () => {
      isListening = false;
      micBtn.textContent = "🎤 Start Speaking";
      waveform.classList.remove("active");
    };
  } else {
    micBtn.disabled = true;
    micStatus.textContent = "Use Chrome/Edge for browser voice, or type your question below.";
  }

  micBtn.addEventListener("click", () => {
    stopAudio();
    if (!recognition) return;
    if (isListening) recognition.stop();
    else {
      recognition.lang = voiceLang.value;
      recognition.start();
    }
  });

  // Real audio recording for Bhashini ASR / local IndicWhisper
  recBtn.addEventListener("click", async () => {
    stopAudio();
    if (!navigator.mediaDevices?.getUserMedia) {
      micStatus.textContent = "Audio recording unavailable in this browser.";
      return;
    }
    if (isRecording && mediaRecorder) {
      mediaRecorder.stop();
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      recordedChunks = [];
      mediaRecorder = new MediaRecorder(stream);
      mediaRecorder.ondataavailable = (e) => {
        if (e.data?.size > 0) recordedChunks.push(e.data);
      };
      mediaRecorder.onstop = () => {
        isRecording = false;
        recBtn.textContent = "🎙 IndicWhisper Rec";
        waveform.classList.remove("active");
        stream.getTracks().forEach((tr) => tr.stop());
        const blob = new Blob(recordedChunks, { type: mediaRecorder.mimeType || "audio/webm" });
        const reader = new FileReader();
        reader.onloadend = async () => {
          const b64 = String(reader.result || "").split(",")[1] || "";
          resetStages();
          setStage("st-asr", "active", "transcribing...");
          micStatus.textContent = "Transcribing audio via backend ASR (Bhashini / IndicWhisper)...";
          try {
            const res = await fetch(`${API_BASE}/api/v1/query/voice`, {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({
                audio_base64: b64,
                audio_format: blob.type.includes("ogg") ? "ogg" : "webm",
                source_language: voiceLang.value.split("-")[0],
                location: voiceCity.value,
                include_tts: true,
                hint_text: voiceInput.value || null,
              }),
            });
            const payload = await res.json();
            voiceInput.value = payload.query || "";
            setTranscript(payload.query || "", `ASR: ${payload.asr_mode}`, "ok");
            setStage("st-asr", "done", `${payload.asr_mode} (${payload.language})`);
            setStage("st-mod", payload.moderation?.allowed ? "done" : "blocked", payload.moderation?.label || "");
            if (payload.intent) {
              setStage("st-intent", "done", `${payload.intent.intent} (${Math.round(payload.intent.confidence * 100)}%)`);
            }
            const g = (payload.glossary_hits || []).length;
            const r = (payload.rag_hits || []).length;
            const t = (payload.tool_outputs || []).length;
            setStage("st-context", "done", `G:${g} RAG:${r} API:${t}`);
            setStage("st-llm", "done", payload.answer_mode);
            voiceAnswer.textContent = payload.answer || "";
            voiceMeta.textContent = `Language: ${payload.language} · ASR: ${payload.asr_mode} · Latency: ${payload.latencies?.total_ms} ms` +
              (payload.warnings?.length ? ` · ${payload.warnings.join(" ; ")}` : "");
            speakText(payload.answer, payload.tts, voiceLang.value);
          } catch (err) {
            setStage("st-asr", "blocked", "error");
            micStatus.textContent = "ASR error: " + err.message;
          }
        };
        reader.readAsDataURL(blob);
      };
      isRecording = true;
      recBtn.textContent = "⏹ Stop & Transcribe";
      waveform.classList.add("active");
      micStatus.textContent = "Recording... click 'Stop & Transcribe' when finished.";
      mediaRecorder.start();
    } catch (err) {
      micStatus.textContent = "Mic permission error: " + err.message;
    }
  });

  voiceSendBtn.addEventListener("click", () => sendVoiceQuery(voiceInput.value, false));
  stopAudioBtn.addEventListener("click", stopAudio);
  voiceInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter") sendVoiceQuery(voiceInput.value, false);
  });

  // ---- Featured Campaigns Quick Actions ----
  document.querySelectorAll(".campaign-card").forEach((card) => {
    card.addEventListener("click", () => {
      const action = card.getAttribute("data-action");
      const val = card.getAttribute("data-value") || "";
      if (action === "search") {
        heroSearchInput.value = val;
        runSchemeSearch(val, "", "");
        document.getElementById("categories").scrollIntoView({ behavior: "smooth" });
      } else if (action === "ask") {
        voiceInput.value = val;
        document.getElementById("voice-agent").scrollIntoView({ behavior: "smooth" });
        sendVoiceQuery(val, false);
      } else if (action === "jump") {
        const target = document.querySelector(val);
        if (target) target.scrollIntoView({ behavior: "smooth" });
      }
    });
  });

  // ---- Live Scheme Analyziser ML Classifier ----
  const analyzerForm = document.getElementById("analyzerForm");
  const analyzerResult = document.getElementById("analyzerResult");
  const anName = document.getElementById("anName");
  const anDetails = document.getElementById("anDetails");
  const anBenefits = document.getElementById("anBenefits");
  const anEligibility = document.getElementById("anEligibility");
  const anTags = document.getElementById("anTags");
  const anLevel = document.getElementById("anLevel");
  const anDocs = document.getElementById("anDocs");

  function fillAnalyzerForm(obj) {
    anName.value = obj.scheme_name || "";
    anDetails.value = obj.details || "";
    anBenefits.value = obj.benefits || "";
    anEligibility.value = obj.eligibility || "";
    anTags.value = obj.tags || "";
    if (anDocs) anDocs.value = obj.documents || "";
    anLevel.value = (obj.level || "").toLowerCase() === "state" ? "State" : "Central";
  }

  document.getElementById("presetAgri").addEventListener("click", () => {
    fillAnalyzerForm({
      scheme_name: "PM Kisan Samman Nidhi",
      details: "Direct income support scheme providing financial assistance to small and marginal farmer families across India.",
      benefits: "Rs 6,000 per year in three installments of Rs 2,000 via DBT",
      eligibility: "Landholding farmer families",
      tags: "Farmers, Agriculture, Income Support",
      level: "Central",
    });
    runSchemeAnalyze();
  });

  document.getElementById("presetEdu").addEventListener("click", () => {
    fillAnalyzerForm({
      scheme_name: "Post Matric Scholarship for SC Students",
      details: "Financial assistance and tuition fee reimbursement for Scheduled Caste students pursuing higher education.",
      benefits: "Scholarship stipend of Rs 15,000 per year plus tuition fee",
      eligibility: "SC students with family income below Rs 2,50,000",
      tags: "Scholarship, Education, Students",
      level: "Central",
    });
    runSchemeAnalyze();
  });

  document.getElementById("presetPension").addEventListener("click", () => {
    fillAnalyzerForm({
      scheme_name: "Old Age Pension Scheme for Senior Citizens",
      details: "Monthly financial pension support for elderly citizens above 60 years from economically weaker households.",
      benefits: "Rs 1,000 monthly pension transferred directly to bank account",
      eligibility: "Age 60 years or above and income below poverty line",
      tags: "Pension, Senior Citizen, Social Welfare",
      level: "State",
    });
    runSchemeAnalyze();
  });

  async function runSchemeAnalyze() {
    analyzerResult.innerHTML = `<p class="muted">Checking scheme details &amp; required documents...</p>`;
    try {
      const res = await fetch(`${API_BASE}/api/v1/schemes/analyze`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          scheme_name: anName.value.trim(),
          details: anDetails.value.trim(),
          benefits: anBenefits.value.trim(),
          eligibility: anEligibility.value.trim(),
          documents: anDocs ? anDocs.value.trim() : "",
          tags: anTags.value.trim(),
          level: anLevel.value,
        }),
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const d = await res.json();
      const docs = Array.isArray(d.documents_needed) ? d.documents_needed : [];
      const officialUrl = d.official_url || `https://www.myscheme.gov.in/search?q=${encodeURIComponent(d.scheme_name)}`;

      const docItemsHtml = docs
        .map(
          (doc, idx) => `
          <li>
            <label data-doc-label="${idx}">
              <input type="checkbox" class="doc-check" data-doc-idx="${idx}" />
              <span>${esc(doc)}</span>
            </label>
          </li>`
        )
        .join("");

      const topRows = (d.top_predictions || [])
        .map(
          (p) => `
          <div class="prob-row">
            <div class="prob-label"><span>${esc(p.category)}</span><span>${(p.probability * 100).toFixed(1)}%</span></div>
            <div class="prob-bar"><div style="width:${Math.max(2, p.probability * 100)}%"></div></div>
          </div>`
        )
        .join("");
      const multiPills = (d.predicted_multilabel_categories || [])
        .map((c) => `<span class="mini-pill">${esc(c)}</span>`)
        .join("");

      const sourceNote = d.documents_source === "dataset"
        ? "Verified from scheme dataset"
        : "Recommended official documents";

      addSearchHistory({
        source: "Analyzed",
        title: d.matched_scheme_name || d.scheme_name,
        points: [
          `Category: ${d.predicted_primary_category} (${d.predicted_level} Govt).`,
          `Match confidence: ${d.confidence ? (d.confidence * 100).toFixed(1) + "%" : "—"}.`,
          `Documents needed: ${docs.length} items (${docs.slice(0, 3).join(", ")}${docs.length > 3 ? "..." : ""}).`,
          d.benefits_summary ? `Benefit: ${d.benefits_summary.slice(0, 100)}${d.benefits_summary.length > 100 ? "..." : ""}` : "Benefit: View full details on the official portal.",
          d.eligibility_summary ? `Eligibility: ${d.eligibility_summary.slice(0, 100)}${d.eligibility_summary.length > 100 ? "..." : ""}` : "Eligibility: Verify income/age/category criteria on the portal.",
          `How to apply: Tap Know More to visit the official portal or Ask AI to hear steps.`,
        ],
        url: officialUrl,
      });

      analyzerResult.innerHTML = `
        <div class="pill-row" style="margin-bottom:8px;">
          <span class="mini-pill ${d.predicted_level === "Central" ? "central" : "state"}">${esc(d.predicted_level)} Government</span>
          <span class="mini-pill">${esc(d.predicted_primary_category)}</span>
        </div>
        <h3 style="margin:0 0 4px;color:var(--navy);">${esc(d.matched_scheme_name || d.scheme_name)}</h3>
        <p class="muted" style="margin:0;font-size:0.86rem;">
          Match confidence: <strong>${d.confidence ? (d.confidence * 100).toFixed(1) + "%" : "—"}</strong>
          · ${docs.length} important documents listed
        </p>

        <div class="result-actions">
          <a class="btn btn-saffron btn-sm" href="${esc(officialUrl)}" target="_blank" rel="noopener noreferrer">🌐 Know More (Official Website) ↗</a>
          <button type="button" class="btn btn-navy btn-sm" id="toggleDocsBtn">📄 Documents Needed (${docs.length})</button>
          <button type="button" class="btn btn-outline btn-sm" id="toggleInfoBtn">✅ Eligibility &amp; Benefits</button>
          <a class="btn btn-outline btn-sm" href="#application-guide" id="jumpGuideBtn">📖 Application Guide ↓</a>
          <button type="button" class="btn btn-outline btn-sm" id="askVoiceSchemeBtn">🎤 Ask Voice Agent</button>
        </div>

        <div id="docsPanel" class="doc-panel">
          <div class="doc-panel-head">
            <div>
              <strong style="color:var(--navy);font-size:0.92rem;">📄 Documents Checklist</strong>
              <div class="muted" style="font-size:0.75rem;">${esc(sourceNote)} — tick off documents you have ready</div>
            </div>
            <span id="docCounter" class="badge-chip warn">0 / ${docs.length} ready</span>
          </div>
          <ul class="doc-checklist">${docItemsHtml}</ul>
        </div>

        <div id="infoPanel" class="info-panel hidden">
          <div><strong style="color:var(--navy);">🎁 Benefits:</strong> ${esc(d.benefits_summary || "Click 'Know More' above to view full official benefits.")}</div>
          <div><strong style="color:var(--navy);">👤 Eligibility:</strong> ${esc(d.eligibility_summary || "Click 'Know More' above to verify complete eligibility criteria.")}</div>
          <div><strong style="color:var(--navy);">📝 How to Apply:</strong> ${esc(d.application_summary || "Apply online through the official portal using the Know More button above.")}</div>
        </div>

        <details class="tech-details">
          <summary>Show Technical ML Details</summary>
          <div style="margin-top:10px;">
            <strong style="font-size:0.8rem;color:var(--muted);">Top Predicted Categories</strong>
            ${topRows}
            <div style="margin-top:10px;">
              <strong style="font-size:0.8rem;color:var(--muted);display:block;margin-bottom:5px;">Multi-Label Categories</strong>
              <div class="pill-row">${multiPills}</div>
            </div>
          </div>
        </details>
      `;

      // Interactive document cross-check counter
      const docChecks = Array.from(analyzerResult.querySelectorAll(".doc-check"));
      const docCounter = document.getElementById("docCounter");
      const updateCounter = () => {
        const checkedCount = docChecks.filter((cb) => cb.checked).length;
        docCounter.textContent = `${checkedCount} / ${docs.length} ready`;
        docCounter.className = "badge-chip " + (checkedCount === docs.length && docs.length > 0 ? "ok" : "warn");
      };
      docChecks.forEach((cb) => {
        cb.addEventListener("change", () => {
          const lbl = cb.closest("label");
          if (lbl) lbl.classList.toggle("checked", cb.checked);
          updateCounter();
        });
      });

      document.getElementById("toggleDocsBtn").addEventListener("click", () => {
        document.getElementById("docsPanel").classList.toggle("hidden");
      });
      document.getElementById("toggleInfoBtn").addEventListener("click", () => {
        document.getElementById("infoPanel").classList.toggle("hidden");
      });
      // Populate the dedicated Application Guide section for THIS exact scheme
      if (typeof window.updateApplicationGuide === "function") {
        window.updateApplicationGuide(d);
      }

      document.getElementById("askVoiceSchemeBtn").addEventListener("click", () => {
        const targetName = d.matched_scheme_name || d.scheme_name;
        voiceInput.value = `Explain ${targetName}: eligibility, benefits, and documents required`;
        document.getElementById("voice-agent").scrollIntoView({ behavior: "smooth" });
        sendVoiceQuery(voiceInput.value, false);
      });
    } catch (err) {
      analyzerResult.innerHTML = `<p style="color:#b91c1c;">Could not analyze scheme: ${esc(err.message)}</p>`;
    }
  }

  analyzerForm.addEventListener("submit", (e) => {
    e.preventDefault();
    runSchemeAnalyze();
  });

  // ---- Insights Tabs (Overview, Error Analysis, AI4Bharat Registry) ----
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-pane").forEach((p) => p.classList.add("hidden"));
      btn.classList.add("active");
      const target = document.getElementById("tab-" + btn.getAttribute("data-tab"));
      if (target) target.classList.remove("hidden");
    });
  });

  async function loadInsights() {
    try {
      const ovRes = await fetch(`${API_BASE}/api/overview`);
      const ov = await ovRes.json();

      // Update live stats strip from actual trained metadata
      const cleanedRows = ov.quality_report?.after_cleaning?.rows;
      const testAcc = ov.evaluation_metrics?.accuracy;
      const statSchemes = document.getElementById("statSchemes");
      const statAcc = document.getElementById("statAcc");
      if (cleanedRows && statSchemes) statSchemes.textContent = Number(cleanedRows).toLocaleString();
      if (testAcc && statAcc) statAcc.textContent = `${(testAcc * 100).toFixed(1)}%`;
    } catch {
      // keep default stats if backend is offline
    }
  }

  // Subscribe form (graceful local confirmation)
  document.getElementById("subForm").addEventListener("submit", (e) => {
    e.preventDefault();
    document.getElementById("subMsg").textContent = "Subscribed! You'll receive updates on new schemes.";
    e.target.reset();
  });

  // ---- Dynamic Application Guide (driven by Live Scheme Analyziser) ----
  const guideHeading = document.getElementById("guideHeading");
  const guideSubtext = document.getElementById("guideSubtext");
  const guideGoAnalyzeBtn = document.getElementById("guideGoAnalyzeBtn");
  const guideExploreBtn = document.getElementById("guideExploreBtn");
  const guideOfficialBtn = document.getElementById("guideOfficialBtn");
  const guideAskAiBtn = document.getElementById("guideAskAiBtn");
  const guideStepsPanel = document.getElementById("guideStepsPanel");
  const guideStepsMeta = document.getElementById("guideStepsMeta");
  const guideStepsGrid = document.getElementById("guideStepsGrid");
  let activeGuideSchemeName = "";

  function parseApplicationSteps(rawText, schemeName, category, docs) {
    const cleaned = String(rawText || "").replace(/\s+/g, " ").trim();
    if (cleaned.length >= 40) {
      // Split numbered steps ("Step 1:", "1.", "1)") or sentence chunks
      let chunks = cleaned
        .split(/(?:step\s*\d+[\s:.)\-]+|(?<=\s)\d+[\.)]\s+|;\s+)/i)
        .map((s) => s.replace(/^[ .:-]+|[ .:-]+$/g, ""))
        .filter((s) => s.length >= 12);
      if (chunks.length < 3) {
        chunks = cleaned
          .split(/\.\s+/)
          .map((s) => s.trim())
          .filter((s) => s.length >= 12);
      }
      if (chunks.length >= 2) {
        return chunks.slice(0, 5).map((text, idx) => ({
          title: `Step ${idx + 1}`,
          desc: text.slice(0, 150) + (text.length > 150 ? "..." : ""),
        }));
      }
    }
    const catL = String(category || "").toLowerCase();
    const docPreview = (docs || []).slice(0, 3).join(", ") || "Aadhaar, bank passbook, income proof";
    if (catL.includes("education")) {
      return [
        { title: "Portal Registration", desc: `Register (OTR) on NSP or your state scholarship portal for ${schemeName}.` },
        { title: "Academic Details", desc: "Enter institution, course, previous marksheet, and fee details." },
        { title: "Upload Documents", desc: `Attach required proofs: ${docPreview}.` },
        { title: "Aadhaar e-KYC", desc: "Complete Aadhaar OTP verification and bank DBT seeding." },
        { title: "Institute Verification", desc: "Submit the printed form to your school/college for approval." },
      ];
    }
    if (catL.includes("agriculture")) {
      return [
        { title: "Open Official Portal", desc: `Visit the official agriculture portal or nearest CSC center for ${schemeName}.` },
        { title: "Farmer Verification", desc: "Enter Aadhaar number, mobile OTP, and land/khatauni details." },
        { title: "Prepare Documents", desc: `Keep ready: ${docPreview}.` },
        { title: "Bank DBT Check", desc: "Confirm your bank account is Aadhaar-seeded for direct transfers." },
        { title: "Submit & Track", desc: "Note your registration ID to track installment/approval status online." },
      ];
    }
    return [
      { title: "Visit Official Portal", desc: `Open the official portal for ${schemeName} using the button above.` },
      { title: "Check Eligibility", desc: "Verify age, income, residence, and category criteria for this scheme." },
      { title: "Gather Documents", desc: `Prepare all required proofs: ${docPreview}.` },
      { title: "Fill & Verify Form", desc: "Complete the application form and verify via Aadhaar/mobile OTP." },
      { title: "Submit & Track", desc: "Save your acknowledgment slip and track approval status online." },
    ];
  }

  window.updateApplicationGuide = (d) => {
    const schemeName = d.matched_scheme_name || d.scheme_name;
    activeGuideSchemeName = schemeName;
    const officialUrl = d.official_url || `https://www.myscheme.gov.in/search?q=${encodeURIComponent(schemeName)}`;
    const steps = parseApplicationSteps(
      d.application_summary,
      schemeName,
      d.predicted_primary_category,
      d.documents_needed
    );

    if (guideHeading) guideHeading.textContent = `Application Guide: ${schemeName}`;
    if (guideSubtext) {
      guideSubtext.textContent = `Tailored ${steps.length}-step procedure for ${d.predicted_primary_category} (${d.predicted_level} Government).`;
    }
    if (guideGoAnalyzeBtn) guideGoAnalyzeBtn.classList.add("hidden");
    if (guideExploreBtn) {
      guideExploreBtn.classList.remove("hidden");
      guideExploreBtn.textContent = "Hide Steps ↑";
    }
    if (guideOfficialBtn) {
      guideOfficialBtn.href = officialUrl;
      guideOfficialBtn.classList.remove("hidden");
    }
    if (guideAskAiBtn) guideAskAiBtn.classList.remove("hidden");

    if (guideStepsMeta) {
      guideStepsMeta.innerHTML = `<div class="pill-row">
        <span class="mini-pill ${d.predicted_level === "Central" ? "central" : "state"}">${esc(d.predicted_level)} Government</span>
        <span class="mini-pill">${esc(d.predicted_primary_category)}</span>
        <span class="badge-chip ok">Synced with Live Scheme Analyziser</span>
      </div>`;
    }
    if (guideStepsGrid) {
      guideStepsGrid.innerHTML = steps
        .map(
          (st, i) => `
          <div class="guide-step">
            <span>${i + 1}</span>
            <b>${esc(st.title)}</b>
            <p>${esc(st.desc)}</p>
          </div>`
        )
        .join("");
    }
    if (guideStepsPanel) guideStepsPanel.classList.remove("hidden");
  };

  if (guideExploreBtn && guideStepsPanel) {
    guideExploreBtn.addEventListener("click", () => {
      guideStepsPanel.classList.toggle("hidden");
      guideExploreBtn.textContent = guideStepsPanel.classList.contains("hidden") ? "Show Steps ↓" : "Hide Steps ↑";
    });
  }

  if (guideAskAiBtn) {
    guideAskAiBtn.addEventListener("click", () => {
      const target = activeGuideSchemeName || "this Indian government scheme";
      const q = `Give the exact step-by-step application procedure for ${target}, including which portal to visit and documents needed.`;
      voiceInput.value = q;
      document.getElementById("voice-agent").scrollIntoView({ behavior: "smooth" });
      sendVoiceQuery(q, false);
    });
  }

  // ---- Navbar Scroll-Spy (highlights active feature section) ----
  const navLinks = Array.from(document.querySelectorAll("#mainNav a[data-section]"));
  const trackedSections = navLinks
    .map((a) => document.getElementById(a.dataset.section))
    .filter(Boolean);

  function updateActiveNav() {
    let activeId = "home";
    const offset = window.scrollY + 140;
    for (const sec of trackedSections) {
      if (sec.offsetTop <= offset) activeId = sec.id;
    }
    navLinks.forEach((a) => a.classList.toggle("active", a.dataset.section === activeId));
  }

  navLinks.forEach((a) => {
    a.addEventListener("click", () => {
      navLinks.forEach((x) => x.classList.remove("active"));
      a.classList.add("active");
    });
  });

  window.addEventListener("scroll", updateActiveNav, { passive: true });
  updateActiveNav();

  // Boot
  loadHealth();
  loadInsights();
  renderHistory();
})();
