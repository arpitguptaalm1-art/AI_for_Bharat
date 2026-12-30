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
  } catch {}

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
        return;
      }

      searchResultsGrid.innerHTML = data.items
        .map(
          (item) => `
          <div class="scheme-item">
            <div class="pill-row">
              <span class="mini-pill ${item.level.toLowerCase() === "central" ? "central" : "state"}">${esc(item.level || "Scheme")}</span>
              <span class="mini-pill">${esc(item.primary_category)}</span>
            </div>
            <h4>${esc(item.scheme_name)}</h4>
            <p>${esc(item.details)}${item.details.length >= 258 ? "..." : ""}</p>
            <div style="margin-top:auto;display:flex;gap:8px;flex-wrap:wrap;">
              <button type="button" class="btn btn-outline btn-sm" data-explain="${esc(item.scheme_name)}">Ask AI →</button>
              <button type="button" class="btn btn-saffron btn-sm" data-classify='${esc(JSON.stringify({
                scheme_name: item.scheme_name,
                details: item.details,
                benefits: item.benefits,
                eligibility: item.eligibility,
                tags: item.tags,
                level: item.level,
              }))}'>ML Classify</button>
            </div>
          </div>`
        )
        .join("");

      searchResultsGrid.querySelectorAll("[data-explain]").forEach((btn) => {
        btn.addEventListener("click", () => {
          const name = btn.getAttribute("data-explain");
          voiceInput.value = `Explain ${name} eligibility, benefits, and how to apply`;
          document.getElementById("voice-agent").scrollIntoView({ behavior: "smooth" });
          sendVoiceQuery(voiceInput.value, false);
        });
      });

      searchResultsGrid.querySelectorAll("[data-classify]").forEach((btn) => {
        btn.addEventListener("click", () => {
          const obj = JSON.parse(btn.getAttribute("data-classify"));
          fillAnalyzerForm(obj);
          document.getElementById("analyzer").scrollIntoView({ behavior: "smooth" });
          runSchemeAnalyze();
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

  function stopAudio() {
    if (activeAudio) {
      activeAudio.pause();
      activeAudio = null;
    }
    if ("speechSynthesis" in window) {
      window.speechSynthesis.cancel();
    }
  }

  function speakText(text, ttsPayload, langCode) {
    if (!autoSpeak.checked || !text) return;
    stopAudio();
    if (ttsPayload && ttsPayload.audio_base64) {
      const mime = ttsPayload.mime_type || "audio/wav";
      activeAudio = new Audio(`data:${mime};base64,${ttsPayload.audio_base64}`);
      activeAudio.play().catch(() => {});
      setStage("st-tts", "done", "Bhashini audio");
      return;
    }
    if ("speechSynthesis" in window) {
      const u = new SpeechSynthesisUtterance(text);
      u.lang = langCode || voiceLang.value || "en-IN";
      window.speechSynthesis.speak(u);
      setStage("st-tts", "done", "Browser TTS");
    } else {
      setStage("st-tts", "active", "unavailable");
    }
  }

  async function sendVoiceQuery(text, fromVoice = false) {
    const cleaned = (text || "").trim();
    if (!cleaned) return;
    resetStages();
    setStage("st-asr", "done", fromVoice ? `voice (${voiceLang.value})` : "text input");
    voiceAnswer.textContent = "";
    voiceMeta.textContent = "Processing pipeline...";

    try {
      const res = await fetch(`${API_BASE}/api/v1/query/stream`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          query: cleaned,
          language: fromVoice ? voiceLang.value.split("-")[0] : null,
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

  function fillAnalyzerForm(obj) {
    anName.value = obj.scheme_name || "";
    anDetails.value = obj.details || "";
    anBenefits.value = obj.benefits || "";
    anEligibility.value = obj.eligibility || "";
    anTags.value = obj.tags || "";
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
    analyzerResult.innerHTML = `<p class="muted">Running 3 ML pipelines...</p>`;
    try {
      const res = await fetch(`${API_BASE}/api/v1/schemes/analyze`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          scheme_name: anName.value.trim(),
          details: anDetails.value.trim(),
          benefits: anBenefits.value.trim(),
          eligibility: anEligibility.value.trim(),
          tags: anTags.value.trim(),
          level: anLevel.value,
        }),
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const d = await res.json();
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
      const sigPills = Object.entries(d.signals || {})
        .filter(([, v]) => v === true || (typeof v === "number" && v > 0))
        .map(([k, v]) => `<span class="badge-chip ok">${esc(k.replaceAll("_", " "))}: ${v === true ? "Yes" : v}</span>`)
        .join("");

      analyzerResult.innerHTML = `
        <div class="pill-row" style="margin-bottom:8px;">
          <span class="mini-pill ${d.predicted_level === "Central" ? "central" : "state"}">${esc(d.predicted_level)} (${(Math.max(d.central_probability, d.state_probability) * 100).toFixed(1)}%)</span>
          <span class="badge-chip ok">Confidence: ${d.confidence ? (d.confidence * 100).toFixed(1) + "%" : "—"}</span>
        </div>
        <h3 style="margin:0 0 10px;color:var(--navy);">${esc(d.predicted_primary_category)}</h3>
        <strong style="font-size:0.82rem;color:var(--muted);">Top Predicted Categories</strong>
        ${topRows}
        <div style="margin-top:12px;">
          <strong style="font-size:0.82rem;color:var(--muted);display:block;margin-bottom:6px;">Multi-Label Categories</strong>
          <div class="pill-row">${multiPills}</div>
        </div>
        <div style="margin-top:12px;">
          <strong style="font-size:0.82rem;color:var(--muted);display:block;margin-bottom:6px;">Extracted Signals</strong>
          <div class="pill-row">${sigPills}</div>
        </div>
      `;
    } catch (err) {
      analyzerResult.innerHTML = `<p style="color:#b91c1c;">Prediction error: ${esc(err.message)}</p>`;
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

  // Boot
  loadHealth();
  loadInsights();
})();
