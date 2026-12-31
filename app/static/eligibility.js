/* SchemeSense — 4-Step Rule-Based Government Scheme Eligibility Checker */
(() => {
  const API_BASE = window.location.protocol === "file:" ? "http://127.0.0.1:8000" : "";
  const form = document.getElementById("eligForm");
  if (!form) return;

  const panes = Array.from(form.querySelectorAll(".elig-pane"));
  const steps = Array.from(document.querySelectorAll("#eligStepper .elig-step"));
  const prevBtn = document.getElementById("eligPrevBtn");
  const nextBtn = document.getElementById("eligNextBtn");
  const submitBtn = document.getElementById("eligSubmitBtn");
  const resetBtn = document.getElementById("eligResetBtn");
  const editBtn = document.getElementById("eligEditBtn");
  const newBtn = document.getElementById("eligNewBtn");
  const pdfBtn = document.getElementById("eligPdfBtn");
  const findAllShortcut = document.getElementById("eligFindAllShortcut");
  const errBox = document.getElementById("eligErrorMsg");
  const reviewGrid = document.getElementById("eligReviewGrid");
  const resultsWrap = document.getElementById("eligResults");
  const kpisWrap = document.getElementById("eligKpis");
  const cardsGrid = document.getElementById("eligCardsGrid");
  const filterTabs = Array.from(document.querySelectorAll("#eligFilterTabs .tab-btn"));

  let currentStep = 1;
  let lastResults = [];
  let activeFilter = "all";

  function esc(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function parseBool(id) {
    const val = document.getElementById(id)?.value;
    if (val === "true") return true;
    if (val === "false") return false;
    return null;
  }

  function getProfile() {
    const ageRaw = document.getElementById("elAge").value.trim();
    const incRaw = document.getElementById("elIncome").value.trim();
    return {
      full_name: document.getElementById("elName").value.trim(),
      age: ageRaw === "" ? null : Number(ageRaw),
      gender: document.getElementById("elGender").value || "any",
      state: document.getElementById("elState").value || "All India",
      district: document.getElementById("elDistrict").value.trim(),
      annual_income: incRaw === "" ? null : Number(incRaw),
      occupation: document.getElementById("elOccupation").value,
      employment_status: document.getElementById("elEmployment").value,
      is_bpl: parseBool("elBpl"),
      social_category: document.getElementById("elCategory").value,
      is_farmer: parseBool("elFarmer"),
      owns_agricultural_land: parseBool("elLand"),
      is_student: parseBool("elStudent"),
      is_woman_entrepreneur: parseBool("elWomanEnt"),
      has_disability_certificate: parseBool("elDisability"),
      has_aadhaar_bank_link: parseBool("elAadhaarBank"),
      consent_to_save: Boolean(document.getElementById("elConsent").checked),
    };
  }

  function showError(msg) {
    if (!msg) {
      errBox.classList.add("hidden");
      errBox.textContent = "";
      return;
    }
    errBox.textContent = msg;
    errBox.classList.remove("hidden");
  }

  function autoHighlightConditional() {
    const occ = (document.getElementById("elOccupation").value || "").toLowerCase();
    const gender = (document.getElementById("elGender").value || "").toLowerCase();
    if (occ.includes("farmer") && document.getElementById("elFarmer").value === "") {
      document.getElementById("elFarmer").value = "true";
    }
    if (occ.includes("student") && document.getElementById("elStudent").value === "") {
      document.getElementById("elStudent").value = "true";
    }
    const womanCard = document.querySelector('[data-cond="woman"]');
    if (womanCard) womanCard.style.opacity = gender === "male" ? "0.55" : "1";
  }

  function validateStep(step) {
    showError("");
    if (step === 1) {
      if (!document.getElementById("elName").value.trim()) {
        showError("Please enter your full name.");
        return false;
      }
      const age = document.getElementById("elAge").value.trim();
      if (age === "" || Number(age) < 0 || Number(age) > 120) {
        showError("Please enter a valid age between 0 and 120.");
        return false;
      }
      if (!document.getElementById("elGender").value) {
        showError("Please select your gender.");
        return false;
      }
    }
    if (step === 2) {
      const inc = document.getElementById("elIncome").value.trim();
      if (inc === "" || Number(inc) < 0) {
        showError("Please enter a valid annual family income.");
        return false;
      }
      if (!document.getElementById("elOccupation").value) {
        showError("Please select your occupation.");
        return false;
      }
    }
    return true;
  }

  function fmtBool(v) {
    if (v === true) return "Yes";
    if (v === false) return "No";
    return "Not specified";
  }

  function renderReview() {
    const p = getProfile();
    const rows = [
      ["Full Name", p.full_name || "—"],
      ["Age", p.age !== null ? `${p.age} years` : "—"],
      ["Gender", p.gender || "—"],
      ["State / District", [p.state, p.district].filter(Boolean).join(", ") || "—"],
      ["Annual Family Income", p.annual_income !== null ? `Rs ${p.annual_income.toLocaleString()}` : "—"],
      ["Occupation", p.occupation || "—"],
      ["BPL Card Holder", fmtBool(p.is_bpl)],
      ["Social Category", p.social_category || "Not specified"],
      ["Farmer", fmtBool(p.is_farmer)],
      ["Agricultural Land", fmtBool(p.owns_agricultural_land)],
      ["Currently Studying", fmtBool(p.is_student)],
      ["Woman Entrepreneur", fmtBool(p.is_woman_entrepreneur)],
      ["Disability Cert (UDID)", fmtBool(p.has_disability_certificate)],
      ["Aadhaar-linked Bank", fmtBool(p.has_aadhaar_bank_link)],
    ];
    reviewGrid.innerHTML = rows
      .map(([k, v]) => `<div class="elig-review-item"><small>${esc(k)}</small><strong>${esc(v)}</strong></div>`)
      .join("");
  }

  function goToStep(step) {
    currentStep = Math.max(1, Math.min(4, step));
    panes.forEach((p) => p.classList.toggle("hidden", Number(p.dataset.pane) !== currentStep));
    steps.forEach((s) => {
      const n = Number(s.dataset.step);
      s.classList.toggle("active", n === currentStep);
      s.classList.toggle("done", n < currentStep);
    });
    prevBtn.disabled = currentStep === 1;
    nextBtn.classList.toggle("hidden", currentStep === 4);
    submitBtn.classList.toggle("hidden", currentStep !== 4);
    if (currentStep === 3) autoHighlightConditional();
    if (currentStep === 4) renderReview();
    showError("");
  }

  steps.forEach((s) => {
    s.addEventListener("click", () => {
      const target = Number(s.dataset.step);
      if (target > currentStep && !validateStep(currentStep)) return;
      goToStep(target);
    });
  });

  prevBtn.addEventListener("click", () => goToStep(currentStep - 1));
  nextBtn.addEventListener("click", () => {
    if (!validateStep(currentStep)) return;
    goToStep(currentStep + 1);
  });
  if (editBtn) editBtn.addEventListener("click", () => goToStep(1));
  if (findAllShortcut) findAllShortcut.addEventListener("click", () => goToStep(1));

  function resetAll() {
    form.reset();
    lastResults = [];
    resultsWrap.classList.add("hidden");
    goToStep(1);
  }
  if (resetBtn) resetBtn.addEventListener("click", resetAll);
  if (newBtn) newBtn.addEventListener("click", resetAll);
  if (pdfBtn) pdfBtn.addEventListener("click", () => window.print());

  function statusLabel(st) {
    if (st === "eligible") return "Eligible";
    if (st === "potentially_eligible") return "Potentially Eligible";
    return "Not Eligible";
  }

  function renderResults() {
    const filtered = activeFilter === "all"
      ? lastResults
      : lastResults.filter((r) => r.status === activeFilter);

    if (!filtered.length) {
      cardsGrid.innerHTML = `<p class="muted">No schemes match the selected status filter.</p>`;
      return;
    }

    cardsGrid.innerHTML = filtered
      .map((r) => {
        const matchHtml = (r.matching_criteria || [])
          .map((c) => `<li class="ok"><b>${esc(c.label)}:</b> ${esc(c.actual)}</li>`)
          .join("");
        const unmatchHtml = (r.unmatched_criteria || [])
          .map((c) => `<li class="bad"><b>${esc(c.label)}:</b> ${esc(c.actual)} (needed: ${esc(c.expected)})</li>`)
          .join("");
        const verHtml = (r.verification_items || [])
          .slice(0, 2)
          .map((c) => `<li class="warn">${esc(c.expected)}</li>`)
          .join("");
        const docsPreview = (r.required_documents || []).slice(0, 4).join(", ");
        return `
          <div class="elig-result-card ${esc(r.status)}" data-scheme-card="${esc(r.scheme_id)}">
            <div class="pill-row" style="justify-content:space-between;align-items:center;">
              <span class="elig-status-pill ${esc(r.status)}">${esc(statusLabel(r.status))}</span>
              <span class="mini-pill">${esc(r.level)} · ${r.relevance_score}% match</span>
            </div>
            <h4>${esc(r.scheme_name)}</h4>
            <div class="elig-dept">${esc(r.department)} · ${esc(r.category)}</div>
            <ul class="elig-crit-list">
              ${matchHtml}
              ${unmatchHtml}
              ${verHtml}
            </ul>
            <div style="font-size:0.8rem;color:#334155;"><b>Benefits:</b> ${esc((r.benefits || [])[0] || "See official portal.")}</div>
            <div style="font-size:0.78rem;color:#475569;"><b>Documents:</b> ${esc(docsPreview)}</div>
            <div class="pill-row" style="margin-top:auto;padding-top:6px;">
              <a href="${esc(r.official_url)}" target="_blank" rel="noopener noreferrer" class="btn btn-saffron btn-sm">View Scheme Details ↗</a>
              <button type="button" class="btn btn-outline btn-sm" data-explain-id="${esc(r.scheme_id)}">🤖 AI Explain</button>
              <button type="button" class="btn btn-outline btn-sm" data-share-name="${esc(r.scheme_name)}" data-share-url="${esc(r.official_url)}">Share</button>
            </div>
            <div class="elig-explain-box hidden" id="explain-${esc(r.scheme_id)}"></div>
          </div>`;
      })
      .join("");

    // Wire AI Explain buttons (strictly explains the rule-based result)
    cardsGrid.querySelectorAll("[data-explain-id]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const sid = btn.getAttribute("data-explain-id");
        const rec = lastResults.find((x) => x.scheme_id === sid);
        const box = document.getElementById(`explain-${sid}`);
        if (!rec || !box) return;
        box.classList.remove("hidden");
        box.textContent = "Generating simple explanation...";
        const lang = (document.getElementById("navLang")?.value || "en-IN").split("-")[0];
        try {
          const res = await fetch(`${API_BASE}/api/v1/eligibility/explain`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              scheme_id: rec.scheme_id,
              status: rec.status,
              matching_criteria: (rec.matching_criteria || []).map((c) => `${c.label}: ${c.actual}`),
              unmatched_criteria: (rec.unmatched_criteria || []).map((c) => `${c.label}: ${c.actual} (needed ${c.expected})`),
              verification_items: (rec.verification_items || []).map((c) => c.expected),
              required_documents: rec.required_documents || [],
              language: lang,
            }),
          });
          const data = await res.json();
          box.textContent = data.explanation || "Unable to generate explanation right now.";
        } catch (err) {
          box.textContent = "Could not load explanation: " + err.message;
        }
      });
    });

    // Wire Share buttons
    cardsGrid.querySelectorAll("[data-share-url]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const text = `${btn.getAttribute("data-share-name")} — ${btn.getAttribute("data-share-url")}`;
        try {
          if (navigator.share) await navigator.share({ title: "SchemeSense", text });
          else if (navigator.clipboard) {
            await navigator.clipboard.writeText(text);
            btn.textContent = "Copied!";
            setTimeout(() => { btn.textContent = "Share"; }, 1500);
          }
        } catch {}
      });
    });
  }

  filterTabs.forEach((tab) => {
    tab.addEventListener("click", () => {
      filterTabs.forEach((t) => t.classList.remove("active"));
      tab.classList.add("active");
      activeFilter = tab.getAttribute("data-efilter") || "all";
      renderResults();
    });
  });

  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    if (!validateStep(1) || !validateStep(2)) return;
    showError("");
    submitBtn.disabled = true;
    submitBtn.textContent = "Checking schemes...";
    try {
      const res = await fetch(`${API_BASE}/api/v1/eligibility/match`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        credentials: "same-origin",
        body: JSON.stringify(getProfile()),
      });
      if (res.status === 401) {
        const errData = await res.json().catch(() => ({}));
        const msg = errData.detail || "Please log in to save your eligibility assessment.";
        showError(msg);
        if (window.SchemeSenseAuth?.openModal) {
          window.SchemeSenseAuth.openModal("login", msg);
        }
        return;
      }
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      lastResults = data.results || [];
      const c = data.counts || { total_checked: 0, eligible: 0, potentially_eligible: 0, not_eligible: 0 };
      kpisWrap.innerHTML = `
        <div class="elig-kpi"><div class="num">${c.total_checked}</div><div class="lbl">Total Schemes Checked</div></div>
        <div class="elig-kpi ok"><div class="num">${c.eligible}</div><div class="lbl">Eligible Schemes</div></div>
        <div class="elig-kpi warn"><div class="num">${c.potentially_eligible}</div><div class="lbl">Potentially Eligible</div></div>
        <div class="elig-kpi no"><div class="num">${c.not_eligible}</div><div class="lbl">Not Eligible</div></div>
      `;
      activeFilter = "all";
      filterTabs.forEach((t) => t.classList.toggle("active", t.dataset.efilter === "all"));
      renderResults();
      resultsWrap.classList.remove("hidden");
      resultsWrap.scrollIntoView({ behavior: "smooth", block: "start" });
    } catch (err) {
      showError("Could not evaluate eligibility: " + err.message);
    } finally {
      submitBtn.disabled = false;
      submitBtn.textContent = "⚡ Find All Schemes For Me";
    }
  });
})();
