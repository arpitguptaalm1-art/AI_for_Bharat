const PRESETS = {
  scholarship: {
    scheme_name: "Post Matric Scholarship for SC Students",
    details:
      "Central sector scheme by the Ministry of Social Justice and Empowerment, Government of India providing financial assistance and tuition fee reimbursement to Scheduled Caste students studying in college and higher education.",
    benefits: "Scholarship stipend of Rs 15,000 per year plus full tuition fee.",
    eligibility: "Student must belong to SC category with family annual income below Rs 2,50,000.",
    tags: "Scholarship, Education, Students, Financial Assistance",
    level: "Central",
  },
  health: {
    scheme_name: "Ayushman Bharat Pradhan Mantri Jan Arogya Yojana",
    details:
      "Launched by the Ministry of Health and Family Welfare, Government of India, providing free secondary and tertiary hospitalization health insurance coverage to poor and vulnerable families.",
    benefits: "Health insurance cover of Rs 5,00,000 per family per year for cashless medical treatment.",
    eligibility: "Economically vulnerable families listed in SECC database.",
    tags: "Health, Insurance, Medical, Hospital, Treatment",
    level: "Central",
  },
  farmer: {
    scheme_name: "Mukhyamantri Kisan Sahayata Yojana",
    details:
      "State government scheme for farmers providing crop loss compensation and direct income support during drought, flood, or natural calamities in agriculture.",
    benefits: "Financial grant of Rs 20,000 per hectare for affected crops.",
    eligibility: "Small and marginal farmers residing in the state with registered agricultural land.",
    tags: "Farmer, Agriculture, Crop, Subsidy, Relief",
    level: "State",
  },
  women: {
    scheme_name: "Women Entrepreneur Micro Loan Subsidy Scheme",
    details:
      "State scheme empowering women self-help groups to start small businesses, MSME units, and self-employment ventures through subsidized bank loans and margin money.",
    benefits: "Collateral-free loan up to Rs 10,00,000 with 25% margin money subsidy.",
    eligibility: "Women aged 18 to 55 years starting a new micro or small enterprise.",
    tags: "Women, Entrepreneurship, Loan, MSME, Business, Subsidy",
    level: "State",
  },
};

let OVERVIEW_DATA = null;
let HISTORY = [];

const $ = (id) => document.getElementById(id);

function escapeHtml(text) {
  return String(text ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function setLevel(level) {
  $("level").value = level;
  document.querySelectorAll(".seg-btn").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.level === level);
  });
}

function fillPreset(key) {
  const p = PRESETS[key];
  if (!p) return;
  $("scheme_name").value = p.scheme_name;
  $("details").value = p.details;
  $("benefits").value = p.benefits;
  $("eligibility").value = p.eligibility;
  $("tags").value = p.tags;
  $("application").value = "";
  $("documents").value = "";
  setLevel(p.level);
}

function renderPrediction(data) {
  $("emptyState").classList.add("hidden");
  $("resultContent").classList.remove("hidden");

  $("resPrimary").textContent = data.predicted_primary_category;
  const confPct = data.confidence != null ? `${(data.confidence * 100).toFixed(1)}%` : "N/A";
  $("resConfidence").textContent = confPct;

  $("resMultilabel").innerHTML = data.predicted_multilabel_categories
    .map((c) => `<span class="chip">${escapeHtml(c)}</span>`)
    .join("");

  $("resProbBars").innerHTML = data.top_predictions
    .map((item) => {
      const pct = Math.max(1, item.probability * 100);
      return `
        <div class="prob-row">
          <div class="prob-meta">
            <span>${escapeHtml(item.category)}</span>
            <strong>${(item.probability * 100).toFixed(1)}%</strong>
          </div>
          <div class="prob-track">
            <div class="prob-fill" style="width:${pct.toFixed(1)}%"></div>
          </div>
        </div>`;
    })
    .join("");

  const isCentral = data.predicted_level === "Central";
  const pill = $("resLevelPill");
  pill.textContent = data.predicted_level;
  pill.classList.toggle("central", isCentral);
  $("resLevelFill").style.width = `${(data.central_probability * 100).toFixed(1)}%`;
  $("resStateProb").textContent = `${(data.state_probability * 100).toFixed(1)}%`;
  $("resCentralProb").textContent = `${(data.central_probability * 100).toFixed(1)}%`;

  const s = data.signals;
  const signalChips = [
    ["Monetary (₹/Rs)", s.has_monetary_amount],
    ["Percentage Benefit (%)", s.has_percentage_benefit],
    ["Online Apply", s.mentions_online_apply],
    ["Scholarship", s.mentions_scholarship],
    ["Pension", s.mentions_pension],
    ["Subsidy / Loan", s.mentions_subsidy_loan],
  ];
  $("resSignals").innerHTML =
    signalChips
      .map(
        ([label, on]) =>
          `<span class="chip signal ${on ? "on" : ""}">${on ? "✓ " : ""}${label}</span>`
      )
      .join("") +
    `<span class="chip signal">${s.total_word_count} words</span>` +
    `<span class="chip signal">${s.tag_count} tags</span>`;
}

function renderHistory() {
  const card = $("historyCard");
  if (!HISTORY.length) {
    card.classList.add("hidden");
    return;
  }
  card.classList.remove("hidden");
  $("historyList").innerHTML = HISTORY.map(
    (item) => `
      <div class="history-item">
        <div>
          <strong>${escapeHtml(item.scheme_name)}</strong>
          <span>${escapeHtml(item.predicted_primary_category)} • ${escapeHtml(item.predicted_level)}</span>
        </div>
        <span class="chip">${item.confidence != null ? (item.confidence * 100).toFixed(1) + "%" : "—"}</span>
      </div>`
  ).join("");
}

async function handlePredict(e) {
  e.preventDefault();
  const btn = $("submitBtn");
  btn.disabled = true;
  btn.textContent = "Classifying…";
  try {
    const payload = {
      scheme_name: $("scheme_name").value,
      details: $("details").value,
      benefits: $("benefits").value,
      eligibility: $("eligibility").value,
      application: $("application").value,
      documents: $("documents").value,
      tags: $("tags").value,
      level: $("level").value,
    };
    const res = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!res.ok) {
      const err = await res.json();
      throw new Error(err.detail || "Prediction failed");
    }
    const data = await res.json();
    renderPrediction(data);
    HISTORY.unshift(data);
    HISTORY = HISTORY.slice(0, 5);
    renderHistory();
  } catch (err) {
    alert(`Error: ${err.message}`);
  } finally {
    btn.disabled = false;
    btn.textContent = "Classify Scheme";
  }
}

function renderOverview(data) {
  OVERVIEW_DATA = data;
  const ev = data.evaluation_metrics;
  const ml = ev.multilabel_metrics;
  const lv = ev.level_classifier_metrics;
  const cleanRows = data.quality_report.after_cleaning.rows;

  $("kpiGrid").innerHTML = [
    ["Primary Test Accuracy", `${(ev.accuracy * 100).toFixed(2)}%`, `Weighted-F1: ${ev.weighted_f1}`],
    ["Multi-Label Micro-F1", ml.micro_f1.toFixed(4), `Hamming Loss: ${ml.hamming_loss} (15 classes)`],
    ["Level Classifier AUC", lv.roc_auc.toFixed(4), `Accuracy: ${(lv.accuracy * 100).toFixed(2)}%`],
    ["Clean Unique Schemes", cleanRows.toLocaleString(), `0 dups • 0 unparsed tokens`],
  ]
    .map(
      ([title, val, sub]) => `
        <div class="kpi-card">
          <div class="kpi-title">${title}</div>
          <div class="kpi-value">${val}</div>
          <div class="kpi-sub">${sub}</div>
        </div>`
    )
    .join("");

  const tbody = document.querySelector("#comparisonTable tbody");
  tbody.innerHTML = data.model_comparison
    .map((r, i) => {
      const cls = i === 0 ? ' class="best-row"' : "";
      return `
        <tr${cls}>
          <td>${escapeHtml(r.model)}</td>
          <td>${(r.cv_accuracy_mean * 100).toFixed(2)}%</td>
          <td>${Number(r.cv_macro_f1_mean).toFixed(4)}</td>
          <td>${(r.test_accuracy * 100).toFixed(2)}%</td>
          <td>${Number(r.test_macro_f1).toFixed(4)}</td>
          <td>${Number(r.test_weighted_f1).toFixed(4)}</td>
        </tr>`;
    })
    .join("");

  const sel = $("categorySelect");
  const cats = Object.keys(data.top_keywords || {});
  sel.innerHTML = cats
    .map((c) => `<option value="${escapeHtml(c)}">${escapeHtml(c)}</option>`)
    .join("");
  if (cats.length) renderKeywords(cats[0]);
}

function renderKeywords(category) {
  const list = (OVERVIEW_DATA?.top_keywords || {})[category] || [];
  if (!list.length) {
    $("keywordBars").innerHTML = "<p>No keyword weights available.</p>";
    return;
  }
  const maxW = Math.max(...list.map((x) => Math.abs(x.weight)), 0.01);
  $("keywordBars").innerHTML = list
    .map(
      (kw) => `
        <div class="prob-row">
          <div class="prob-meta">
            <span><strong>${escapeHtml(kw.keyword)}</strong></span>
            <span>+${kw.weight.toFixed(4)}</span>
          </div>
          <div class="prob-track">
            <div class="prob-fill" style="width:${Math.max(4, (Math.abs(kw.weight) / maxW) * 100).toFixed(1)}%"></div>
          </div>
        </div>`
    )
    .join("");
}

function renderErrors(data) {
  $("errorCountPill").textContent = `Showing ${data.rows.length} of ${data.total_errors} test errors`;
  document.querySelector("#errorTable tbody").innerHTML = data.rows
    .map(
      (r) => `
        <tr>
          <td><strong>${escapeHtml(r.scheme_name)}</strong></td>
          <td>${escapeHtml(r.schemeCategory)}</td>
          <td>${escapeHtml(r.primary_category)}</td>
          <td><span class="chip">${escapeHtml(r.predicted_category)}</span></td>
          <td>${r.confidence ? (Number(r.confidence) * 100).toFixed(1) + "%" : "—"}</td>
        </tr>`
    )
    .join("");
}

async function init() {
  // Tabs
  document.querySelectorAll(".tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.tab;
      document.querySelectorAll(".tab").forEach((b) => {
        b.classList.toggle("active", b === btn);
        b.setAttribute("aria-selected", b === btn ? "true" : "false");
      });
      document.querySelectorAll(".tab-panel").forEach((p) => {
        p.classList.toggle("active", p.id === `tab-${target}`);
      });
    });
  });

  // Level buttons
  document.querySelectorAll(".seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => setLevel(btn.dataset.level));
  });

  // Presets
  document.querySelectorAll(".preset-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      fillPreset(btn.dataset.preset);
      $("predictForm").requestSubmit();
    });
  });

  $("predictForm").addEventListener("submit", handlePredict);
  $("clearFormBtn").addEventListener("click", () => {
    $("predictForm").reset();
    setLevel("State");
    $("emptyState").classList.remove("hidden");
    $("resultContent").classList.add("hidden");
  });
  $("clearHistoryBtn").addEventListener("click", () => {
    HISTORY = [];
    renderHistory();
  });
  $("categorySelect").addEventListener("change", (e) => renderKeywords(e.target.value));

  // Fetch health, overview & errors in parallel
  try {
    const [healthRes, overviewRes, errRes] = await Promise.all([
      fetch("/api/health"),
      fetch("/api/overview"),
      fetch("/api/sample-errors?limit=25"),
    ]);
    const health = await healthRes.json();
    if (health.models_loaded) {
      const pill = $("modelStatus");
      pill.classList.add("ready");
      pill.innerHTML = `<span class="dot"></span> 3 Models Loaded (${health.primary_classes} classes)`;
    }
    renderOverview(await overviewRes.json());
    renderErrors(await errRes.json());
  } catch (err) {
    $("modelStatus").textContent = "Backend connection error";
  }
}

init();
