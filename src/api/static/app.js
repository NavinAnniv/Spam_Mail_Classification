const SAMPLES = {
  spam1:
    "WINNER!! As a valued network customer you have been selected to receive a $900 prize reward! To claim call 09061701461. Claim code KL341. Valid 12 hours only.",
  spam2:
    "URGENT: Free entry in 2 a weekly competition to win cash and vouchers! Reply WIN now or click http://claim-bonus-now.example.com to confirm your account.",
  ham1:
    "Hi team, just a reminder that our project sync is moved to 3:00 PM tomorrow in Conference Room B. Please share any slides before noon.",
  ham2:
    "Hey, sorry I missed your call earlier. Are we still on for coffee this Saturday morning around 10?",
};

const HISTORY_KEY = "spam_classifier_history_v1";

// DOM elements
const tabs = document.querySelectorAll(".tab");
const panels = document.querySelectorAll(".tab-panel");
const modelMetaText = document.getElementById("modelMetaText");
const statusDot = document.getElementById("statusDot");

const emailInput = document.getElementById("emailInput");
const textStats = document.getElementById("textStats");
const classifyBtn = document.getElementById("classifyBtn");
const clearBtn = document.getElementById("clearBtn");
const errorBanner = document.getElementById("errorBanner");

const resultEmpty = document.getElementById("resultEmpty");
const resultContent = document.getElementById("resultContent");
const matchedPill = document.getElementById("matchedPill");
const verdictBanner = document.getElementById("verdictBanner");
const verdictBadge = document.getElementById("verdictBadge");
const verdictTitle = document.getElementById("verdictTitle");
const verdictSub = document.getElementById("verdictSub");
const confidenceValue = document.getElementById("confidenceValue");
const spamPct = document.getElementById("spamPct");
const hamPct = document.getElementById("hamPct");
const spamBar = document.getElementById("spamBar");
const hamBar = document.getElementById("hamBar");
const signalsList = document.getElementById("signalsList");
const cleanedOutput = document.getElementById("cleanedOutput");

const batchInput = document.getElementById("batchInput");
const batchFileInput = document.getElementById("batchFileInput");
const batchRunBtn = document.getElementById("batchRunBtn");
const batchClearBtn = document.getElementById("batchClearBtn");
const batchError = document.getElementById("batchError");
const batchResultsSection = document.getElementById("batchResultsSection");
const statTotal = document.getElementById("statTotal");
const statSpam = document.getElementById("statSpam");
const statHam = document.getElementById("statHam");
const statRate = document.getElementById("statRate");
const batchTableBody = document.getElementById("batchTableBody");
const exportCsvBtn = document.getElementById("exportCsvBtn");
const filterBtns = document.querySelectorAll(".filter-btn");

const historyCount = document.getElementById("historyCount");
const historyEmpty = document.getElementById("historyEmpty");
const historyList = document.getElementById("historyList");
const clearHistoryBtn = document.getElementById("clearHistoryBtn");

let lastBatchData = [];
let activeBatchFilter = "all";

// Tab switching
function switchTab(targetTab) {
  tabs.forEach((btn) => {
    const isTarget = btn.dataset.tab === targetTab;
    btn.classList.toggle("active", isTarget);
    btn.setAttribute("aria-selected", String(isTarget));
  });
  panels.forEach((panel) => {
    panel.classList.toggle("active", panel.id === `tab-${targetTab}`);
  });
}

tabs.forEach((btn) => {
  btn.addEventListener("click", () => switchTab(btn.dataset.tab));
});

// Load health info
async function loadHealth() {
  try {
    const res = await fetch("/api/health");
    if (!res.ok) throw new Error("Health check failed");
    const data = await res.json();
    statusDot.classList.add("online");
    modelMetaText.textContent = `${data.model_type} · ${data.vocabulary_size.toLocaleString()} vocab features`;
  } catch (err) {
    statusDot.classList.add("offline");
    modelMetaText.textContent = "Model API unreachable";
  }
}

// Text stats
function updateTextStats() {
  const val = emailInput.value;
  const chars = val.length;
  const words = val.trim() ? val.trim().split(/\s+/).length : 0;
  textStats.textContent = `${chars} chars · ${words} words`;
}

emailInput.addEventListener("input", updateTextStats);

// Sample buttons
document.querySelectorAll("[data-sample]").forEach((btn) => {
  btn.addEventListener("click", () => {
    const key = btn.dataset.sample;
    emailInput.value = SAMPLES[key] || "";
    updateTextStats();
    classifySingle();
  });
});

clearBtn.addEventListener("click", () => {
  emailInput.value = "";
  updateTextStats();
  hideError(errorBanner);
  resultContent.classList.add("hidden");
  matchedPill.classList.add("hidden");
  resultEmpty.classList.remove("hidden");
});

emailInput.addEventListener("keydown", (e) => {
  if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
    e.preventDefault();
    classifySingle();
  }
});

classifyBtn.addEventListener("click", classifySingle);

function showError(el, msg) {
  el.textContent = msg;
  el.classList.remove("hidden");
}

function hideError(el) {
  el.textContent = "";
  el.classList.add("hidden");
}

function formatPct(val) {
  return `${(val * 100).toFixed(1)}%`;
}

async function classifySingle() {
  const text = emailInput.value.trim();
  hideError(errorBanner);
  if (!text) {
    showError(errorBanner, "Please enter or paste an email message to classify.");
    return;
  }

  classifyBtn.disabled = true;
  classifyBtn.querySelector(".btn-label").textContent = "Analyzing...";

  try {
    const res = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ email: text }),
    });
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.detail || "Prediction failed.");
    }

    renderSingleResult(data);
    saveToHistory(text, data);
  } catch (err) {
    showError(errorBanner, err.message || "Unable to classify email.");
  } finally {
    classifyBtn.disabled = false;
    classifyBtn.querySelector(".btn-label").textContent = "Classify Email";
  }
}

function renderSingleResult(data) {
  resultEmpty.classList.add("hidden");
  resultContent.classList.remove("hidden");
  matchedPill.classList.remove("hidden");
  matchedPill.textContent = `${data.matched_features} vocab ${
    data.matched_features === 1 ? "match" : "matches"
  }`;

  verdictBanner.classList.remove("spam", "ham");
  verdictBanner.classList.add(data.is_spam ? "spam" : "ham");

  verdictBadge.textContent = data.prediction.toUpperCase();
  verdictTitle.textContent = data.is_spam ? "Spam Detected" : "Legitimate Email";
  verdictSub.textContent = data.is_spam
    ? "High spam indicators found in message text"
    : "Message appears safe (classified as ham)";
  confidenceValue.textContent = formatPct(data.confidence);

  const spamProb = data.probabilities.spam ?? 0;
  const hamProb = data.probabilities.ham ?? 0;
  spamPct.textContent = formatPct(spamProb);
  hamPct.textContent = formatPct(hamProb);
  spamBar.style.width = `${(spamProb * 100).toFixed(2)}%`;
  hamBar.style.width = `${(hamProb * 100).toFixed(2)}%`;

  signalsList.innerHTML = "";
  if (!data.top_signals || data.top_signals.length === 0) {
    const empty = document.createElement("span");
    empty.className = "hint";
    empty.textContent = "No vocabulary tokens matched (prediction falls back to class prior).";
    signalsList.appendChild(empty);
  } else {
    data.top_signals.forEach((sig) => {
      const tag = document.createElement("span");
      tag.className = `signal-tag ${sig.direction}`;
      const sign = sig.log_odds_impact >= 0 ? "+" : "";
      const countText = sig.count > 1 ? ` ×${sig.count}` : "";
      tag.innerHTML = `
        <span>${escapeHtml(sig.token)}${countText}</span>
        <span class="signal-score">${sign}${sig.log_odds_impact.toFixed(2)}</span>
      `;
      signalsList.appendChild(tag);
    });
  }

  cleanedOutput.textContent = data.cleaned_text || "(empty after preprocessing)";
}

// Batch Scan
batchFileInput.addEventListener("change", async (e) => {
  const file = e.target.files?.[0];
  if (!file) return;
  const content = await file.text();
  // Strip simple CSV header if first line looks like header
  const lines = content
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter(Boolean);
  if (lines.length > 1 && /^(v1,v2|label,text|email|message)/i.test(lines[0])) {
    lines.shift();
  }
  batchInput.value = lines.slice(0, 200).join("\n");
  batchFileInput.value = "";
});

batchClearBtn.addEventListener("click", () => {
  batchInput.value = "";
  hideError(batchError);
  batchResultsSection.classList.add("hidden");
  lastBatchData = [];
});

batchRunBtn.addEventListener("click", async () => {
  hideError(batchError);
  const emails = batchInput.value
    .split(/\r?\n/)
    .map((line) => line.trim())
    .filter(Boolean);

  if (emails.length === 0) {
    showError(batchError, "Enter at least one email line to scan.");
    return;
  }

  batchRunBtn.disabled = true;
  batchRunBtn.textContent = "Scanning...";

  try {
    const res = await fetch("/api/predict-batch", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ emails }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Batch scan failed.");

    lastBatchData = data.results;
    statTotal.textContent = data.total;
    statSpam.textContent = data.spam_count;
    statHam.textContent = data.ham_count;
    statRate.textContent = data.total ? `${((data.spam_count / data.total) * 100).toFixed(1)}%` : "0%";

    batchResultsSection.classList.remove("hidden");
    renderBatchTable();
  } catch (err) {
    showError(batchError, err.message || "Unable to complete batch scan.");
  } finally {
    batchRunBtn.disabled = false;
    batchRunBtn.textContent = "Run Batch Scan";
  }
});

filterBtns.forEach((btn) => {
  btn.addEventListener("click", () => {
    filterBtns.forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    activeBatchFilter = btn.dataset.filter;
    renderBatchTable();
  });
});

function renderBatchTable() {
  const filtered = lastBatchData.filter((row) => {
    if (activeBatchFilter === "all") return true;
    return row.prediction === activeBatchFilter;
  });

  batchTableBody.innerHTML = "";
  filtered.forEach((row) => {
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td>${row.index}</td>
      <td>${escapeHtml(row.email_preview)}</td>
      <td><span class="pill-verdict ${row.prediction}">${row.prediction}</span></td>
      <td>${formatPct(row.confidence)}</td>
      <td>${row.matched_features}</td>
    `;
    batchTableBody.appendChild(tr);
  });
}

exportCsvBtn.addEventListener("click", () => {
  if (!lastBatchData.length) return;
  const header = ["index", "prediction", "confidence", "spam_prob", "ham_prob", "matched_features", "email_preview"];
  const rows = lastBatchData.map((r) => [
    r.index,
    r.prediction,
    r.confidence,
    r.probabilities.spam ?? 0,
    r.probabilities.ham ?? 0,
    r.matched_features,
    `"${String(r.email_preview).replace(/"/g, '""')}"`,
  ]);
  const csv = [header.join(","), ...rows.map((r) => r.join(","))].join("\n");
  const blob = new Blob([csv], { type: "text/csv;charset=utf-8;" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = "spam_classification_results.csv";
  a.click();
  URL.revokeObjectURL(url);
});

// History
function getHistory() {
  try {
    return JSON.parse(localStorage.getItem(HISTORY_KEY) || "[]");
  } catch {
    return [];
  }
}

function saveToHistory(email, result) {
  const list = getHistory();
  list.unshift({
    id: Date.now(),
    timestamp: new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }),
    email,
    prediction: result.prediction,
    confidence: result.confidence,
  });
  localStorage.setItem(HISTORY_KEY, JSON.stringify(list.slice(0, 30)));
  renderHistory();
}

function renderHistory() {
  const list = getHistory();
  historyCount.textContent = String(list.length);
  historyList.innerHTML = "";

  if (list.length === 0) {
    historyEmpty.classList.remove("hidden");
    return;
  }

  historyEmpty.classList.add("hidden");
  list.forEach((item) => {
    const div = document.createElement("div");
    div.className = "history-item";
    div.innerHTML = `
      <div>
        <div class="history-text">${escapeHtml(item.email)}</div>
        <div class="history-meta">${item.timestamp}</div>
      </div>
      <div class="history-right">
        <span class="pill-verdict ${item.prediction}">${item.prediction}</span>
        <strong>${formatPct(item.confidence)}</strong>
      </div>
    `;
    div.addEventListener("click", () => {
      emailInput.value = item.email;
      updateTextStats();
      switchTab("single");
      classifySingle();
    });
    historyList.appendChild(div);
  });
}

clearHistoryBtn.addEventListener("click", () => {
  localStorage.removeItem(HISTORY_KEY);
  renderHistory();
});

function escapeHtml(str) {
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

// Init
loadHealth();
renderHistory();
updateTextStats();
