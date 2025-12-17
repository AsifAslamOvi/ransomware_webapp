/**
 * Simple frontend:
 * - fetches feature names from backend
 * - builds a numeric input form
 * - calls /predict and displays output
 */

const API_URL = "http://127.0.0.1:8000";

const el = (id) => document.getElementById(id);

el("apiUrlLabel").textContent = API_URL;

function showError(msg) {
  const box = el("errBox");
  box.classList.remove("d-none");
  box.textContent = msg;
}

function clearError() {
  el("errBox").classList.add("d-none");
  el("errBox").textContent = "";
}

function showResult(data) {
  el("resultEmpty").classList.add("d-none");
  el("resultBox").classList.remove("d-none");

  el("predClass").textContent = data.predicted_class;
  el("pBenign").textContent = (data.benign_probability ?? 0).toFixed(4);
  el("pMalicious").textContent = (data.malicious_probability ?? 0).toFixed(4);

  const recList = el("recList");
  recList.innerHTML = "";
  (data.recommendation || []).forEach((x) => {
    const li = document.createElement("li");
    li.textContent = x;
    recList.appendChild(li);
  });
}

function getFeaturesFromForm() {
  const inputs = document.querySelectorAll("[data-feature]");
  const out = {};
  inputs.forEach((inp) => {
    const name = inp.getAttribute("data-feature");
    const val = inp.value;
    out[name] = Number(val);
  });
  return out;
}

function setFeaturesToForm(features) {
  Object.entries(features).forEach(([k, v]) => {
    const input = document.querySelector(`[data-feature="${k}"]`);
    if (input) input.value = String(v);
  });
}

async function fetchJson(url, opts) {
  const res = await fetch(url, opts);
  const txt = await res.text();
  let data = null;
  try { data = JSON.parse(txt); } catch {}
  if (!res.ok) {
    const detail = (data && (data.detail || data.message)) ? (data.detail || data.message) : txt;
    throw new Error(detail || `HTTP ${res.status}`);
  }
  return data;
}

async function buildForm() {
  clearError();
  const form = el("featuresForm");
  form.innerHTML = "";

  const payload = await fetchJson(`${API_URL}/features`);
  const features = payload.features || [];

  features.forEach((name) => {
    const col = document.createElement("div");
    col.className = "col-12 col-md-6";

    col.innerHTML = `
      <label class="form-label small mb-1">${name}</label>
      <input class="form-control form-control-sm" type="number" step="1" data-feature="${name}" value="0" />
    `;
    form.appendChild(col);
  });
}

async function loadSample() {
  clearError();
  const data = await fetchJson(`${API_URL}/sample`);
  setFeaturesToForm(data.features);
}

async function predict() {
  clearError();
  const features = getFeaturesFromForm();

  const data = await fetchJson(`${API_URL}/predict`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ features }),
  });

  showResult(data);
}

el("btnLoadSample").addEventListener("click", () => loadSample().catch(e => showError(e.message)));
el("btnPredict").addEventListener("click", () => predict().catch(e => showError(e.message)));

buildForm().catch(e => showError(e.message));
