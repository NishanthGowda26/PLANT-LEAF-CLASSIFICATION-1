const leafInput = document.getElementById("leafInput");
const dropZone = document.getElementById("dropZone");
const browseBtn = document.getElementById("browseBtn");
const previewBox = document.getElementById("previewBox");
const previewImg = document.getElementById("previewImg");
const fileNameLabel = document.getElementById("fileNameLabel");
const resetBtn = document.getElementById("resetBtn");
const analyzeBtn = document.getElementById("analyzeBtn");
const loadingText = document.getElementById("loadingText");
const errorBox = document.getElementById("errorBox");
const emptyState = document.getElementById("emptyState");
const resultBox = document.getElementById("resultBox");
const historyList = document.getElementById("historyList");
const modelSummary = document.getElementById("modelSummary");

let selectedFile = null;
const sessionHistory = [];

function showError(msg) {
  errorBox.textContent = msg;
  errorBox.classList.remove("hidden");
}

function clearError() {
  errorBox.textContent = "";
  errorBox.classList.add("hidden");
}

function handleFile(file) {
  clearError();
  if (!file) return;
  const validTypes = ["image/jpeg", "image/jpg", "image/png"];
  const ext = file.name.split(".").pop().toLowerCase();
  if (!validTypes.includes(file.type) && !["jpg", "jpeg", "png"].includes(ext)) {
    showError("Invalid file type. Please select a JPG, JPEG, or PNG leaf image.");
    return;
  }
  selectedFile = file;
  const reader = new FileReader();
  reader.onload = (e) => {
    previewImg.src = e.target.result;
    fileNameLabel.textContent = file.name;
    dropZone.classList.add("hidden");
    previewBox.classList.remove("hidden");
    analyzeBtn.disabled = false;
  };
  reader.readAsDataURL(file);
}

browseBtn.addEventListener("click", () => leafInput.click());
leafInput.addEventListener("change", (e) => handleFile(e.target.files[0]));
dropZone.addEventListener("dragover", (e) => { e.preventDefault(); });
dropZone.addEventListener("drop", (e) => {
  e.preventDefault();
  handleFile(e.dataTransfer.files[0]);
});

resetBtn.addEventListener("click", () => {
  selectedFile = null;
  leafInput.value = "";
  previewBox.classList.add("hidden");
  dropZone.classList.remove("hidden");
  analyzeBtn.disabled = true;
  clearError();
});

analyzeBtn.addEventListener("click", async () => {
  if (!selectedFile) return;
  clearError();
  analyzeBtn.disabled = true;
  loadingText.classList.remove("hidden");

  const formData = new FormData();
  formData.append("file", selectedFile);

  try {
    const res = await fetch("/api/predict", { method: "POST", body: formData });
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.error || "Prediction failed.");
    }
    renderPrediction(data);
    addHistoryItem(data);
  } catch (err) {
    showError(err.message);
  } finally {
    analyzeBtn.disabled = false;
    loadingText.classList.add("hidden");
  }
});

function renderPrediction(data) {
  emptyState.classList.add("hidden");
  resultBox.classList.remove("hidden");

  document.getElementById("resPlant").textContent = data.plant_name;
  document.getElementById("resDisease").textContent = data.disease_name;
  document.getElementById("resConfidence").textContent = `${data.confidence_percent.toFixed(2)}%`;
  const statusEl = document.getElementById("resStatus");
  statusEl.textContent = data.status;
  statusEl.style.color = data.status === "Healthy" ? "#047857" : "#b91c1c";

  const warningBanner = document.getElementById("warningBanner");
  if (data.warnings && data.warnings.length > 0) {
    warningBanner.textContent = data.warnings.join(" ");
    warningBanner.classList.remove("hidden");
  } else {
    warningBanner.classList.add("hidden");
  }

  document.getElementById("resDescription").textContent = data.description;

  const treatList = document.getElementById("resTreatment");
  treatList.innerHTML = "";
  (data.treatment || []).forEach((item) => {
    const li = document.createElement("li");
    li.textContent = item;
    treatList.appendChild(li);
  });

  const prevList = document.getElementById("resPrevention");
  prevList.innerHTML = "";
  (data.prevention || []).forEach((item) => {
    const li = document.createElement("li");
    li.textContent = item;
    prevList.appendChild(li);
  });

  const probBars = document.getElementById("probBars");
  probBars.innerHTML = "";
  (data.all_probabilities || []).forEach((item) => {
    const row = document.createElement("div");
    row.className = "prob-bar-row";
    row.innerHTML = `
      <div>
        <div>${item.plant_name.split(" (")[0]} — ${item.disease_name}</div>
        <div class="prob-track"><div class="prob-fill" style="width:${item.confidence_percent}%"></div></div>
      </div>
      <div style="text-align:right;font-family:monospace">${item.confidence_percent.toFixed(1)}%</div>
    `;
    probBars.appendChild(row);
  });

  document.getElementById("resDisclaimer").textContent = data.disclaimer;
}

function addHistoryItem(data) {
  sessionHistory.unshift({
    filename: data.filename || "leaf.jpg",
    plant: data.plant_name.split(" (")[0],
    disease: data.disease_name,
    confidence: data.confidence_percent.toFixed(1),
  });
  historyList.innerHTML = "";
  sessionHistory.slice(0, 8).forEach((entry) => {
    const li = document.createElement("li");
    li.innerHTML = `<span>${entry.filename} → <strong>${entry.plant}: ${entry.disease}</strong></span><span>${entry.confidence}%</span>`;
    historyList.appendChild(li);
  });
}

async function loadModelInfo() {
  try {
    const res = await fetch("/api/model-info");
    const data = await res.json();
    const ev = data.evaluation;
    if (ev && ev.val_accuracy !== undefined) {
      modelSummary.innerHTML = `
        <p><strong>Architecture:</strong> ${ev.model_architecture}</p>
        <p><strong>Training / Validation Split:</strong> ${ev.train_samples} train / ${ev.val_samples} validation images (${ev.num_classes} classes)</p>
        <p><strong>Measured Validation Accuracy:</strong> ${(ev.val_accuracy * 100).toFixed(2)}% (Loss: ${ev.val_loss.toFixed(4)})</p>
      `;
    }
  } catch (e) {
    modelSummary.textContent = "Model evaluation metrics unavailable.";
  }
}

loadModelInfo();
