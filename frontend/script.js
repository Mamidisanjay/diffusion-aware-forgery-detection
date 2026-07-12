const API_URL = "http://localhost:8000/predict";

const fileInput = document.getElementById("fileInput");
const dropzone = document.getElementById("dropzone");
const preview = document.getElementById("preview");
const previewImage = document.getElementById("previewImage");
const detectBtn = document.getElementById("detectBtn");
const spinner = document.getElementById("spinner");
const result = document.getElementById("result");
const badge = document.getElementById("badge");
const confidenceValue = document.getElementById("confidenceValue");
const progressBar = document.getElementById("progressBar");
const probabilities = document.getElementById("probabilities");
const errorEl = document.getElementById("error");

let selectedFile = null;
let isRunning = false;
const allowedTypes = ["image/jpeg", "image/png", "image/webp"];

function setLoading(isLoading) {
  spinner.hidden = !isLoading;
  detectBtn.disabled = isLoading || !selectedFile;
}

function setError(message) {
  if (message) {
    errorEl.textContent = message;
    errorEl.hidden = false;
  } else {
    errorEl.hidden = true;
  }
}

function updatePreview(file) {
  const reader = new FileReader();
  reader.onload = () => {
    previewImage.src = reader.result;
    preview.hidden = false;
  };
  reader.readAsDataURL(file);
}

function validateFile(file) {
  if (!file) {
    setError("Please select an image first.");
    return false;
  }
  if (!allowedTypes.includes(file.type)) {
    setError("Invalid file type. Please upload JPG, PNG, or WEBP.");
    return false;
  }
  return true;
}

function updateResult(data) {
  const prediction = (data.prediction || "").toLowerCase();
  const confidence = Number(data.confidence || 0);
  const realProb = data.probabilities?.real ?? 0;
  const fakeProb = data.probabilities?.fake ?? 0;

  const isFake = prediction === "fake";
  badge.textContent = isFake ? "FAKE" : "REAL";
  badge.style.background = isFake ? "var(--danger-soft)" : "var(--accent-soft)";
  badge.style.color = isFake ? "var(--danger)" : "var(--accent)";

  confidenceValue.textContent = `${(confidence * 100).toFixed(2)}%`;
  progressBar.style.width = `${Math.min(confidence * 100, 100)}%`;
  progressBar.style.background = isFake ? "var(--danger)" : "var(--accent)";

  probabilities.innerHTML = `Real: ${(realProb * 100).toFixed(2)}% &nbsp; | &nbsp; Fake: ${(fakeProb * 100).toFixed(2)}%`;

  result.hidden = false;
}

async function runPrediction() {
  if (isRunning) {
    return;
  }
  if (!validateFile(selectedFile)) {
    return;
  }

  isRunning = true;
  setLoading(true);
  setError("");
  result.hidden = true;

  const formData = new FormData();
  formData.append("file", selectedFile);

  try {
    const controller = new AbortController();
    const timeoutId = setTimeout(() => controller.abort(), 45000);
    const response = await fetch(API_URL, {
      method: "POST",
      body: formData,
      signal: controller.signal,
    });

    let payload = null;
    try {
      payload = await response.json();
    } catch (parseErr) {
      const text = await response.text();
      throw new Error(text || "Invalid server response.");
    } finally {
      clearTimeout(timeoutId);
    }

    console.debug("/predict response:", payload);

    if (!response.ok) {
      throw new Error(payload.detail || "Prediction failed");
    }

    updateResult(payload);
  } catch (err) {
    const message = err.name === "AbortError"
      ? "Request timed out. Please try again."
      : (err.message || "Something went wrong.");
    setError(message);
  } finally {
    isRunning = false;
    setLoading(false);
  }
}

fileInput.addEventListener("change", (event) => {
  const file = event.target.files[0];
  if (!validateFile(file)) {
    selectedFile = null;
    detectBtn.disabled = true;
    return;
  }
  selectedFile = file;
  updatePreview(file);
  detectBtn.disabled = false;
  setError("");
});

dropzone.addEventListener("dragover", (event) => {
  event.preventDefault();
  dropzone.classList.add("dragover");
});

dropzone.addEventListener("dragleave", () => {
  dropzone.classList.remove("dragover");
});

dropzone.addEventListener("drop", (event) => {
  event.preventDefault();
  dropzone.classList.remove("dragover");
  const file = event.dataTransfer.files[0];
  if (!validateFile(file)) {
    selectedFile = null;
    detectBtn.disabled = true;
    return;
  }
  selectedFile = file;
  fileInput.files = event.dataTransfer.files;
  updatePreview(file);
  detectBtn.disabled = false;
  setError("");
});

dropzone.onclick = () => fileInput.click();
fileInput.onclick = (event) => event.stopPropagation();

detectBtn.addEventListener("click", runPrediction);
