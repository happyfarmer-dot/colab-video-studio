const STORAGE_KEYS = {
  apiUrl: "cvs_colab_api_url",
  apiToken: "cvs_colab_api_token",
};

const state = {
  mode: "t2v", // "t2v" | "i2v"
  apiUrl: localStorage.getItem(STORAGE_KEYS.apiUrl) || "",
  apiToken: localStorage.getItem(STORAGE_KEYS.apiToken) || "",
  connected: false,
  selectedFile: null,
  isGenerating: false,
  currentVideoUrl: null,
};

// Elements
const connBtn = document.getElementById("connBtn");
const connPanel = document.getElementById("connPanel");
const connStatusDot = document.getElementById("connStatusDot");
const connStatusText = document.getElementById("connStatusText");
const apiUrlInput = document.getElementById("apiUrlInput");
const apiTokenInput = document.getElementById("apiTokenInput");
const connectSaveBtn = document.getElementById("connectSaveBtn");
const gpuInfoText = document.getElementById("gpuInfoText");

const tabT2V = document.getElementById("tabT2V");
const tabI2V = document.getElementById("tabI2V");
const uploadSection = document.getElementById("uploadSection");
const dropZone = document.getElementById("dropZone");
const imageInput = document.getElementById("imageInput");
const uploadPlaceholder = document.getElementById("uploadPlaceholder");
const imagePreviewWrap = document.getElementById("imagePreviewWrap");
const imagePreview = document.getElementById("imagePreview");
const clearImageBtn = document.getElementById("clearImageBtn");

const promptInput = document.getElementById("promptInput");
const generateBtn = document.getElementById("generateBtn");
const generateBtnText = document.getElementById("generateBtnText");

const progressSection = document.getElementById("progressSection");
const progressStage = document.getElementById("progressStage");
const progressPercent = document.getElementById("progressPercent");
const progressFill = document.getElementById("progressFill");
const errorBanner = document.getElementById("errorBanner");

const resultSection = document.getElementById("resultSection");
const resultVideo = document.getElementById("resultVideo");
const manualDownloadBtn = document.getElementById("manualDownloadBtn");

function normalizeUrl(url) {
  return url.trim().replace(/\/+$/, "");
}

function getHeaders(extra = {}) {
  const headers = { ...extra };
  if (state.apiToken) {
    headers["X-Access-Token"] = state.apiToken;
  }
  return headers;
}

function showError(msg) {
  errorBanner.textContent = msg;
  errorBanner.classList.remove("hidden");
}

function clearError() {
  errorBanner.classList.add("hidden");
  errorBanner.textContent = "";
}

function setConnectionUI(online, label, gpuText = "") {
  state.connected = online;
  connStatusDot.className = `status-dot ${online ? "online" : "offline"}`;
  connStatusText.textContent = label;
  if (gpuText) {
    gpuInfoText.textContent = gpuText;
    gpuInfoText.classList.remove("hidden");
  } else {
    gpuInfoText.classList.add("hidden");
  }
}

async function checkHealth(silent = false) {
  if (!state.apiUrl) {
    setConnectionUI(false, "未連線 Colab");
    if (!silent) connPanel.classList.remove("hidden");
    return false;
  }
  try {
    setConnectionUI(false, "連線檢查中...");
    const res = await fetch(`${state.apiUrl}/api/health`, {
      headers: getHeaders(),
    });
    if (res.status === 401) {
      setConnectionUI(false, "密碼錯誤");
      if (!silent) showError("存取密碼不正確，請確認 Colab 中設定的 ACCESS_TOKEN。");
      return false;
    }
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    const gpuLabel = data.gpu_name ? `${data.gpu_name} (${data.vram_gb} GB VRAM)` : "GPU 就緒";
    setConnectionUI(true, "Colab 已連線", `已連線後端：${gpuLabel}`);
    clearError();
    return true;
  } catch (err) {
    setConnectionUI(false, "連線失敗");
    if (!silent) {
      showError("無法連線至 Colab 後端，請確認 Notebook 仍在執行且 Cloudflare Tunnel 網址正確。");
    }
    return false;
  }
}

// Mode Switching
function setMode(mode) {
  state.mode = mode;
  tabT2V.classList.toggle("active", mode === "t2v");
  tabT2V.setAttribute("aria-selected", mode === "t2v");
  tabI2V.classList.toggle("active", mode === "i2v");
  tabI2V.setAttribute("aria-selected", mode === "i2v");
  uploadSection.classList.toggle("hidden", mode !== "i2v");
  clearError();
}

tabT2V.addEventListener("click", () => setMode("t2v"));
tabI2V.addEventListener("click", () => setMode("i2v"));

// Connection Drawer
connBtn.addEventListener("click", () => {
  connPanel.classList.toggle("hidden");
});

connectSaveBtn.addEventListener("click", async () => {
  state.apiUrl = normalizeUrl(apiUrlInput.value);
  state.apiToken = apiTokenInput.value.trim();
  localStorage.setItem(STORAGE_KEYS.apiUrl, state.apiUrl);
  localStorage.setItem(STORAGE_KEYS.apiToken, state.apiToken);
  const ok = await checkHealth(false);
  if (ok) {
    connPanel.classList.add("hidden");
  }
});

// Image Upload Handling
function handleFile(file) {
  if (!file || !file.type.startsWith("image/")) {
    showError("請上傳有效的圖片檔案（PNG / JPG / WebP）。");
    return;
  }
  clearError();
  state.selectedFile = file;
  const reader = new FileReader();
  reader.onload = (e) => {
    imagePreview.src = e.target.result;
    uploadPlaceholder.classList.add("hidden");
    imagePreviewWrap.classList.remove("hidden");
  };
  reader.readAsDataURL(file);
}

dropZone.addEventListener("click", (e) => {
  if (e.target === clearImageBtn) return;
  imageInput.click();
});

dropZone.addEventListener("dragover", (e) => {
  e.preventDefault();
  dropZone.classList.add("dragover");
});

dropZone.addEventListener("dragleave", () => {
  dropZone.classList.remove("dragover");
});

dropZone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropZone.classList.remove("dragover");
  if (e.dataTransfer.files.length > 0) {
    handleFile(e.dataTransfer.files[0]);
  }
});

imageInput.addEventListener("change", () => {
  if (imageInput.files.length > 0) {
    handleFile(imageInput.files[0]);
  }
});

clearImageBtn.addEventListener("click", (e) => {
  e.stopPropagation();
  state.selectedFile = null;
  imageInput.value = "";
  imagePreview.src = "";
  imagePreviewWrap.classList.add("hidden");
  uploadPlaceholder.classList.remove("hidden");
});

// Trigger automatic MP4 download
function triggerDownload(blobUrl, filename) {
  const a = document.createElement("a");
  a.href = blobUrl;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
}

async function pollJob(jobId) {
  while (true) {
    await new Promise((r) => setTimeout(r, 2000));
    const res = await fetch(`${state.apiUrl}/api/status/${jobId}`, {
      headers: getHeaders(),
    });
    if (!res.ok) throw new Error(`查詢進度失敗 (HTTP ${res.status})`);
    const status = await res.json();

    const pct = Math.max(0, Math.min(100, Math.round(status.progress || 0)));
    progressStage.textContent = status.message || "生成中...";
    progressPercent.textContent = `${pct}%`;
    progressFill.style.width = `${pct}%`;

    if (status.state === "completed") {
      return;
    }
    if (status.state === "failed") {
      throw new Error(status.error || "影片生成失敗，請檢查 Colab 執行日誌。");
    }
  }
}

async function startGeneration() {
  if (state.isGenerating) return;
  clearError();

  if (!state.apiUrl) {
    connPanel.classList.remove("hidden");
    showError("請先輸入 Colab 產生的 Cloudflare Tunnel 網址並連線。");
    return;
  }

  const prompt = promptInput.value.trim();
  if (!prompt) {
    showError("請輸入影片提示詞。");
    return;
  }

  if (state.mode === "i2v" && !state.selectedFile) {
    showError("圖片生影片模式請先上傳一張參考圖片。");
    return;
  }

  state.isGenerating = true;
  generateBtn.disabled = true;
  generateBtnText.textContent = "生成中...";
  progressSection.classList.remove("hidden");
  resultSection.classList.add("hidden");
  progressStage.textContent = "正在傳送任務至 Colab GPU...";
  progressPercent.textContent = "0%";
  progressFill.style.width = "0%";

  try {
    let res;
    if (state.mode === "t2v") {
      res = await fetch(`${state.apiUrl}/api/generate/t2v`, {
        method: "POST",
        headers: getHeaders({ "Content-Type": "application/json" }),
        body: JSON.stringify({ prompt }),
      });
    } else {
      const formData = new FormData();
      formData.append("prompt", prompt);
      formData.append("image", state.selectedFile);
      res = await fetch(`${state.apiUrl}/api/generate/i2v`, {
        method: "POST",
        headers: getHeaders(),
        body: formData,
      });
    }

    if (res.status === 401) throw new Error("存取密碼錯誤，請檢查連線設定。");
    if (res.status === 429) throw new Error("Colab GPU 目前正忙於其他任務，請稍候再試。");
    if (!res.ok) {
      const errData = await res.json().catch(() => ({}));
      throw new Error(errData.detail || `啟動生成失敗 (HTTP ${res.status})`);
    }

    const { job_id } = await res.json();
    await pollJob(job_id);

    progressStage.textContent = "正在下載生成的 MP4 影片...";
    progressPercent.textContent = "100%";
    progressFill.style.width = "100%";

    const videoRes = await fetch(`${state.apiUrl}/api/download/${job_id}`, {
      headers: getHeaders(),
    });
    if (!videoRes.ok) throw new Error("下載影片檔案失敗。");

    const blob = await videoRes.blob();
    if (state.currentVideoUrl) {
      URL.revokeObjectURL(state.currentVideoUrl);
    }
    const blobUrl = URL.createObjectURL(blob);
    state.currentVideoUrl = blobUrl;

    const timestamp = new Date().toISOString().replace(/[:.]/g, "-").slice(0, 19);
    const filename = `colab_${state.mode}_${timestamp}.mp4`;

    resultVideo.src = blobUrl;
    manualDownloadBtn.href = blobUrl;
    manualDownloadBtn.download = filename;
    resultSection.classList.remove("hidden");

    // Auto-download MP4 to local computer
    triggerDownload(blobUrl, filename);
  } catch (err) {
    showError(err.message || "發生未知錯誤，請確認 Colab 是否仍在執行。");
  } finally {
    state.isGenerating = false;
    generateBtn.disabled = false;
    generateBtnText.textContent = "開始生成影片";
  }
}

generateBtn.addEventListener("click", startGeneration);

// Initialize on load
apiUrlInput.value = state.apiUrl;
apiTokenInput.value = state.apiToken;
if (state.apiUrl) {
  checkHealth(true);
} else {
  connPanel.classList.remove("hidden");
}
