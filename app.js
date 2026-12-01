const STORAGE = {
  apiUrl: "cvs_v2_api_url",
  apiToken: "cvs_v2_api_token",
};

const STYLE_TAGS = [
  { id: "drone", label: "空拍運鏡" },
  { id: "cinematic", label: "電影光影" },
  { id: "slowmo", label: "慢動作" },
  { id: "golden", label: "黃金時刻" },
  { id: "cyberpunk", label: "賽博龐克" },
  { id: "anime", label: "日系動漫" },
  { id: "macro", label: "微距特寫" },
  { id: "dreamy", label: "柔焦夢幻" },
  { id: "tracking", label: "跟拍鏡頭" },
];

const state = {
  tab: "create",
  mode: "t2v",
  quality: "fast",
  aspectRatio: "9:16",
  selectedTags: new Set(),
  selectedFile: null,
  apiUrl: localStorage.getItem(STORAGE.apiUrl) || "",
  apiToken: localStorage.getItem(STORAGE.apiToken) || "",
  connected: false,
  health: null,
  jobs: [],
  seenCompletedIds: new Set(),
  pollTimer: null,
  isSubmitting: false,
};

// DOM refs
const headerGpuBadge = document.getElementById("headerGpuBadge");
const headerConnBtn = document.getElementById("headerConnBtn");
const headerConnDot = document.getElementById("headerConnDot");
const headerConnLabel = document.getElementById("headerConnLabel");
const offlineBanner = document.getElementById("offlineBanner");
const goStatusBtn = document.getElementById("goStatusBtn");

const views = {
  create: document.getElementById("viewCreate"),
  queue: document.getElementById("viewQueue"),
  gallery: document.getElementById("viewGallery"),
  status: document.getElementById("viewStatus"),
};

const navItems = document.querySelectorAll(".nav-item");
const navQueueBadge = document.getElementById("navQueueBadge");
const navGalleryBadge = document.getElementById("navGalleryBadge");

const modeT2V = document.getElementById("modeT2V");
const modeI2V = document.getElementById("modeI2V");
const i2vUploadCard = document.getElementById("i2vUploadCard");
const dropZone = document.getElementById("dropZone");
const imageInput = document.getElementById("imageInput");
const uploadEmpty = document.getElementById("uploadEmpty");
const uploadPreviewWrap = document.getElementById("uploadPreviewWrap");
const uploadPreviewImg = document.getElementById("uploadPreviewImg");
const clearImgBtn = document.getElementById("clearImgBtn");

const promptInput = document.getElementById("promptInput");
const clearPromptBtn = document.getElementById("clearPromptBtn");
const autoEnhanceToggle = document.getElementById("autoEnhanceToggle");
const styleChipsEl = document.getElementById("styleChips");
const qualityGrid = document.getElementById("qualityGrid");
const ratioGrid = document.getElementById("ratioGrid");
const ratioHint = document.getElementById("ratioHint");
const submitJobBtn = document.getElementById("submitJobBtn");
const submitBtnText = document.getElementById("submitBtnText");

const queueList = document.getElementById("queueList");
const queueEmpty = document.getElementById("queueEmpty");
const refreshQueueBtn = document.getElementById("refreshQueueBtn");

const galleryList = document.getElementById("galleryList");
const galleryEmpty = document.getElementById("galleryEmpty");
const galleryCount = document.getElementById("galleryCount");

const apiUrlInput = document.getElementById("apiUrlInput");
const apiTokenInput = document.getElementById("apiTokenInput");
const saveConnectBtn = document.getElementById("saveConnectBtn");
const refreshStatusBtn = document.getElementById("refreshStatusBtn");
const statGpu = document.getElementById("statGpu");
const statPrecision = document.getElementById("statPrecision");
const statUptime = document.getElementById("statUptime");
const statModel = document.getElementById("statModel");
const statVramText = document.getElementById("statVramText");
const statVramBar = document.getElementById("statVramBar");
const statDriveBadge = document.getElementById("statDriveBadge");
const unloadModelBtn = document.getElementById("unloadModelBtn");
const shutdownColabBtn = document.getElementById("shutdownColabBtn");

const shutdownModal = document.getElementById("shutdownModal");
const cancelShutdownBtn = document.getElementById("cancelShutdownBtn");
const confirmShutdownBtn = document.getElementById("confirmShutdownBtn");
const toastEl = document.getElementById("toast");

let toastTimer = null;
function showToast(msg, duration = 2600) {
  toastEl.textContent = msg;
  toastEl.classList.remove("hidden");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => toastEl.classList.add("hidden"), duration);
}

function normalizeUrl(url) {
  return (url || "").trim().replace(/\/+$/, "");
}

function getHeaders(extra = {}) {
  const headers = { ...extra };
  if (state.apiToken) headers["X-Access-Token"] = state.apiToken;
  return headers;
}

function getVideoStreamUrl(jobId) {
  const base = `${state.apiUrl}/api/video/${jobId}`;
  return state.apiToken ? `${base}?token=${encodeURIComponent(state.apiToken)}` : base;
}

function formatDuration(seconds) {
  const s = Math.max(0, Math.floor(seconds || 0));
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const sec = s % 60;
  if (h > 0) return `${h}h ${String(m).padStart(2, "0")}m`;
  return `${m}m ${String(sec).padStart(2, "0")}s`;
}

function escapeHtml(str) {
  return String(str || "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

// Navigation
function switchTab(tabName) {
  state.tab = tabName;
  Object.entries(views).forEach(([key, el]) => {
    el.classList.toggle("active", key === tabName);
  });
  navItems.forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.nav === tabName);
  });
  if (tabName === "gallery") {
    state.jobs.filter((j) => j.state === "completed").forEach((j) => state.seenCompletedIds.add(j.id));
    updateBadges();
  }
  updateOfflineBanner();
  if (state.connected) {
    if (tabName === "status") fetchHealth(true);
    if (tabName === "queue" || tabName === "gallery") fetchJobs();
  }
}

navItems.forEach((btn) => btn.addEventListener("click", () => switchTab(btn.dataset.nav)));
document.querySelectorAll("[data-nav]").forEach((el) => {
  if (!el.classList.contains("nav-item")) {
    el.addEventListener("click", () => switchTab(el.dataset.nav));
  }
});
headerConnBtn.addEventListener("click", () => switchTab("status"));
goStatusBtn.addEventListener("click", () => switchTab("status"));

function updateOfflineBanner() {
  const show = !state.connected && state.tab !== "status";
  offlineBanner.classList.toggle("hidden", !show);
}

// Render Style Chips
function renderStyleChips() {
  styleChipsEl.innerHTML = "";
  STYLE_TAGS.forEach((tag) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = `chip ${state.selectedTags.has(tag.id) ? "selected" : ""}`;
    btn.textContent = `+ ${tag.label}`;
    btn.addEventListener("click", () => {
      if (state.selectedTags.has(tag.id)) {
        state.selectedTags.delete(tag.id);
      } else {
        state.selectedTags.add(tag.id);
      }
      renderStyleChips();
    });
    styleChipsEl.appendChild(btn);
  });
}

// Mode, Quality, Aspect Ratio Handlers
function setMode(mode) {
  state.mode = mode;
  modeT2V.classList.toggle("active", mode === "t2v");
  modeT2V.setAttribute("aria-selected", mode === "t2v");
  modeI2V.classList.toggle("active", mode === "i2v");
  modeI2V.setAttribute("aria-selected", mode === "i2v");
  i2vUploadCard.classList.toggle("hidden", mode !== "i2v");
}
modeT2V.addEventListener("click", () => setMode("t2v"));
modeI2V.addEventListener("click", () => setMode("i2v"));

function updateRatioHint() {
  const ratioMap = {
    "9:16": state.quality === "fast" ? "原生 9:16 直式短影音" : "CogVideoX 智慧裁切為 9:16 直式",
    "16:9": "原生 16:9 寬螢幕電影比例",
    "1:1": state.quality === "fast" ? "原生 1:1 方形社群比例" : "CogVideoX 智慧裁切為 1:1 方形",
  };
  ratioHint.textContent = ratioMap[state.aspectRatio] || "";
}

qualityGrid.querySelectorAll(".choice-pill").forEach((btn) => {
  btn.addEventListener("click", () => {
    state.quality = btn.dataset.quality;
    qualityGrid.querySelectorAll(".choice-pill").forEach((b) => b.classList.toggle("active", b === btn));
    updateRatioHint();
  });
});

ratioGrid.querySelectorAll(".choice-pill").forEach((btn) => {
  btn.addEventListener("click", () => {
    state.aspectRatio = btn.dataset.ratio;
    ratioGrid.querySelectorAll(".choice-pill").forEach((b) => b.classList.toggle("active", b === btn));
    updateRatioHint();
  });
});

promptInput.addEventListener("input", () => {
  clearPromptBtn.classList.toggle("hidden", !promptInput.value.trim());
});

clearPromptBtn.addEventListener("click", () => {
  promptInput.value = "";
  clearPromptBtn.classList.add("hidden");
  promptInput.focus();
});

// Image Upload
function handleImageFile(file) {
  if (!file || !file.type.startsWith("image/")) {
    showToast("請選擇有效的圖片檔案");
    return;
  }
  state.selectedFile = file;
  const reader = new FileReader();
  reader.onload = (e) => {
    uploadPreviewImg.src = e.target.result;
    uploadEmpty.classList.add("hidden");
    uploadPreviewWrap.classList.remove("hidden");
  };
  reader.readAsDataURL(file);
}

dropZone.addEventListener("click", (e) => {
  if (e.target === clearImgBtn) return;
  imageInput.click();
});
dropZone.addEventListener("dragover", (e) => {
  e.preventDefault();
  dropZone.classList.add("dragover");
});
dropZone.addEventListener("dragleave", () => dropZone.classList.remove("dragover"));
dropZone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropZone.classList.remove("dragover");
  if (e.dataTransfer.files.length) handleImageFile(e.dataTransfer.files[0]);
});
imageInput.addEventListener("change", () => {
  if (imageInput.files.length) handleImageFile(imageInput.files[0]);
});
clearImgBtn.addEventListener("click", (e) => {
  e.stopPropagation();
  state.selectedFile = null;
  imageInput.value = "";
  uploadPreviewImg.src = "";
  uploadPreviewWrap.classList.add("hidden");
  uploadEmpty.classList.remove("hidden");
});

// Health & Status
function updateConnectionHeader() {
  if (!state.connected) {
    headerConnDot.className = "dot offline";
    headerConnLabel.textContent = "未連線";
    headerGpuBadge.textContent = "Colab AI 影片工作室";
    updateOfflineBanner();
    return;
  }
  const hasRunning = state.jobs.some((j) => j.state === "running" || j.state === "queued");
  headerConnDot.className = `dot ${hasRunning ? "busy" : "online"}`;
  headerConnLabel.textContent = hasRunning ? "運算中" : "已連線";
  if (state.health) {
    headerGpuBadge.textContent = `${state.health.gpu_name} · ${state.health.vram_total_gb}GB`;
  }
  updateOfflineBanner();
}

function renderStatusPanel() {
  const h = state.health;
  if (!state.connected || !h) {
    statGpu.textContent = "未連線";
    statPrecision.textContent = "—";
    statUptime.textContent = "—";
    statModel.textContent = "—";
    statVramText.textContent = "0 / 0 GB";
    statVramBar.style.width = "0%";
    statDriveBadge.textContent = "Google Drive 備份：未連線";
    statDriveBadge.classList.remove("on");
    return;
  }
  statGpu.textContent = h.gpu_name || "GPU";
  statPrecision.textContent = h.precision_label || h.gpu_tier;
  statUptime.textContent = formatDuration(h.uptime_sec);
  statModel.textContent = h.loaded_model || "尚未載入（待命中）";

  const pct = h.vram_total_gb > 0 ? Math.min(100, Math.round((h.vram_used_gb / h.vram_total_gb) * 100)) : 0;
  statVramText.textContent = `${h.vram_used_gb} / ${h.vram_total_gb} GB (${pct}%)`;
  statVramBar.style.width = `${pct}%`;

  if (h.drive_backup) {
    statDriveBadge.textContent = "☁️ Google Drive 自動備份：已開啟 (/MyDrive/ColabVideoStudio)";
    statDriveBadge.classList.add("on");
  } else {
    statDriveBadge.textContent = "☁️ Google Drive 自動備份：未啟用（僅暫存於本次 Colab）";
    statDriveBadge.classList.remove("on");
  }
}

async function fetchHealth(silent = false) {
  if (!state.apiUrl) {
    state.connected = false;
    state.health = null;
    updateConnectionHeader();
    renderStatusPanel();
    return false;
  }
  try {
    const res = await fetch(`${state.apiUrl}/api/health`, { headers: getHeaders() });
    if (res.status === 401) {
      state.connected = false;
      updateConnectionHeader();
      if (!silent) showToast("存取密碼錯誤，請檢查 Colab 設定");
      return false;
    }
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    state.health = await res.json();
    state.connected = true;
    updateConnectionHeader();
    renderStatusPanel();
    return true;
  } catch {
    state.connected = false;
    state.health = null;
    updateConnectionHeader();
    renderStatusPanel();
    if (!silent) showToast("無法連線至 Colab，請確認 Notebook 仍在執行");
    return false;
  }
}

// Jobs Sync, Render Queue & Gallery
function updateBadges() {
  const activeCount = state.jobs.filter((j) => j.state === "running" || j.state === "queued").length;
  navQueueBadge.textContent = String(activeCount);
  navQueueBadge.classList.toggle("hidden", activeCount === 0);

  const unseenDone = state.jobs.filter(
    (j) => j.state === "completed" && !state.seenCompletedIds.has(j.id)
  ).length;
  navGalleryBadge.textContent = String(unseenDone);
  navGalleryBadge.classList.toggle("hidden", unseenDone === 0);
}

function renderQueue() {
  const queueJobs = state.jobs.filter((j) => j.state !== "completed" && j.state !== "cancelled");
  queueEmpty.classList.toggle("hidden", queueJobs.length > 0);
  queueList.innerHTML = "";

  queueJobs.forEach((job) => {
    const card = document.createElement("article");
    card.className = `job-card ${job.state}`;

    const stateLabel =
      job.state === "running" ? "運算中" : job.state === "queued" ? "排隊中" : "失敗";
    const qualityLabel = job.quality === "fast" ? "⚡ LTX 快速" : "🎬 CogVideoX-5B";
    const modeLabel = job.mode === "t2v" ? "T2V" : "I2V";

    const showEn =
      job.enhanced_prompt && job.enhanced_prompt.trim() !== job.prompt.trim();

    card.innerHTML = `
      <div class="job-top">
        <div class="badge-row">
          <span class="tag ${job.state}">${stateLabel}</span>
          <span class="tag">${modeLabel}</span>
          <span class="tag">${qualityLabel}</span>
          <span class="tag">${escapeHtml(job.aspect_ratio)}</span>
        </div>
        ${
          job.state === "queued"
            ? `<button class="text-btn" data-cancel="${job.id}" type="button">取消</button>`
            : job.state === "failed"
            ? `<button class="text-btn" data-delete="${job.id}" type="button">移除</button>`
            : ""
        }
      </div>
      <p class="job-prompt">${escapeHtml(job.prompt)}</p>
      ${
        showEn
          ? `<p class="job-en-prompt">EN: ${escapeHtml(job.enhanced_prompt)}</p>`
          : ""
      }
      ${
        job.state === "running" || job.state === "queued"
          ? `
        <div class="progress-meta">
          <span>${escapeHtml(job.message || "等待 GPU...")}</span>
          <span>${Math.round(job.progress || 0)}%</span>
        </div>
        <div class="progress-track">
          <div class="progress-fill" style="width: ${Math.max(2, Math.round(job.progress || 0))}%"></div>
        </div>
      `
          : ""
      }
      ${
        job.state === "failed"
          ? `<div class="job-error">${escapeHtml(job.error || "生成失敗")}</div>`
          : ""
      }
    `;
    queueList.appendChild(card);
  });

  queueList.querySelectorAll("[data-cancel]").forEach((btn) => {
    btn.addEventListener("click", () => cancelJob(btn.dataset.cancel));
  });
  queueList.querySelectorAll("[data-delete]").forEach((btn) => {
    btn.addEventListener("click", () => deleteJob(btn.dataset.delete));
  });
}

let renderedGalleryKey = "";
function renderGallery(force = false) {
  const doneJobs = state.jobs.filter((j) => j.state === "completed");
  galleryCount.textContent = `${doneJobs.length} 支影片`;
  galleryEmpty.classList.toggle("hidden", doneJobs.length > 0);

  // Avoid re-rendering DOM video elements while user is playing them unless list changed
  const key = doneJobs.map((j) => `${j.id}:${j.drive_backed_up}`).join("|");
  if (!force && key === renderedGalleryKey) return;
  renderedGalleryKey = key;

  galleryList.innerHTML = "";
  doneJobs.forEach((job) => {
    const card = document.createElement("article");
    card.className = "job-card";
    const qualityLabel = job.quality === "fast" ? "⚡ LTX" : "🎬 CogVideoX-5B";
    const videoUrl = getVideoStreamUrl(job.id);
    const elapsedText =
      job.completed_at && job.started_at ? ` · 耗時 ${Math.round(job.completed_at - job.started_at)}s` : "";

    card.innerHTML = `
      <div class="job-top">
        <div class="badge-row">
          <span class="tag completed">已完成${elapsedText}</span>
          <span class="tag">${qualityLabel}</span>
          <span class="tag">${escapeHtml(job.aspect_ratio)}</span>
          ${job.drive_backed_up ? `<span class="tag drive">☁️ 已存 Drive</span>` : ""}
        </div>
      </div>
      <div class="video-wrap">
        <video controls playsinline loop preload="metadata" src="${videoUrl}"></video>
      </div>
      <p class="job-prompt">${escapeHtml(job.prompt)}</p>
      <div class="gallery-actions">
        <button class="btn-secondary" data-download="${job.id}" data-fname="${escapeHtml(job.filename || `video_${job.id}.mp4`)}" type="button">⬇ 下載 MP4</button>
        <button class="btn-secondary" data-share="${job.id}" data-fname="${escapeHtml(job.filename || `video_${job.id}.mp4`)}" type="button">📤 分享</button>
        <button class="btn-mini" data-delete-done="${job.id}" type="button" title="移除">🗑</button>
      </div>
    `;
    galleryList.appendChild(card);
  });

  galleryList.querySelectorAll("[data-download]").forEach((btn) => {
    btn.addEventListener("click", () => downloadVideo(btn.dataset.download, btn.dataset.fname, btn));
  });
  galleryList.querySelectorAll("[data-share]").forEach((btn) => {
    btn.addEventListener("click", () => shareVideo(btn.dataset.share, btn.dataset.fname, btn));
  });
  galleryList.querySelectorAll("[data-delete-done]").forEach((btn) => {
    btn.addEventListener("click", () => deleteJob(btn.dataset.deleteDone));
  });
}

async function fetchJobs() {
  if (!state.connected || !state.apiUrl) return;
  try {
    const res = await fetch(`${state.apiUrl}/api/jobs`, { headers: getHeaders() });
    if (!res.ok) return;
    const prevCompleted = new Set(state.jobs.filter((j) => j.state === "completed").map((j) => j.id));
    const data = await res.json();
    state.jobs = data.jobs || [];

    // Toast notification when a job newly finishes
    const newlyDone = state.jobs.filter((j) => j.state === "completed" && !prevCompleted.has(j.id));
    if (prevCompleted.size > 0 || state.jobs.length > 0) {
      if (newlyDone.length > 0 && state.tab !== "gallery") {
        showToast("🎉 有新影片生成完成！點下方「作品」查看");
      }
    }
    if (state.tab === "gallery") {
      state.jobs.filter((j) => j.state === "completed").forEach((j) => state.seenCompletedIds.add(j.id));
    }

    updateBadges();
    updateConnectionHeader();
    renderQueue();
    renderGallery();
  } catch {
    // Silent retry on next poll
  }
}

async function submitJob() {
  if (state.isSubmitting) return;
  if (!state.connected) {
    showToast("請先連線至 Google Colab 後端");
    switchTab("status");
    return;
  }

  const prompt = promptInput.value.trim();
  if (!prompt) {
    showToast("請輸入畫面描述（支援中文）");
    promptInput.focus();
    return;
  }
  if (state.mode === "i2v" && !state.selectedFile) {
    showToast("圖片生影片模式請先選擇一張照片");
    return;
  }

  state.isSubmitting = true;
  submitJobBtn.disabled = true;
  submitBtnText.textContent = "送出任務中...";

  const tags = Array.from(state.selectedTags);
  const autoEnhance = autoEnhanceToggle.checked;

  try {
    let res;
    if (state.mode === "t2v") {
      res = await fetch(`${state.apiUrl}/api/jobs/t2v`, {
        method: "POST",
        headers: getHeaders({ "Content-Type": "application/json" }),
        body: JSON.stringify({
          prompt,
          quality: state.quality,
          aspect_ratio: state.aspectRatio,
          style_tags: tags,
          auto_enhance: autoEnhance,
        }),
      });
    } else {
      const fd = new FormData();
      fd.append("prompt", prompt);
      fd.append("quality", state.quality);
      fd.append("aspect_ratio", state.aspectRatio);
      fd.append("style_tags", JSON.stringify(tags));
      fd.append("auto_enhance", String(autoEnhance));
      fd.append("image", state.selectedFile);
      res = await fetch(`${state.apiUrl}/api/jobs/i2v`, {
        method: "POST",
        headers: getHeaders(),
        body: fd,
      });
    }

    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || `送出失敗 (${res.status})`);
    }

    showToast("✅ 已加入佇列！可繼續丟下一個靈感或切換「佇列」查看");
    await fetchJobs();
    switchTab("queue");
  } catch (err) {
    showToast(err.message || "送出任務失敗");
  } finally {
    state.isSubmitting = false;
    submitJobBtn.disabled = false;
    submitBtnText.textContent = "✨ 加入生成佇列";
  }
}

async function cancelJob(jobId) {
  try {
    const res = await fetch(`${state.apiUrl}/api/jobs/${jobId}/cancel`, {
      method: "POST",
      headers: getHeaders(),
    });
    if (res.ok) {
      showToast("已取消排隊任務");
      await fetchJobs();
    }
  } catch {
    showToast("取消失敗");
  }
}

async function deleteJob(jobId) {
  try {
    const res = await fetch(`${state.apiUrl}/api/jobs/${jobId}`, {
      method: "DELETE",
      headers: getHeaders(),
    });
    if (res.ok) {
      showToast("已移除項目");
      renderedGalleryKey = "";
      await fetchJobs();
    }
  } catch {
    showToast("移除失敗");
  }
}

async function downloadVideo(jobId, filename, btn) {
  const orig = btn.textContent;
  btn.textContent = "下載中...";
  btn.disabled = true;
  try {
    const res = await fetch(getVideoStreamUrl(jobId), { headers: getHeaders() });
    if (!res.ok) throw new Error("下載失敗");
    const blob = await res.blob();
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 4000);
    showToast("📥 已開始下載 MP4");
  } catch {
    showToast("下載失敗，請確認 Colab 仍在連線中");
  } finally {
    btn.textContent = orig;
    btn.disabled = false;
  }
}

async function shareVideo(jobId, filename, btn) {
  const orig = btn.textContent;
  btn.textContent = "準備中...";
  btn.disabled = true;
  try {
    const res = await fetch(getVideoStreamUrl(jobId), { headers: getHeaders() });
    if (!res.ok) throw new Error("無法取得影片");
    const blob = await res.blob();
    const file = new File([blob], filename, { type: "video/mp4" });

    if (navigator.canShare && navigator.canShare({ files: [file] })) {
      await navigator.share({
        title: "Colab Video Studio 作品",
        files: [file],
      });
    } else {
      // Fallback to direct download if browser doesn't support Web Share files
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = filename;
      document.body.appendChild(a);
      a.click();
      a.remove();
      setTimeout(() => URL.revokeObjectURL(url), 4000);
      showToast("此瀏覽器不支援原生檔案分享，已改為下載 MP4");
    }
  } catch (err) {
    if (err && err.name !== "AbortError") {
      showToast("分享取消或失敗");
    }
  } finally {
    btn.textContent = orig;
    btn.disabled = false;
  }
}

// Connection & Quota Controls
saveConnectBtn.addEventListener("click", async () => {
  state.apiUrl = normalizeUrl(apiUrlInput.value);
  state.apiToken = apiTokenInput.value.trim();
  localStorage.setItem(STORAGE.apiUrl, state.apiUrl);
  localStorage.setItem(STORAGE.apiToken, state.apiToken);
  saveConnectBtn.textContent = "連線測試中...";
  saveConnectBtn.disabled = true;
  const ok = await fetchHealth(false);
  saveConnectBtn.textContent = "測試並儲存連線";
  saveConnectBtn.disabled = false;
  if (ok) {
    showToast("🎉 Colab 連線成功！");
    await fetchJobs();
    switchTab("create");
  }
});

refreshStatusBtn.addEventListener("click", () => fetchHealth(false));
refreshQueueBtn.addEventListener("click", () => fetchJobs());
submitJobBtn.addEventListener("click", submitJob);

unloadModelBtn.addEventListener("click", async () => {
  if (!state.connected) return showToast("尚未連線至 Colab");
  try {
    const res = await fetch(`${state.apiUrl}/api/unload`, {
      method: "POST",
      headers: getHeaders(),
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || "無法清空");
    }
    showToast("🧹 已釋放 GPU 記憶體");
    await fetchHealth(true);
  } catch (err) {
    showToast(err.message || "釋放失敗");
  }
});

shutdownColabBtn.addEventListener("click", () => {
  if (!state.connected) return showToast("尚未連線至 Colab");
  shutdownModal.classList.remove("hidden");
});
cancelShutdownBtn.addEventListener("click", () => shutdownModal.classList.add("hidden"));
confirmShutdownBtn.addEventListener("click", async () => {
  shutdownModal.classList.add("hidden");
  try {
    await fetch(`${state.apiUrl}/api/shutdown`, {
      method: "POST",
      headers: getHeaders(),
    });
  } catch {
    // Expected if tunnel drops immediately
  }
  state.connected = false;
  state.health = null;
  updateConnectionHeader();
  renderStatusPanel();
  showToast("⏻ 已送出關機指令，Colab 執行階段正在安全釋放！", 4000);
});

// Polling loop (smart: pauses when tab hidden, resumes immediately when user returns on mobile!)
function startPolling() {
  if (state.pollTimer) clearInterval(state.pollTimer);
  state.pollTimer = setInterval(() => {
    if (document.hidden || !state.connected) return;
    const hasActive = state.jobs.some((j) => j.state === "running" || j.state === "queued");
    if (hasActive || state.tab === "queue") {
      fetchJobs();
    }
    if (state.tab === "status") {
      fetchHealth(true);
    }
  }, 2500);
}

document.addEventListener("visibilitychange", async () => {
  if (!document.hidden && state.apiUrl) {
    const ok = await fetchHealth(true);
    if (ok) await fetchJobs();
  }
});

window.addEventListener("online", async () => {
  if (state.apiUrl) {
    const ok = await fetchHealth(true);
    if (ok) await fetchJobs();
  }
});

// Magic Link Auto-Connect (?api=...&token=...)
function applyMagicLink() {
  const params = new URLSearchParams(window.location.search);
  const api = params.get("api");
  const token = params.get("token");
  if (api) {
    state.apiUrl = normalizeUrl(api);
    localStorage.setItem(STORAGE.apiUrl, state.apiUrl);
    if (token !== null) {
      state.apiToken = token.trim();
      localStorage.setItem(STORAGE.apiToken, state.apiToken);
    }
    // Clean URL so token isn't stuck in browser bar
    const cleanUrl = window.location.origin + window.location.pathname;
    window.history.replaceState({}, document.title, cleanUrl);
    return true;
  }
  return false;
}

// Register PWA Service Worker
if ("serviceWorker" in navigator) {
  window.addEventListener("load", () => {
    navigator.serviceWorker.register("./sw.js").catch(() => {});
  });
}

// Init
async function init() {
  renderStyleChips();
  updateRatioHint();
  const fromMagicLink = applyMagicLink();
  apiUrlInput.value = state.apiUrl;
  apiTokenInput.value = state.apiToken;
  updateOfflineBanner();
  startPolling();

  if (state.apiUrl) {
    const ok = await fetchHealth(true);
    if (ok) {
      await fetchJobs();
      state.jobs.filter((j) => j.state === "completed").forEach((j) => state.seenCompletedIds.add(j.id));
      updateBadges();
      if (fromMagicLink) {
        showToast("🎉 已透過一鍵連結自動連線 Colab！");
      }
    }
  }
}

init();
