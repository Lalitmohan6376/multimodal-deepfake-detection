/**
 * VeriSight AI — Consumer-Facing Deepfake Detection UI Controller
 */
(function () {
  const IMAGE_EXTS = new Set(["jpg", "jpeg", "png", "webp"]);
  const AUDIO_EXTS = new Set(["mp3", "wav", "m4a", "ogg", "flac", "webm"]);
  const MAX_IMAGE_MB = 25;
  const MAX_AUDIO_MB = 30;
  const THEME_KEY = "verisight_theme_pref";

  const MODE_META = {
    image: {
      headline: "Drop your image here, or browse",
      formats: "Supports JPG, PNG, WEBP up to 25 MB",
      scanLines: [
        "Analyzing facial micro-textures...",
        "Checking lighting consistency...",
        "Verifying authenticity...",
      ],
    },
    audio: {
      headline: "Drop your audio clip here, or browse",
      formats: "Supports MP3, WAV, M4A up to 30 MB",
      scanLines: [
        "Inspecting vocal frequencies...",
        "Detecting synthetic cadence...",
        "Verifying voice authenticity...",
      ],
    },
  };

  const INSIGHTS = {
    image: {
      real: [
        "Natural skin texture & lighting shadows",
        "Consistent facial symmetry & edge detail",
        "Organic camera grain preserved across regions",
      ],
      fake: [
        "Subtle facial boundary blending detected",
        "Inconsistent shadow & highlight falloff",
        "Synthetic surface smoothness identified",
      ],
    },
    audio: {
      real: [
        "Natural vocal breath & pitch variation",
        "Consistent room acoustics throughout clip",
        "Organic human speech rhythm preserved",
      ],
      fake: [
        "Unnatural vocal pitch uniformity detected",
        "Synthetic speech cadence markers found",
        "Missing natural micro-breath transitions",
      ],
    },
  };

  const el = {
    themeToggleBtn: document.getElementById("themeToggleBtn"),
    segmentedControl: document.getElementById("segmentedControl"),
    tabImage: document.getElementById("tabImage"),
    tabAudio: document.getElementById("tabAudio"),

    inlineErrorBanner: document.getElementById("inlineErrorBanner"),
    inlineErrorText: document.getElementById("inlineErrorText"),
    closeErrorBtn: document.getElementById("closeErrorBtn"),

    stateIdle: document.getElementById("stateIdle"),
    statePreview: document.getElementById("statePreview"),
    stateScanning: document.getElementById("stateScanning"),
    stateResult: document.getElementById("stateResult"),

    dropzone: document.getElementById("dropzone"),
    imageFileInput: document.getElementById("imageFileInput"),
    audioFileInput: document.getElementById("audioFileInput"),
    idleIconImage: document.getElementById("idleIconImage"),
    idleIconAudio: document.getElementById("idleIconAudio"),
    dropzoneHeadline: document.getElementById("dropzoneHeadline"),
    dropzoneFormats: document.getElementById("dropzoneFormats"),
    browseBtn: document.getElementById("browseBtn"),
    trySampleBtn: document.getElementById("trySampleBtn"),

    previewFileName: document.getElementById("previewFileName"),
    previewFileSize: document.getElementById("previewFileSize"),
    removeFileBtn: document.getElementById("removeFileBtn"),
    imagePreviewBox: document.getElementById("imagePreviewBox"),
    imagePreviewEl: document.getElementById("imagePreviewEl"),
    audioPreviewBox: document.getElementById("audioPreviewBox"),
    audioPlayBtn: document.getElementById("audioPlayBtn"),
    iconPlay: document.getElementById("iconPlay"),
    iconPause: document.getElementById("iconPause"),
    previewWaveformCanvas: document.getElementById("previewWaveformCanvas"),
    audioTimeText: document.getElementById("audioTimeText"),
    analyzeBtn: document.getElementById("analyzeBtn"),

    scanImageStage: document.getElementById("scanImageStage"),
    scanImagePreviewEl: document.getElementById("scanImagePreviewEl"),
    scanAudioStage: document.getElementById("scanAudioStage"),
    scanStatusText: document.getElementById("scanStatusText"),

    resultHeroCard: document.getElementById("resultHeroCard"),
    scoreRingArc: document.getElementById("scoreRingArc"),
    scoreNumber: document.getElementById("scoreNumber"),
    scoreSublabel: document.getElementById("scoreSublabel"),
    verdictBadge: document.getElementById("verdictBadge"),
    verdictTitle: document.getElementById("verdictTitle"),
    verdictDescription: document.getElementById("verdictDescription"),
    insightsGrid: document.getElementById("insightsGrid"),
    scanAnotherBtn: document.getElementById("scanAnotherBtn"),
  };

  const state = {
    mode: "image",
    viewState: "idle",
    file: null,
    imageUrl: null,
    scanCycleId: null,
  };

  const audioPlayer = new window.MediaTools.MiniAudioPlayer(
    el.previewWaveformCanvas,
    el.audioTimeText,
    el.audioPlayBtn,
    el.iconPlay,
    el.iconPause
  );

  function init() {
    initTheme();
    bindEvents();
    applyMode("image");
    setViewState("idle");
  }

  // ==================== Theme Toggle ====================
  function initTheme() {
    const saved = localStorage.getItem(THEME_KEY);
    const theme = saved === "light" ? "light" : "dark";
    document.documentElement.setAttribute("data-theme", theme);
  }

  function toggleTheme() {
    const current = document.documentElement.getAttribute("data-theme") || "dark";
    const next = current === "dark" ? "light" : "dark";
    document.documentElement.setAttribute("data-theme", next);
    localStorage.setItem(THEME_KEY, next);
  }

  // ==================== Event Bindings ====================
  function bindEvents() {
    el.themeToggleBtn.addEventListener("click", toggleTheme);

    el.tabImage.addEventListener("click", () => switchMode("image"));
    el.tabAudio.addEventListener("click", () => switchMode("audio"));
    el.closeErrorBtn.addEventListener("click", hideError);

    el.browseBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      openFilePicker();
    });

    el.dropzone.addEventListener("click", () => openFilePicker());
    el.dropzone.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        openFilePicker();
      }
    });

    el.trySampleBtn.addEventListener("click", async (e) => {
      e.stopPropagation();
      hideError();
      const sampleFile =
        state.mode === "image"
          ? await window.MediaTools.createSampleImageFile()
          : window.MediaTools.createSampleAudioFile();
      loadSelectedFile(sampleFile, state.mode);
    });

    el.imageFileInput.addEventListener("change", (e) => {
      if (e.target.files?.[0]) loadSelectedFile(e.target.files[0], "image");
      e.target.value = "";
    });

    el.audioFileInput.addEventListener("change", (e) => {
      if (e.target.files?.[0]) loadSelectedFile(e.target.files[0], "audio");
      e.target.value = "";
    });

    ["dragenter", "dragover"].forEach((evt) => {
      el.dropzone.addEventListener(evt, (e) => {
        e.preventDefault();
        e.stopPropagation();
        el.dropzone.classList.add("drag-over");
      });
    });

    ["dragleave", "drop"].forEach((evt) => {
      el.dropzone.addEventListener(evt, (e) => {
        e.preventDefault();
        e.stopPropagation();
        el.dropzone.classList.remove("drag-over");
      });
    });

    el.dropzone.addEventListener("drop", (e) => {
      const file = e.dataTransfer?.files?.[0];
      if (!file) return;
      const detected = detectModality(file);
      if (detected && detected !== state.mode) {
        applyMode(detected);
      }
      loadSelectedFile(file, detected || state.mode);
    });

    el.removeFileBtn.addEventListener("click", resetStudio);
    el.scanAnotherBtn.addEventListener("click", resetStudio);
    el.analyzeBtn.addEventListener("click", startVerification);
  }

  function openFilePicker() {
    if (state.mode === "image") el.imageFileInput.click();
    else el.audioFileInput.click();
  }

  // ==================== Mode & State Transitions ====================
  function switchMode(nextMode) {
    if (state.viewState === "scanning" || nextMode === state.mode) return;
    hideError();
    clearFileData();
    applyMode(nextMode);
    setViewState("idle");
  }

  function applyMode(mode) {
    state.mode = mode;
    el.segmentedControl.dataset.active = mode;
    el.tabImage.classList.toggle("active", mode === "image");
    el.tabAudio.classList.toggle("active", mode === "audio");
    el.tabImage.setAttribute("aria-selected", String(mode === "image"));
    el.tabAudio.setAttribute("aria-selected", String(mode === "audio"));

    const cfg = MODE_META[mode];
    el.dropzoneHeadline.textContent = cfg.headline;
    el.dropzoneFormats.textContent = cfg.formats;
    el.idleIconImage.classList.toggle("hidden", mode !== "image");
    el.idleIconAudio.classList.toggle("hidden", mode !== "audio");
  }

  function setViewState(next) {
    state.viewState = next;
    el.stateIdle.classList.toggle("hidden", next !== "idle");
    el.statePreview.classList.toggle("hidden", next !== "preview");
    el.stateScanning.classList.toggle("hidden", next !== "scanning");
    el.stateResult.classList.toggle("hidden", next !== "result");
  }

  // ==================== File Selection ====================
  function detectModality(file) {
    const ext = getExtension(file.name);
    if (IMAGE_EXTS.has(ext) || file.type.startsWith("image/")) return "image";
    if (AUDIO_EXTS.has(ext) || file.type.startsWith("audio/")) return "audio";
    return null;
  }

  function loadSelectedFile(file, mode) {
    hideError();
    const ext = getExtension(file.name);
    const allowed = mode === "image" ? IMAGE_EXTS : AUDIO_EXTS;
    const maxMb = mode === "image" ? MAX_IMAGE_MB : MAX_AUDIO_MB;

    if (!allowed.has(ext) && !(mode === "image" && file.type.startsWith("image/")) && !(mode === "audio" && file.type.startsWith("audio/"))) {
      showError(
        mode === "image"
          ? "Please upload a supported image file (JPG, PNG, or WEBP)."
          : "Please upload a supported audio file (MP3, WAV, or M4A)."
      );
      return;
    }

    if (file.size === 0) {
      showError("This file appears to be empty. Please choose another file.");
      return;
    }

    if (file.size > maxMb * 1024 * 1024) {
      showError(`File size must be under ${maxMb} MB for quick verification.`);
      return;
    }

    clearFileData();
    state.file = file;
    el.previewFileName.textContent = file.name;
    el.previewFileSize.textContent = formatSize(file.size);

    if (mode === "image") {
      state.imageUrl = URL.createObjectURL(file);
      el.imagePreviewEl.src = state.imageUrl;
      el.scanImagePreviewEl.src = state.imageUrl;
      el.imagePreviewBox.classList.remove("hidden");
      el.audioPreviewBox.classList.add("hidden");
    } else {
      el.imagePreviewBox.classList.add("hidden");
      el.audioPreviewBox.classList.remove("hidden");
      audioPlayer.load(file);
    }

    setViewState("preview");
  }

  function clearFileData() {
    audioPlayer.reset();
    if (state.imageUrl) {
      URL.revokeObjectURL(state.imageUrl);
      state.imageUrl = null;
    }
    el.imagePreviewEl.removeAttribute("src");
    el.scanImagePreviewEl.removeAttribute("src");
    state.file = null;
  }

  function resetStudio() {
    stopScanCopyCycle();
    hideError();
    clearFileData();
    setViewState("idle");
  }

  // ==================== Verification & Scanning Flow ====================
  async function startVerification() {
    if (!state.file || state.viewState === "scanning") return;
    hideError();
    audioPlayer.reset();

    const mode = state.mode;
    el.scanImageStage.classList.toggle("hidden", mode !== "image");
    el.scanAudioStage.classList.toggle("hidden", mode !== "audio");
    setViewState("scanning");
    startScanCopyCycle(mode);

    const minVisualScanMs = 1900;
    const startTime = performance.now();

    try {
      const result = await window.VeriSightAPI.analyze(mode, state.file);
      const elapsed = performance.now() - startTime;
      if (elapsed < minVisualScanMs) {
        await new Promise((r) => setTimeout(r, minVisualScanMs - elapsed));
      }
      stopScanCopyCycle();
      renderVerdict(mode, result);
    } catch (err) {
      stopScanCopyCycle();
      setViewState("preview");
      if (mode === "audio" && state.file) {
        audioPlayer.load(state.file);
      }
      showError(err?.message || "We couldn't analyze this file. Please try another file.");
    }
  }

  function startScanCopyCycle(mode) {
    stopScanCopyCycle();
    const lines = MODE_META[mode].scanLines;
    let idx = 0;
    el.scanStatusText.textContent = lines[0];
    state.scanCycleId = setInterval(() => {
      idx = (idx + 1) % lines.length;
      el.scanStatusText.textContent = lines[idx];
    }, 680);
  }

  function stopScanCopyCycle() {
    if (state.scanCycleId) {
      clearInterval(state.scanCycleId);
      state.scanCycleId = null;
    }
  }

  // ==================== Verdict Reveal ====================
  function renderVerdict(mode, result) {
    const isFake = Boolean(result?.is_fake);
    const score = Math.round(Number(result?.confidence || 90));

    el.resultHeroCard.classList.remove("is-real", "is-fake");
    el.resultHeroCard.classList.add(isFake ? "is-fake" : "is-real");

    el.verdictBadge.textContent = isFake ? "Deepfake Detected" : "Likely Authentic";
    el.scoreSublabel.textContent = isFake ? "Synthetic" : "Authentic";

    if (isFake) {
      el.verdictTitle.textContent =
        mode === "image" ? "Signs of AI Image Manipulation" : "Signs of Synthetic Voice Cloning";
      el.verdictDescription.textContent =
        mode === "image"
          ? "Our visual check detected artificial generation patterns in this image."
          : "Our voice check detected synthetic speech patterns in this audio clip.";
    } else {
      el.verdictTitle.textContent =
        mode === "image" ? "Natural Visual Characteristics" : "Natural Human Voice Patterns";
      el.verdictDescription.textContent =
        mode === "image"
          ? "This image shows consistent lighting, texture, and authentic visual detail."
          : "This recording exhibits natural vocal warmth, breath, and human cadence.";
    }

    // Render 3 plain-English insights
    const list = INSIGHTS[mode][isFake ? "fake" : "real"];
    const iconSvg = isFake
      ? `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" width="12" height="12"><line x1="12" y1="8" x2="12" y2="13"/><circle cx="12" cy="16.5" r="0.8" fill="currentColor"/></svg>`
      : `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.6" width="12" height="12"><polyline points="20 6 9 17 4 12"/></svg>`;

    el.insightsGrid.innerHTML = list
      .map(
        (text) => `
      <div class="insight-pill-card">
        <span class="insight-dot ${isFake ? "fake" : "real"}">${iconSvg}</span>
        <span>${text}</span>
      </div>`
      )
      .join("");

    setViewState("result");

    // Animate circular confidence ring from 0% to final score (r=56 -> circumference = 351.86)
    const circumference = 351.86;
    el.scoreRingArc.style.strokeDashoffset = String(circumference);
    requestAnimationFrame(() => {
      const offset = circumference * (1 - Math.min(100, Math.max(0, score)) / 100);
      el.scoreRingArc.style.strokeDashoffset = offset.toFixed(2);
    });
    animateCount(el.scoreNumber, score);
  }

  function animateCount(node, target) {
    const duration = 850;
    const start = performance.now();
    function frame(now) {
      const p = Math.min(1, (now - start) / duration);
      const eased = 1 - Math.pow(1 - p, 3);
      node.textContent = `${Math.round(target * eased)}%`;
      if (p < 1) requestAnimationFrame(frame);
      else node.textContent = `${target}%`;
    }
    requestAnimationFrame(frame);
  }

  // ==================== Helpers ====================
  function showError(msg) {
    el.inlineErrorText.textContent = msg;
    el.inlineErrorBanner.classList.remove("hidden");
  }

  function hideError() {
    el.inlineErrorBanner.classList.add("hidden");
  }

  function getExtension(name = "") {
    const idx = name.lastIndexOf(".");
    return idx >= 0 ? name.slice(idx + 1).toLowerCase() : "";
  }

  function formatSize(bytes) {
    if (!bytes) return "0 KB";
    if (bytes < 1024 * 1024) return `${Math.max(1, Math.round(bytes / 1024))} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  }

  init();
})();
