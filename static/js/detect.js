(() => {
  const MAX_BYTES = 5 * 1024 * 1024;
  const ALLOWED_TYPES = new Set(["image/jpeg", "image/png", "image/webp"]);

  const dropzone = document.getElementById("dropzone");
  const fileInput = document.getElementById("file-input");
  const cameraInput = document.getElementById("camera-input");
  const browseBtn = document.getElementById("browse-btn");
  const cameraBtn = document.getElementById("camera-btn");

  const previewPanel = document.getElementById("preview-panel");
  const previewImage = document.getElementById("preview-image");
  const fileNameEl = document.getElementById("file-name");
  const fileMetaEl = document.getElementById("file-meta");

  const analyzeBtn = document.getElementById("analyze-btn");
  const replaceBtn = document.getElementById("replace-btn");
  const resetBtn = document.getElementById("reset-btn");

  const heatmapBaseImage = document.getElementById("heatmap-base-image");
  const heatmapOverlay = document.getElementById("heatmap-overlay");
  const heatmapLoadingEl = document.getElementById("heatmap-loading");
  const heatmapErrorEl = document.getElementById("heatmap-error");
  const heatmapErrorMessageEl = document.getElementById("heatmap-error-message");
  const heatmapControlsEl = document.getElementById("heatmap-controls");
  const heatmapVisibilityToggle = document.getElementById("heatmap-visibility-toggle");
  const heatmapOpacitySlider = document.getElementById("heatmap-opacity");
  const heatmapOpacityVal = document.getElementById("heatmap-opacity-val");
  const heatmapMetaEl = document.getElementById("heatmap-meta");

  const stateEmpty = document.getElementById("state-empty");
  const stateLoading = document.getElementById("state-loading");
  const stateError = document.getElementById("state-error");
  const stateSuccess = document.getElementById("state-success");
  const errorMessageEl = document.getElementById("error-message");

  const resultLabelEl = document.getElementById("result-label");
  const resultRawClassEl = document.getElementById("result-raw-class");
  const resultConfidenceEl = document.getElementById("result-confidence");
  const scoresListEl = document.getElementById("scores-list");

  const eduTagEl = document.getElementById("edu-tag");
  const eduPathogenEl = document.getElementById("edu-pathogen");
  const eduSymptomsEl = document.getElementById("edu-symptoms");
  const eduGuidanceEl = document.getElementById("edu-guidance");

  const diseaseInfoScript = document.getElementById("disease-info-data");
  const diseaseInfo = diseaseInfoScript ? JSON.parse(diseaseInfoScript.textContent) : {};

  let selectedFile = null;
  let objectUrl = null;
  let activeHeatmapDataUri = null;
  let heatmapGenerationToken = 0;

  function setPanelState(state) {
    stateEmpty.classList.toggle("hidden", state !== "empty");
    stateLoading.classList.toggle("hidden", state !== "loading");
    stateError.classList.toggle("hidden", state !== "error");
    stateSuccess.classList.toggle("hidden", state !== "success");
  }

  function showError(message) {
    errorMessageEl.textContent = message;
    setPanelState("error");
  }

  function formatBytes(bytes) {
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  }

  function clearObjectUrl() {
    if (objectUrl) {
      URL.revokeObjectURL(objectUrl);
      objectUrl = null;
    }
  }

  function resetHeatmapState() {
    heatmapGenerationToken += 1;
    activeHeatmapDataUri = null;
    heatmapOverlay.classList.add("hidden");
    heatmapOverlay.removeAttribute("src");
    heatmapLoadingEl.classList.add("hidden");
    heatmapErrorEl.classList.add("hidden");
    heatmapControlsEl.classList.add("hidden");
    heatmapVisibilityToggle.checked = true;
    heatmapMetaEl.textContent = "—";
  }

  function syncHeatmapOverlay() {
    const hasHeatmap = Boolean(activeHeatmapDataUri);
    const shouldShow = hasHeatmap && heatmapVisibilityToggle.checked;
    heatmapOverlay.classList.toggle("hidden", !shouldShow);
    const opacityPct = Number(heatmapOpacitySlider.value || 72);
    heatmapOverlay.style.opacity = String(opacityPct / 100);
    heatmapOpacityVal.textContent = `${opacityPct}%`;
  }

  function setActionButtonsDisabled(disabled) {
    analyzeBtn.disabled = disabled;
    replaceBtn.disabled = disabled;
    resetBtn.disabled = disabled;
  }

  function handleFileSelection(file) {
    if (!file) return;

    if (file.size === 0) {
      showError("Berkas yang dipilih kosong.");
      return;
    }
    if (file.size > MAX_BYTES) {
      showError("Ukuran gambar melebihi batas unggah 5 MB.");
      return;
    }
    if (file.type && !ALLOWED_TYPES.has(file.type)) {
      showError(`Format berkas tidak didukung (${file.type}). Silakan pilih gambar JPEG, PNG, atau WebP.`);
      return;
    }

    selectedFile = file;
    resetHeatmapState();
    clearObjectUrl();
    objectUrl = URL.createObjectURL(file);

    previewImage.onload = () => {
      fileMetaEl.textContent = `${previewImage.naturalWidth}×${previewImage.naturalHeight} px · ${formatBytes(file.size)}`;
    };
    previewImage.onerror = () => {
      showError("Pratinjau berkas gambar yang dipilih gagal dimuat.");
    };
    previewImage.src = objectUrl;
    heatmapBaseImage.src = objectUrl;

    fileNameEl.textContent = file.name || "foto-daun.jpg";
    fileMetaEl.textContent = formatBytes(file.size);

    dropzone.classList.add("hidden");
    previewPanel.classList.remove("hidden");
    setPanelState("empty");
  }

  function resetAll() {
    selectedFile = null;
    resetHeatmapState();
    clearObjectUrl();
    fileInput.value = "";
    cameraInput.value = "";
    previewImage.removeAttribute("src");
    heatmapBaseImage.removeAttribute("src");
    previewPanel.classList.add("hidden");
    dropzone.classList.remove("hidden");
    setActionButtonsDisabled(false);
    setPanelState("empty");
  }

  function renderPrediction(data) {
    const info = diseaseInfo[data.label] || {};
    resultLabelEl.textContent = info.display_name || data.label.replace(/_/g, " ");
    resultRawClassEl.textContent = `Kode kelas: ${data.label}`;
    resultConfidenceEl.textContent = `${(data.confidence * 100).toFixed(2)}%`;

    scoresListEl.innerHTML = "";
    const sortedScores = Object.entries(data.scores || {}).sort((a, b) => b[1] - a[1]);

    sortedScores.forEach(([cls, prob]) => {
      const pct = (prob * 100).toFixed(2);
      const isTop = cls === data.label;

      const row = document.createElement("div");
      row.className = "space-y-1";

      const header = document.createElement("div");
      header.className = "flex items-center justify-between text-xs";

      const nameSpan = document.createElement("span");
      nameSpan.className = isTop ? "font-semibold text-[#14532D]" : "text-slate-700";
      nameSpan.textContent = cls.replace(/_/g, " ");

      const pctSpan = document.createElement("span");
      pctSpan.className = isTop ? "font-semibold text-[#14532D] tabular-nums" : "text-slate-600 tabular-nums";
      pctSpan.textContent = `${pct}%`;

      header.appendChild(nameSpan);
      header.appendChild(pctSpan);

      const track = document.createElement("div");
      track.className = "w-full h-2 rounded-sm bg-slate-200/70 overflow-hidden border border-slate-200";

      const fill = document.createElement("div");
      fill.className = isTop ? "h-full mv-bar-top" : "h-full bg-slate-400";
      fill.style.width = `${Math.max(0.5, prob * 100)}%`;

      track.appendChild(fill);
      row.appendChild(header);
      row.appendChild(track);
      scoresListEl.appendChild(row);
    });

    eduTagEl.textContent = info.severity_tag || "Referensi";
    eduPathogenEl.textContent = info.pathogen || "—";
    eduSymptomsEl.textContent = info.symptoms || "—";
    eduGuidanceEl.textContent = info.guidance || "—";

    setPanelState("success");
  }

  async function generateHeatmap(targetClass) {
    if (!selectedFile) return;

    const token = ++heatmapGenerationToken;
    const formData = new FormData();
    formData.append("image", selectedFile);
    if (targetClass) {
      formData.append("target_class", targetClass);
    }

    heatmapLoadingEl.classList.remove("hidden");
    heatmapErrorEl.classList.add("hidden");
    heatmapControlsEl.classList.add("hidden");

    try {
      const response = await fetch("/api/explain", {
        method: "POST",
        body: formData,
      });

      const payload = await response.json().catch(() => null);
      if (token !== heatmapGenerationToken) return;

      if (!response.ok) {
        const msg = payload && payload.error ? payload.error : `Server mengembalikan status ${response.status}.`;
        heatmapErrorMessageEl.textContent = msg;
        heatmapErrorEl.classList.remove("hidden");
        return;
      }

      if (!payload || !payload.heatmap_png) {
        heatmapErrorMessageEl.textContent = "Format respons endpoint heatmap tidak sesuai.";
        heatmapErrorEl.classList.remove("hidden");
        return;
      }

      activeHeatmapDataUri = payload.heatmap_png;
      if (objectUrl) {
        heatmapBaseImage.src = objectUrl;
      }
      heatmapOverlay.src = activeHeatmapDataUri;
      heatmapVisibilityToggle.checked = true;
      heatmapMetaEl.textContent = `${payload.target_class} · ${payload.grid_size}×${payload.grid_size} · ${payload.inference_ms} ms`;
      heatmapControlsEl.classList.remove("hidden");
      syncHeatmapOverlay();
    } catch (_err) {
      if (token !== heatmapGenerationToken) return;
      heatmapErrorMessageEl.textContent = "Terjadi kesalahan jaringan saat menghitung heatmap oklusi.";
      heatmapErrorEl.classList.remove("hidden");
    } finally {
      if (token === heatmapGenerationToken) {
        heatmapLoadingEl.classList.add("hidden");
      }
    }
  }

  async function analyzeSelectedImage() {
    if (!selectedFile) {
      showError("Silakan pilih atau ambil gambar sebelum menganalisis.");
      return;
    }

    const formData = new FormData();
    formData.append("image", selectedFile);

    resetHeatmapState();
    setActionButtonsDisabled(true);
    setPanelState("loading");

    try {
      const response = await fetch("/api/predict", {
        method: "POST",
        body: formData,
      });

      const payload = await response.json().catch(() => null);
      if (!response.ok) {
        const msg = payload && payload.error ? payload.error : `Server mengembalikan status ${response.status}.`;
        showError(msg);
        return;
      }

      if (!payload || !payload.label || typeof payload.confidence !== "number" || !payload.scores) {
        showError("Format respons endpoint prediksi tidak sesuai.");
        return;
      }

      renderPrediction(payload);
      generateHeatmap(payload.label);
    } catch (_err) {
      showError("Terjadi kesalahan jaringan saat menghubungi server prediksi.");
    } finally {
      setActionButtonsDisabled(false);
    }
  }

  browseBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    fileInput.click();
  });

  cameraBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    cameraInput.click();
  });

  dropzone.addEventListener("click", () => fileInput.click());
  dropzone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      fileInput.click();
    }
  });

  dropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropzone.classList.add("border-[#15803D]", "bg-[#DCFCE7]/80");
  });

  dropzone.addEventListener("dragleave", () => {
    dropzone.classList.remove("border-[#15803D]", "bg-[#DCFCE7]/80");
  });

  dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropzone.classList.remove("border-[#15803D]", "bg-[#DCFCE7]/80");
    const file = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
    handleFileSelection(file);
  });

  fileInput.addEventListener("change", () => {
    if (fileInput.files && fileInput.files[0]) {
      handleFileSelection(fileInput.files[0]);
    }
  });

  cameraInput.addEventListener("change", () => {
    if (cameraInput.files && cameraInput.files[0]) {
      handleFileSelection(cameraInput.files[0]);
    }
  });

  heatmapVisibilityToggle.addEventListener("change", syncHeatmapOverlay);
  heatmapOpacitySlider.addEventListener("input", syncHeatmapOverlay);

  replaceBtn.addEventListener("click", () => fileInput.click());
  resetBtn.addEventListener("click", resetAll);
  analyzeBtn.addEventListener("click", analyzeSelectedImage);
})();
