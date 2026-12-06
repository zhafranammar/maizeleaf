(() => {
  const dataEl = document.getElementById("performance-chart-data");
  if (!dataEl || typeof Chart === "undefined") return;

  const chartData = JSON.parse(dataEl.textContent);
  const models = chartData.models || [];
  const classes = chartData.classes || [];

  const FOREST = "#14532D";
  const LEAF = "#15803D";
  const GOLD = "#EAB308";
  const GOLD_DARK = "#CA8A04";
  const SAGE = "rgba(20, 83, 45, 0.72)";
  const GRID_COLOR = "#e2e8f0";

  Chart.defaults.font.family = 'ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif';
  Chart.defaults.color = "#475569";

  const modelLabels = models.map((m) => m.model);

  const accCanvas = document.getElementById("chart-accuracy-f1");
  if (accCanvas) {
    new Chart(accCanvas, {
      type: "bar",
      data: {
        labels: modelLabels,
        datasets: [
          {
            label: "Akurasi Uji (%)",
            data: models.map((m) => +(m.accuracy * 100).toFixed(2)),
            backgroundColor: FOREST,
            borderRadius: 3,
          },
          {
            label: "Macro F1 Uji (%)",
            data: models.map((m) => +(m.f1 * 100).toFixed(2)),
            backgroundColor: GOLD,
            borderRadius: 3,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        scales: {
          y: {
            min: 80,
            max: 100,
            grid: { color: GRID_COLOR },
            ticks: { callback: (v) => `${v}%` },
          },
          x: { grid: { display: false } },
        },
        plugins: {
          legend: { position: "bottom", labels: { boxWidth: 12, padding: 14 } },
        },
      },
    });
  }

  const paramCanvas = document.getElementById("chart-parameters");
  if (paramCanvas) {
    new Chart(paramCanvas, {
      type: "bar",
      data: {
        labels: modelLabels,
        datasets: [
          {
            label: "Parameter (Juta)",
            data: models.map((m) => +(m.parameters / 1_000_000).toFixed(2)),
            backgroundColor: models.map((m) => (m.model === "EfficientNet-B0" ? GOLD : SAGE)),
            borderRadius: 3,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        scales: {
          y: {
            beginAtZero: true,
            grid: { color: GRID_COLOR },
            ticks: { callback: (v) => `${v}M` },
          },
          x: { grid: { display: false } },
        },
        plugins: {
          legend: { display: false },
          tooltip: {
            callbacks: {
              label: (ctx) => `${ctx.parsed.y.toFixed(2)} juta parameter`,
            },
          },
        },
      },
    });
  }

  const latencyCanvas = document.getElementById("chart-latency-training");
  if (latencyCanvas) {
    new Chart(latencyCanvas, {
      type: "bar",
      data: {
        labels: modelLabels,
        datasets: [
          {
            label: "Latensi Riset (ms)",
            data: models.map((m) => +m.latency_ms.toFixed(2)),
            backgroundColor: LEAF,
            borderRadius: 3,
            yAxisID: "yLatency",
          },
          {
            label: "Durasi Pelatihan (d)",
            data: models.map((m) => +m.training_seconds.toFixed(1)),
            backgroundColor: GOLD,
            borderRadius: 3,
            yAxisID: "yTrain",
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        scales: {
          yLatency: {
            type: "linear",
            position: "left",
            beginAtZero: true,
            grid: { color: GRID_COLOR },
            title: { display: true, text: "Latensi (ms)" },
          },
          yTrain: {
            type: "linear",
            position: "right",
            beginAtZero: true,
            grid: { drawOnChartArea: false },
            title: { display: true, text: "Waktu Latih (d)" },
          },
          x: { grid: { display: false } },
        },
        plugins: {
          legend: { position: "bottom", labels: { boxWidth: 12, padding: 14 } },
        },
      },
    });
  }

  const distCanvas = document.getElementById("chart-distribution");
  if (distCanvas) {
    new Chart(distCanvas, {
      type: "bar",
      data: {
        labels: classes.map((c) => c.label.replace(/_/g, " ")),
        datasets: [
          {
            label: "Jumlah Sampel Holdout",
            data: classes.map((c) => c.support_int),
            backgroundColor: classes.map((c) => (c.label === "Gray_Leaf_Spot" ? GOLD_DARK : FOREST)),
            borderRadius: 3,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        scales: {
          y: {
            beginAtZero: true,
            grid: { color: GRID_COLOR },
            ticks: { precision: 0 },
          },
          x: { grid: { display: false } },
        },
        plugins: {
          legend: { display: false },
          tooltip: {
            callbacks: {
              label: (ctx) => `${ctx.parsed.y} gambar holdout`,
            },
          },
        },
      },
    });
  }

  // Lightbox modal for inspecting research figures
  const modal = document.getElementById("figure-modal");
  const modalImg = document.getElementById("figure-modal-img");
  const modalCaption = document.getElementById("figure-modal-caption");
  const modalClose = document.getElementById("figure-modal-close");

  function closeModal() {
    modal.classList.add("hidden");
    modalImg.removeAttribute("src");
  }

  document.querySelectorAll(".figure-zoom-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      modalImg.src = btn.dataset.src || "";
      modalCaption.textContent = btn.dataset.caption || "";
      modal.classList.remove("hidden");
    });
  });

  if (modalClose) modalClose.addEventListener("click", closeModal);
  if (modal) {
    modal.addEventListener("click", (e) => {
      if (e.target === modal) closeModal();
    });
  }
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && modal && !modal.classList.contains("hidden")) {
      closeModal();
    }
  });
})();
