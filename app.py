"""MaizeVision: Corn Leaf Disease Classification Web Application."""

from __future__ import annotations

import base64
import csv
import importlib.util
import json
import sys
import time
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
from flask import Flask, abort, jsonify, render_template, request, send_from_directory
from PIL import Image, ImageFilter, UnidentifiedImageError
from werkzeug.exceptions import RequestEntityTooLarge

BASE_DIR = Path(__file__).resolve().parent
MAX_UPLOAD_BYTES = 5 * 1024 * 1024  # 5 MB
ALLOWED_IMAGE_FORMATS = frozenset({"JPEG", "PNG", "WEBP"})
MIN_IMAGE_DIM = 16
MAX_IMAGE_DIM = 8192
MAX_IMAGE_PIXELS = 40_000_000

Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS

APPROVED_RESEARCH_ASSETS: dict[str, str] = {
    "comparison.png": "Perbandingan model berdasarkan akurasi, F1, jumlah parameter, dan latensi",
    "efficientnet_b0_confusion.png": "Confusion matrix pengujian holdout EfficientNet-B0",
    "efficientnet_b0_curves.png": "Kurva training & validation loss serta macro F1 EfficientNet-B0",
    "per_class_f1.png": "Perbandingan F1 per kelas pada arsitektur yang dievaluasi",
    "samples.png": "Contoh representatif gambar dataset untuk setiap kelas daun jagung",
    "gradcam.png": "Peta aktivasi Grad-CAM offline (visualisasi riset, bukan inferensi langsung)",
    "errors.png": "Contoh sampel uji holdout yang salah diklasifikasikan untuk analisis kesalahan",
}

DISEASE_INFO: dict[str, dict[str, str]] = {
    "Blight": {
        "display_name": "Hawar Daun Jagung Utara (Blight)",
        "pathogen": "Exserohilum turcicum (patogen jamur)",
        "symptoms": (
            "Bercak memanjang berbentuk elips atau cerutu berwarna hijau keabu-abuan hingga cokelat muda, "
            "umumnya muncul pada daun bawah terlebih dahulu lalu melebar sejajar tepi daun."
        ),
        "guidance": (
            "Referensi edukatif: Pantau kelembapan tajuk bawah, pertimbangkan varietas tahan penyakit, "
            "dan lakukan rotasi tanaman untuk menekan sisa inokulum pada residu tanaman."
        ),
        "severity_tag": "Penyakit Daun Jamur",
    },
    "Common_Rust": {
        "display_name": "Karat Daun Umum (Common Rust)",
        "pathogen": "Puccinia sorghi (patogen jamur)",
        "symptoms": (
            "Pustula kecil berbentuk oval hingga memanjang berwarna cokelat kayu manis bertekstur serbuk "
            "(uredinia) yang tersebar pada permukaan atas dan bawah daun."
        ),
        "guidance": (
            "Referensi edukatif: Berkembang baik pada cuaca sejuk dan lembap; periksa daun bagian tengah "
            "secara berkala dan ikuti panduan agronomi setempat bila pustula menyebar cepat."
        ),
        "severity_tag": "Karat Jamur",
    },
    "Gray_Leaf_Spot": {
        "display_name": "Bercak Daun Kelabu (Gray Leaf Spot)",
        "pathogen": "Cercospora zeae-maydis (patogen jamur)",
        "symptoms": (
            "Lesi sempit berbentuk persegi panjang berwarna cokelat muda hingga kelabu yang dibatasi tegas "
            "oleh tulang daun sejajar, membentuk pola kotak memanjang."
        ),
        "guidance": (
            "Referensi edukatif: Menyukai kondisi lembap hangat berkepanjangan dan pertanaman jagung berulang; "
            "rotasi tanaman serta pemilihan hibrida toleran membantu menekan risiko kehilangan hasil."
        ),
        "severity_tag": "Penyakit Daun Jamur",
    },
    "Healthy": {
        "display_name": "Daun Jagung Sehat (Healthy)",
        "pathogen": "Tidak terdeteksi indikasi patogen",
        "symptoms": (
            "Helai daun berwarna hijau merata dengan tulang daun sejajar yang utuh, tanpa lesi nekrotik, "
            "halo klorosis, maupun pustula jamur."
        ),
        "guidance": (
            "Referensi edukatif: Tetap lakukan pemantauan rutin di setiap fase pertumbuhan karena infeksi awal "
            "atau stres abiotik ringan tetap memerlukan pemeriksaan lapangan."
        ),
        "severity_tag": "Tidak Ada Gejala Penyakit",
    },
}


def resolve_model_dir(base_dir: Path) -> Path:
    """Resolve the directory containing the ONNX model and metadata."""
    for candidate in ("model", "models"):
        path = base_dir / candidate
        if (path / "metadata.json").is_file() and (path / "inference.py").is_file():
            return path
    raise FileNotFoundError(
        f"Could not locate model directory with metadata.json and inference.py under {base_dir}"
    )


def load_corn_classifier(model_dir: Path):
    """Import CornClassifier from the existing model/inference.py and instantiate it once."""
    inference_path = model_dir / "inference.py"
    spec = importlib.util.spec_from_file_location("maizevision_model_inference", inference_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load inference module from {inference_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["maizevision_model_inference"] = module
    spec.loader.exec_module(module)
    return module.CornClassifier(model_dir.resolve())


def load_performance_data(research_dir: Path, model_meta: dict[str, Any]) -> dict[str, Any]:
    """Read actual experiment metrics, config, classification report, and holdout counts."""
    config_path = research_dir / "config.json"
    metrics_path = research_dir / "metrics.csv"
    report_path = research_dir / "efficientnet_b0_classification_report.csv"
    predictions_path = research_dir / "efficientnet_b0_predictions.csv"

    config = json.loads(config_path.read_text(encoding="utf-8"))

    models_metrics: list[dict[str, Any]] = []
    with metrics_path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            models_metrics.append(
                {
                    "model": row["model"],
                    "loss": float(row["loss"]),
                    "accuracy": float(row["accuracy"]),
                    "precision": float(row["precision"]),
                    "recall": float(row["recall"]),
                    "f1": float(row["f1"]),
                    "parameters": int(float(row["parameters"])),
                    "latency_ms": float(row["latency_ms"]),
                    "training_seconds": float(row["training_seconds"]),
                    "best_epoch": int(float(row["best_epoch"])),
                    "val_f1": float(row["val_f1"]),
                }
            )

    selected_arch = model_meta.get("architecture", config.get("deployment_model", "EfficientNet-B0"))
    selected_metrics = next(
        (m for m in models_metrics if m["model"].lower() == selected_arch.lower()),
        models_metrics[-1] if models_metrics else {},
    )

    class_report_classes: list[dict[str, Any]] = []
    class_report_summary: list[dict[str, Any]] = []
    class_names = set(model_meta.get("classes", config.get("classes", [])))

    with report_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            label = (row.get("") or "").strip()
            entry = {
                "label": label,
                "precision": float(row["precision"]),
                "recall": float(row["recall"]),
                "f1_score": float(row["f1-score"]),
                "support": float(row["support"]),
            }
            if label in class_names:
                entry["support_int"] = int(round(entry["support"]))
                class_report_classes.append(entry)
            else:
                class_report_summary.append(entry)

    total_holdout = sum(item["support_int"] for item in class_report_classes)
    misclassified_count = 0
    if predictions_path.is_file():
        with predictions_path.open("r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                if row["actual"] != row["predicted"]:
                    misclassified_count += 1

    return {
        "config": config,
        "models_metrics": models_metrics,
        "selected_metrics": selected_metrics,
        "class_report_classes": class_report_classes,
        "class_report_summary": class_report_summary,
        "total_holdout": total_holdout,
        "misclassified_count": misclassified_count,
        "model_meta": model_meta,
    }


def validate_and_decode_image(raw_bytes: bytes) -> tuple[Image.Image | None, tuple[str, int] | None]:
    """Validate byte size, image format, dimensions, and decode integrity in memory."""
    if not raw_bytes:
        return None, ("Berkas yang diunggah kosong.", 400)

    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        return None, ("Ukuran gambar melebihi batas unggah 5 MB.", 413)

    try:
        with Image.open(BytesIO(raw_bytes)) as probe:
            img_format = (probe.format or "").upper()
            if img_format not in ALLOWED_IMAGE_FORMATS:
                return None, (
                    f"Format gambar tidak didukung ({img_format or 'tidak diketahui'}). "
                    "Silakan unggah gambar JPEG, PNG, atau WebP.",
                    400,
                )

            width, height = probe.size
            if width < MIN_IMAGE_DIM or height < MIN_IMAGE_DIM:
                return None, (
                    f"Dimensi gambar ({width}x{height}) terlalu kecil. "
                    f"Ukuran minimum yang didukung adalah {MIN_IMAGE_DIM}x{MIN_IMAGE_DIM} piksel.",
                    400,
                )
            if width > MAX_IMAGE_DIM or height > MAX_IMAGE_DIM or (width * height) > MAX_IMAGE_PIXELS:
                return None, (
                    f"Dimensi gambar ({width}x{height}) melebihi resolusi maksimum yang didukung "
                    f"({MAX_IMAGE_DIM}x{MAX_IMAGE_DIM} piksel).",
                    400,
                )

            probe.verify()

        decoded = Image.open(BytesIO(raw_bytes))
        decoded.load()
        return decoded, None
    except Image.DecompressionBombError:
        return None, ("Jumlah piksel gambar melebihi batas aman maksimum.", 400)
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError):
        return None, ("Berkas tidak dapat didekode sebagai gambar JPEG, PNG, atau WebP yang valid.", 400)


def _extract_uploaded_image() -> tuple[Image.Image | None, tuple[str, int] | None]:
    """Validate multipart upload field and decode image strictly in memory."""
    if "image" not in request.files:
        return None, ("Tidak ada berkas gambar pada field 'image'.", 400)

    upload = request.files["image"]
    if not upload or not (upload.filename or "").strip():
        return None, ("Belum ada berkas yang dipilih untuk diunggah.", 400)

    raw_bytes = upload.stream.read(MAX_UPLOAD_BYTES + 1)
    return validate_and_decode_image(raw_bytes)


def _colorize_heatmap(normalized_map: np.ndarray) -> str:
    """Convert a [0, 1] 2D sensitivity map into a transparent RGBA PNG data URI."""
    flat = np.clip(normalized_map, 0.0, 1.0).astype(np.float32)
    stops = np.array([0.0, 0.22, 0.52, 0.78, 1.0], dtype=np.float32)
    r = np.interp(flat, stops, [34.0, 250.0, 249.0, 239.0, 220.0])
    g = np.interp(flat, stops, [197.0, 204.0, 115.0, 68.0, 38.0])
    b = np.interp(flat, stops, [94.0, 21.0, 22.0, 68.0, 38.0])
    a = np.interp(flat, stops, [0.0, 85.0, 160.0, 205.0, 230.0])

    rgba = np.stack([r, g, b, a], axis=-1).clip(0, 255).astype(np.uint8)
    overlay = Image.fromarray(rgba, mode="RGBA")
    buf = BytesIO()
    overlay.save(buf, format="PNG", optimize=True)
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def generate_occlusion_heatmap(
    classifier: Any,
    image: Image.Image,
    target_class: str | None = None,
    grid_size: int = 8,
    patch_size: int = 56,
) -> dict[str, Any]:
    """Compute an occlusion sensitivity heatmap for the target class using ONNX Runtime."""
    start_t = time.perf_counter()
    meta = classifier.meta
    input_h, input_w = int(meta["input_size"][0]), int(meta["input_size"][1])
    mean = np.array(meta["mean"], dtype=np.float32)
    std = np.array(meta["std"], dtype=np.float32)
    classes: list[str] = list(meta["classes"])

    resized = image.convert("RGB").resize((input_w, input_h), Image.Resampling.BILINEAR)
    x = np.asarray(resized, dtype=np.float32) / 255.0
    x = (x - mean) / std
    x_chw = np.ascontiguousarray(x.transpose(2, 0, 1))
    x_base = x_chw[None]

    logits_base = classifier.session.run(["logits"], {"image": x_base})[0][0]
    exp_logits = np.exp(logits_base - logits_base.max())
    probs_base = exp_logits / exp_logits.sum()

    if target_class and target_class in classes:
        target_idx = classes.index(target_class)
    else:
        target_idx = int(probs_base.argmax())

    eff_patch = min(patch_size, input_h, input_w)
    ys = np.linspace(0, input_h - eff_patch, grid_size, dtype=int)
    xs = np.linspace(0, input_w - eff_patch, grid_size, dtype=int)
    coords = [(int(y), int(x_pos)) for y in ys for x_pos in xs]

    batch = np.repeat(x_base, len(coords), axis=0)
    for idx, (y, x_pos) in enumerate(coords):
        # 0.0 in normalized tensor space corresponds to neutral dataset mean RGB.
        batch[idx, :, y : y + eff_patch, x_pos : x_pos + eff_patch] = 0.0

    occ_logits_parts: list[np.ndarray] = []
    chunk_size = 32
    for offset in range(0, len(coords), chunk_size):
        chunk = np.ascontiguousarray(batch[offset : offset + chunk_size])
        occ_logits_parts.append(classifier.session.run(["logits"], {"image": chunk})[0])
    occ_logits = np.concatenate(occ_logits_parts, axis=0)

    base_target_logit = float(logits_base[target_idx])
    drops = np.maximum(0.0, base_target_logit - occ_logits[:, target_idx])
    if float(drops.max()) <= 1e-6:
        drops = np.abs(base_target_logit - occ_logits[:, target_idx])

    score_map = np.zeros((input_h, input_w), dtype=np.float32)
    count_map = np.zeros((input_h, input_w), dtype=np.float32)
    for (y, x_pos), drop_val in zip(coords, drops):
        score_map[y : y + eff_patch, x_pos : x_pos + eff_patch] += float(drop_val)
        count_map[y : y + eff_patch, x_pos : x_pos + eff_patch] += 1.0

    raw_map = score_map / np.maximum(count_map, 1.0)
    map_min, map_max = float(raw_map.min()), float(raw_map.max())
    if map_max - map_min > 1e-8:
        norm_map = (raw_map - map_min) / (map_max - map_min)
        blurred = Image.fromarray((norm_map * 255.0).astype(np.uint8), mode="L").filter(
            ImageFilter.GaussianBlur(radius=10)
        )
        smooth_map = np.asarray(blurred, dtype=np.float32) / 255.0
        s_min, s_max = float(smooth_map.min()), float(smooth_map.max())
        if s_max - s_min > 1e-8:
            smooth_map = (smooth_map - s_min) / (s_max - s_min)
    else:
        smooth_map = np.zeros((input_h, input_w), dtype=np.float32)

    heatmap_png = _colorize_heatmap(smooth_map)
    elapsed_ms = round((time.perf_counter() - start_t) * 1000.0, 2)
    pred_idx = int(probs_base.argmax())

    return {
        "label": classes[pred_idx],
        "target_class": classes[target_idx],
        "confidence": float(probs_base[pred_idx]),
        "scores": dict(zip(classes, map(float, probs_base))),
        "method": "occlusion_sensitivity",
        "grid_size": grid_size,
        "patch_size": eff_patch,
        "inference_ms": elapsed_ms,
        "heatmap_png": heatmap_png,
    }


def create_app() -> Flask:
    """Create and configure the MaizeVision Flask application."""
    app = Flask(
        __name__,
        template_folder=str(BASE_DIR / "templates"),
        static_folder=str(BASE_DIR / "static"),
    )
    app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES
    app.json.sort_keys = False

    model_dir = resolve_model_dir(BASE_DIR)
    research_dir = BASE_DIR / "research"
    classifier = load_corn_classifier(model_dir)

    app.extensions["classifier"] = classifier
    app.extensions["research_dir"] = research_dir

    @app.after_request
    def add_security_headers(response):
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "SAMEORIGIN")
        response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
        return response

    @app.errorhandler(RequestEntityTooLarge)
    def handle_file_too_large(_err):
        if request.path.startswith("/api/"):
            return jsonify({"error": "Ukuran gambar melebihi batas unggah 5 MB."}), 413
        return (
            render_template(
                "index.html",
                active_page="detect",
                model_meta=classifier.meta,
                disease_info=DISEASE_INFO,
                max_upload_mb=MAX_UPLOAD_BYTES // (1024 * 1024),
            ),
            413,
        )

    @app.get("/")
    def index():
        return render_template(
            "index.html",
            active_page="detect",
            model_meta=classifier.meta,
            disease_info=DISEASE_INFO,
            max_upload_mb=MAX_UPLOAD_BYTES // (1024 * 1024),
        )

    @app.get("/performance")
    def performance():
        perf_data = load_performance_data(research_dir, classifier.meta)
        return render_template(
            "performance.html",
            active_page="performance",
            approved_assets=APPROVED_RESEARCH_ASSETS,
            **perf_data,
        )

    @app.get("/research-assets/<path:filename>")
    def research_asset(filename: str):
        if filename not in APPROVED_RESEARCH_ASSETS:
            abort(404)
        return send_from_directory(research_dir, filename)

    @app.get("/api/health")
    def api_health():
        return jsonify(
            {
                "status": "ok",
                "model_loaded": True,
                "architecture": classifier.meta.get("architecture"),
                "classes": classifier.meta.get("classes", []),
                "provider": classifier.session.get_providers()[0]
                if hasattr(classifier, "session")
                else "CPUExecutionProvider",
            }
        )

    @app.post("/api/predict")
    def api_predict():
        image, error_info = _extract_uploaded_image()
        if error_info is not None or image is None:
            message, status_code = error_info  # type: ignore[misc]
            return jsonify({"error": message}), status_code

        try:
            with image:
                result = classifier.predict(image)
        except Exception:
            return jsonify({"error": "Inferensi model gagal pada gambar yang diberikan."}), 500

        return jsonify(
            {
                "label": result["label"],
                "confidence": result["confidence"],
                "scores": result["scores"],
                "disclaimer": (
                    "Tingkat kepercayaan model bukan kepastian diagnosis. Input di luar empat kelas "
                    "daun jagung yang didukung tidak dapat ditolak secara andal."
                ),
            }
        )

    @app.post("/api/explain")
    def api_explain():
        image, error_info = _extract_uploaded_image()
        if error_info is not None or image is None:
            message, status_code = error_info  # type: ignore[misc]
            return jsonify({"error": message}), status_code

        requested_class = (request.form.get("target_class") or "").strip() or None
        if requested_class is not None and requested_class not in classifier.meta.get("classes", []):
            return jsonify({"error": f"target_class tidak dikenal: '{requested_class}'."}), 400

        try:
            with image:
                explanation = generate_occlusion_heatmap(
                    classifier,
                    image,
                    target_class=requested_class,
                )
        except Exception:
            return jsonify({"error": "Analisis heatmap gagal pada gambar yang diberikan."}), 500

        explanation["disclaimer"] = (
            "Occlusion sensitivity menyoroti area gambar yang penutupannya menurunkan logit kelas target. "
            "Visualisasi ini bersifat interpretatif, bukan segmentasi penyakit tingkat piksel."
        )
        return jsonify(explanation)

    return app


app = create_app()


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
