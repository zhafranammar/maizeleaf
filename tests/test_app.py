"""Automated test suite for MaizeVision."""

from __future__ import annotations

import base64
from io import BytesIO
from pathlib import Path
import sys

import pytest
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app import APPROVED_RESEARCH_ASSETS, MAX_UPLOAD_BYTES, create_app  # noqa: E402


@pytest.fixture(scope="module")
def client():
    flask_app = create_app()
    flask_app.config["TESTING"] = True
    with flask_app.test_client() as test_client:
        yield test_client


def _make_image_bytes(fmt: str = "JPEG", size: tuple[int, int] = (224, 224), color=(42, 130, 52)) -> BytesIO:
    buf = BytesIO()
    Image.new("RGB", size, color=color).save(buf, format=fmt)
    buf.seek(0)
    return buf


def test_health_endpoint(client):
    resp = client.get("/api/health")
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["status"] == "ok"
    assert data["model_loaded"] is True
    assert data["architecture"] == "EfficientNet-B0"
    assert data["provider"] == "CPUExecutionProvider"
    assert data["classes"] == ["Blight", "Common_Rust", "Gray_Leaf_Spot", "Healthy"]


def test_index_page_renders(client):
    resp = client.get("/")
    assert resp.status_code == 200
    html = resp.get_data(as_text=True)
    assert "MaizeVision" in html
    assert "Deteksi Penyakit Daun Jagung" in html
    assert "Analisis Gambar" in html
    assert "Master's Final Project" not in html
    assert "2026 Zhafran" in html
    assert "heatmap-btn" not in html
    assert "heatmap-base-image" in html
    assert "heatmap-overlay" in html
    assert "heatmap-opacity" in html
    assert html.index('id="state-success"') < html.index('id="heatmap-overlay"')
    assert "#14532D" in html
    assert "kepastian diagnosis" in html.lower()
    assert "tidak dapat menolak" in html.lower()


def test_performance_page_renders_real_metrics(client):
    resp = client.get("/performance")
    assert resp.status_code == 200
    html = resp.get_data(as_text=True)
    assert "Performa Model" in html
    assert "96.18%" in html
    assert "0.9503" in html
    assert "0.9696" in html
    assert "4,012,672" in html
    assert "Simple CNN" in html
    assert "AlexNet" in html
    assert "VGG16" in html
    assert "EfficientNet-B0" in html
    assert "previously inspected exploratory holdout" in html
    assert "Visualisasi Riset Offline" in html
    assert "bukan di server CPU Flask ONNX Runtime ini" in html


def test_research_assets_allowlist(client):
    for filename in APPROVED_RESEARCH_ASSETS:
        resp = client.get(f"/research-assets/{filename}")
        assert resp.status_code == 200
        assert len(resp.data) > 0

    for blocked in ("metrics.csv", "config.json", "efficientnet_b0_predictions.csv", "../app.py", "unknown.png"):
        resp = client.get(f"/research-assets/{blocked}")
        assert resp.status_code == 404


@pytest.mark.parametrize("fmt,ext", [("JPEG", "jpg"), ("PNG", "png"), ("WEBP", "webp")])
def test_predict_valid_images(client, fmt, ext):
    img_buf = _make_image_bytes(fmt=fmt)
    resp = client.post(
        "/api/predict",
        data={"image": (img_buf, f"leaf.{ext}")},
        content_type="multipart/form-data",
    )
    assert resp.status_code == 200
    data = resp.get_json()
    expected_classes = {"Blight", "Common_Rust", "Gray_Leaf_Spot", "Healthy"}
    assert data["label"] in expected_classes
    assert 0.0 <= data["confidence"] <= 1.0
    assert set(data["scores"].keys()) == expected_classes
    assert pytest.approx(sum(data["scores"].values()), rel=1e-4) == 1.0
    assert data["confidence"] == pytest.approx(data["scores"][data["label"]], rel=1e-6)


def test_predict_missing_file(client):
    resp = client.post("/api/predict", data={}, content_type="multipart/form-data")
    assert resp.status_code == 400
    data = resp.get_json()
    assert "error" in data


def test_predict_empty_filename(client):
    resp = client.post(
        "/api/predict",
        data={"image": (BytesIO(b"123"), "")},
        content_type="multipart/form-data",
    )
    assert resp.status_code == 400
    assert "error" in resp.get_json()


def test_predict_empty_file_bytes(client):
    resp = client.post(
        "/api/predict",
        data={"image": (BytesIO(b""), "empty.jpg")},
        content_type="multipart/form-data",
    )
    assert resp.status_code == 400
    assert "error" in resp.get_json()


def test_predict_invalid_corrupted_file(client):
    resp = client.post(
        "/api/predict",
        data={"image": (BytesIO(b"not-a-valid-image-payload"), "fake.jpg")},
        content_type="multipart/form-data",
    )
    assert resp.status_code == 400
    assert "error" in resp.get_json()


def test_predict_unsupported_format_bmp(client):
    bmp_buf = _make_image_bytes(fmt="BMP")
    resp = client.post(
        "/api/predict",
        data={"image": (bmp_buf, "leaf.bmp")},
        content_type="multipart/form-data",
    )
    assert resp.status_code == 400
    assert "Format gambar tidak didukung" in resp.get_json()["error"]


def test_predict_too_small_dimensions(client):
    tiny_buf = _make_image_bytes(fmt="PNG", size=(8, 8))
    resp = client.post(
        "/api/predict",
        data={"image": (tiny_buf, "tiny.png")},
        content_type="multipart/form-data",
    )
    assert resp.status_code == 400
    assert "terlalu kecil" in resp.get_json()["error"]


def test_predict_oversized_file(client):
    oversized = BytesIO(b"0" * (MAX_UPLOAD_BYTES + 1024))
    resp = client.post(
        "/api/predict",
        data={"image": (oversized, "huge.jpg")},
        content_type="multipart/form-data",
    )
    assert resp.status_code == 413
    data = resp.get_json()
    assert "5 MB" in data["error"]


def test_explain_valid_image_returns_png_heatmap(client):
    img = Image.new("RGB", (224, 224), color=(38, 125, 48))
    # Draw a contrasting lesion-like patch so occlusion produces non-trivial sensitivity
    for x in range(80, 140):
        for y in range(70, 130):
            img.putpixel((x, y), (165, 130, 75))
    buf = BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)

    resp = client.post(
        "/api/explain",
        data={"image": (buf, "leaf.png")},
        content_type="multipart/form-data",
    )
    assert resp.status_code == 200
    data = resp.get_json()
    expected_classes = {"Blight", "Common_Rust", "Gray_Leaf_Spot", "Healthy"}
    assert data["label"] in expected_classes
    assert data["target_class"] == data["label"]
    assert data["method"] == "occlusion_sensitivity"
    assert data["grid_size"] == 8
    assert data["patch_size"] == 56
    assert data["inference_ms"] > 0
    assert data["heatmap_png"].startswith("data:image/png;base64,")

    png_bytes = base64.b64decode(data["heatmap_png"].split(",", 1)[1])
    with Image.open(BytesIO(png_bytes)) as overlay:
        assert overlay.format == "PNG"
        assert overlay.mode == "RGBA"
        assert overlay.size == (224, 224)


def test_explain_custom_and_invalid_target_class(client):
    resp_ok = client.post(
        "/api/explain",
        data={"image": (_make_image_bytes("JPEG"), "leaf.jpg"), "target_class": "Blight"},
        content_type="multipart/form-data",
    )
    assert resp_ok.status_code == 200
    assert resp_ok.get_json()["target_class"] == "Blight"

    resp_bad = client.post(
        "/api/explain",
        data={"image": (_make_image_bytes("JPEG"), "leaf.jpg"), "target_class": "Unknown_Class"},
        content_type="multipart/form-data",
    )
    assert resp_bad.status_code == 400
    assert "target_class tidak dikenal" in resp_bad.get_json()["error"]


def test_explain_missing_file(client):
    resp = client.post("/api/explain", data={}, content_type="multipart/form-data")
    assert resp.status_code == 400
    assert "error" in resp.get_json()
