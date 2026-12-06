# MaizeVision

**MaizeVision** is a lightweight, responsive Flask web application for corn leaf disease classification using a trained **EfficientNet-B0** ONNX model (`ONNX Runtime CPU`).

Developed as a Master's in Informatics final project at **Universitas Negeri Surabaya**.

## Features

- **Disease Detection (`/`)**:
  - Drag-and-drop image upload, file picker, and mobile camera capture (`capture="environment"`).
  - Image preview, replace, and reset controls.
  - Strictly in-memory image validation (JPEG, PNG, WebP, max 5 MB) and ONNX CPU inference via the existing `CornClassifier` (`model/inference.py`).
  - Displays predicted class (`Blight`, `Common_Rust`, `Gray_Leaf_Spot`, `Healthy`), confidence score, all four softmax probabilities, and educational leaf disease context.
  - Explicit scientific disclaimers: confidence is not diagnostic certainty, and unrelated images cannot be reliably rejected.
- **Model Performance (`/performance`)**:
  - Dynamically loads experiment metrics from `research/metrics.csv`, `research/config.json`, `research/efficientnet_b0_classification_report.csv`, and `research/efficientnet_b0_predictions.csv`.
  - Compares `Simple CNN`, `AlexNet`, `VGG16`, and `EfficientNet-B0` with tables and local Chart.js charts.
  - Displays approved offline research visualizations (confusion matrix, learning curves, per-class F1, sample images, offline Grad-CAM, and error analysis) with explicit holdout and research-environment latency caveats.

## Project Structure

```text
maizevision/
├── app.py
├── model/
│   ├── efficientnet_b0.onnx
│   ├── inference.py
│   ├── metadata.json
│   ├── README.md
│   └── requirements.txt
├── research/
│   ├── config.json
│   ├── metrics.csv
│   ├── efficientnet_b0_classification_report.csv
│   ├── efficientnet_b0_predictions.csv
│   └── *.png
├── static/
│   ├── css/
│   │   ├── app.css
│   │   └── input.css
│   ├── images/
│   │   └── maizevision-mark.svg
│   └── js/
│       ├── detect.js
│       ├── performance.js
│       └── vendor/
│           ├── chart.umd.min.js
│           └── lucide.min.js
├── templates/
│   ├── base.html
│   ├── index.html
│   └── performance.html
├── tests/
│   └── test_app.py
├── .gitignore
├── requirements.txt
└── README.md
```

## Local Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Run the Flask development server:

```bash
python app.py
```

Open `http://127.0.0.1:5000` in your browser.

## Production Deployment (Gunicorn)

```bash
gunicorn --bind 0.0.0.0:8000 --workers 2 --threads 2 --timeout 60 app:app
```

## Running Tests

```bash
pytest -v
```
