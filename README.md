<div align="center">

# VeriSight AI — Multimodal Deepfake Detection

**Verify reality in seconds across both Images and Audio on one unified platform.**

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-3.0%2B-000000?style=for-the-badge&logo=flask&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)
![Frontend](https://img.shields.io/badge/UI-Obsidian%20Glassmorphism-6366F1?style=for-the-badge)

</div>

---

## Overview

**VeriSight AI** is a full-stack multimodal deepfake detection platform that combines **computer vision** and **acoustic speech analysis** into a single consumer-friendly web experience backed by a **Flask** inference API.

- **Image Analysis:** Detects AI-generated or manipulated portraits and scenes using a fine-tuned **MobileNetV2** classifier.
- **Audio Analysis:** Detects synthetic or cloned voices using a **40-band MFCC Neural Classifier** with `StandardScaler` normalization and `ffmpeg` format fallback.
- **Unified Web Studio:** One sleek Obsidian Glassmorphism interface with Dark/Light mode toggle, animated scanning states, sample media testing, and plain-English trust insights.

---

## Key Features

### Frontend (`frontend/`)
- **Obsidian Glassmorphism & Dark/Light Mode** — Deep `#09090B` dark mode with animated Indigo/Cyan ambient mesh gradients and a smooth Sun/Moon Light Mode toggle (`#F8FAFC`).
- **Unified Mode Switcher** — Spring-animated segmented toggle to switch seamlessly between **Image Analysis** and **Audio Analysis**.
- **Interactive Media Upload & Sample Testing** — Drag-and-drop with hover glow, built-in mini audio waveform player, and a one-click **Try Sample File** button.
- **Dynamic Scanning Visuals** — Sweeping laser scanline + corner framing brackets for images, and a 20-bar reactive equalizer for audio.
- **Clear Verdict Dashboard** — Animated circular confidence gauge, **Likely Authentic** / **Deepfake Detected** verdict badge, and 3 plain-language insights.

### Backend (`backend/`)
- **Flask REST API with CORS** — Clean endpoints for health checks, image prediction, audio prediction, and auto-routed multimodal prediction.
- **Notebook-Aligned Preprocessing** — Matches exact training pipelines from `notebooks/deepfake_detection.ipynb` and `notebooks/deepfake_audio.ipynb`:
  - EXIF orientation handling + bilinear `128 × 128 × 3` RGB `[0, 255]` tensor formatting for images.
  - `22,050 Hz` mono loading over the first `3.0s`, 40 mean MFCC extraction, and `StandardScaler` transformation for audio (with `ffmpeg` decoding fallback for `.mp3`, `.m4a`, `.webm`, `.ogg`, etc.).
- **Structured Validation & Error Handling** — Clean JSON errors (`400`, `413`, `415`, `500`) for missing, empty, oversized, silent, ultra-short, or corrupted files.

---

## Model Specifications

| Modality | Model Artifact | Input Pipeline | Benchmark Test Accuracy |
| :--- | :--- | :--- | :---: |
| **Image** | `models/deepfake_model.keras` | MobileNetV2 + GlobalAvgPool + Dense(128) + Softmax(2) on `128×128×3` RGB | **75.02%** *(4,324 test images)* |
| **Audio** | `models/audio_deepfake_model.keras` + `models/audio_scaler.pkl` | 40 Mean MFCCs (`3.0s` @ `22.05 kHz`) → `StandardScaler` → Dense(128, 64, 2) | **98.63%** *(800 test clips)* |

---

## Project Structure

```text
multimodal-deepfake-detection/
├── backend/
│   ├── app.py                   # Flask REST API server & static frontend host
│   ├── model_service.py         # Model loading, validation & inference pipeline
│   └── requirements.txt         # Python backend dependencies
├── frontend/
│   ├── index.html               # VeriSight AI web interface
│   ├── css/
│   │   └── styles.css           # Obsidian Glassmorphism + Light Mode styling
│   ├── js/
│   │   ├── api.js               # Backend client with standalone fallback
│   │   ├── audio-tools.js       # Waveform mini-player & sample media generators
│   │   └── app.js               # Detection studio state machine & animations
│   ├── package.json             # `npm run dev` script
│   └── dev-server.mjs           # Zero-dependency local Node dev server
├── models/
│   ├── deepfake_model.keras     # Trained image deepfake detection model
│   ├── audio_deepfake_model.keras # Trained audio deepfake detection model
│   └── audio_scaler.pkl         # Fitted StandardScaler for audio MFCCs
├── notebooks/
│   ├── deepfake_detection.ipynb # Image model training & evaluation notebook
│   └── deepfake_audio.ipynb     # Audio model training & evaluation notebook
├── .gitignore
└── README.md
```

---

## Getting Started

### Prerequisites
- **Python 3.10+** (tested on Python 3.13)
- **Node.js 18+** *(optional, for running the frontend dev server separately)*
- **FFmpeg** *(optional, recommended for `.mp3`, `.m4a`, and `.webm` audio decoding)*

### 1. Clone the Repository
```bash
git clone https://github.com/Lalitmohan6376/multimodal-deepfake-detection.git
cd multimodal-deepfake-detection
```

### 2. Install Backend Dependencies
```bash
pip install -r backend/requirements.txt
```

### 3. Run the Application

#### Option A — Single Server (Flask serves both API & Frontend)
```bash
python backend/app.py
```
Open **`http://127.0.0.1:5000`** in your browser.

#### Option B — Separate Backend & Frontend Terminals
**Terminal 1 (Flask Backend):**
```bash
python backend/app.py
```
**Terminal 2 (Frontend Dev Server):**
```bash
cd frontend
npm run dev
```
Open **`http://127.0.0.1:5173`** in your browser.

---

## API Reference

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Returns model readiness, TensorFlow version, and supported formats |
| `POST` | `/api/predict/image` | Accepts multipart `file` (`jpg`, `jpeg`, `png`, `webp`, `bmp`, `tiff`) |
| `POST` | `/api/predict/audio` | Accepts multipart `file` (`wav`, `mp3`, `ogg`, `flac`, `m4a`, `aac`, `webm`, `opus`) |
| `POST` | `/api/predict` | Unified endpoint with optional `mode=image\|audio\|auto` |

### Sample Prediction Response
```json
{
  "status": "success",
  "media_type": "audio",
  "prediction": "REAL",
  "label": "Real",
  "is_fake": false,
  "confidence": 98.42,
  "probabilities": {
    "fake": 1.58,
    "real": 98.42
  },
  "inference_ms": 14.6
}
```

---

## Privacy & Security
Uploaded files are processed in memory or ephemeral temporary buffers only during active inference and are removed immediately after prediction.
