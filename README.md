# 🛡️ ID Shield — AI-Powered Fake ID Card Detection System

**ID Shield** is a complete, locally runnable, multi-signal ID card verification and tampering triage application built for **campus gates, examination halls, and event check-ins**.

It combines **RapidOCR** text extraction, **SQLite** authoritative identity verification, **OpenCV** image forensic indicators, and live **Gemini Vision** multimodal analysis (`google-genai`) inside a professional **Streamlit** dashboard.

> **Important Principle:** ID Shield never treats an AI visual guess or a single image forensic metric as definitive proof of forgery. Authoritative registry conflicts are clearly distinguished from heuristic tampering indicators and probabilistic AI observations. Low-quality or inconclusive scans return **`SUSPICIOUS`** (`Inconclusive`) rather than false `FAKE` verdicts.

---
screen recordings & pictures :https://drive.google.com/drive/folders/1KgxL24o-nYwkxmQpz-oE3MmmVo8eHevT?usp=sharing

## Features

1. **ID Upload & Webcam Capture** — Upload JPG/JPEG/PNG images or capture live via webcam, with one-click synthetic sample cards for testing.
2. **Local OCR (`rapidocr-onnxruntime`)** — Extracts ID number, name, department, institution, role/program, and validity date with bounding boxes and confidence scores (no external Tesseract installation needed).
3. **Authoritative Identity Verification** — Matches extracted fields against a local SQLite registry using normalized ID lookups, fuzzy similarity scoring, expiry checks, and revoked/suspended status enforcement.
4. **Live Visual Inspection (Gemini Vision)** — Uses the official `google-genai` SDK (`gemini-2.5-flash`) to inspect photo edges, text/layout alignment, and visible document anomalies. Gracefully falls back to local mode when no API key is set (zero hardcoded AI results).
5. **OpenCV Image Forensics** — Computes Error Level Analysis (ELA), high-frequency noise consistency, rectangular seam/overlay cues, ORB copy-move repetition, and capture quality metrics with visual heatmaps and region overlays.
6. **Three-Tier Classification** — Returns **`GENUINE`**, **`SUSPICIOUS`**, or **`FAKE`** with composite risk score, confidence level, explainable findings, and recommended gate action.
7. **Dashboard & Reports** — Interactive Plotly analytics, searchable/filterable masked audit history, and downloadable **PDF**, **CSV**, and **JSON** reports.
8. **Security & Privacy** — API keys isolated in `.env`, strict upload validation (magic bytes, MIME, extensions, dimensions, size, decompression-bomb guard, EXIF stripping), parameterized SQL queries, and PII masking in persistent audit logs and exports.

---

## Architecture

```text
Upload / Webcam / Sample
         │
         ▼
Security Validation (magic bytes, size, EXIF strip, SHA-256)
         │
   ┌─────┼─────────┐
   ▼     ▼         ▼
RapidOCR OpenCV   Gemini Vision
   │    Forensics (google-genai)
   ▼     │         │
SQLite   │         │
Registry │         │
   └─────┼─────────┘
         ▼
Explainable Risk Fusion & Guardrails
(GENUINE / SUSPICIOUS / FAKE)
         │
         ▼
Masked SQLite Audit Log + PDF / CSV / JSON Reports
```

---

## Folder Structure

```text
fake_id_/
├── app.py                     # Streamlit entry point & navigation
├── config.py                  # .env loading, limits & forensic thresholds
├── requirements.txt           # Python dependencies
├── .env.example               # Environment variable template
├── .gitignore                 # Excludes .env, SQLite DB, caches
├── README.md                  # Documentation & setup guide
├── src/
│   ├── __init__.py
│   ├── models.py              # Pydantic v2 schemas & masked serialization
│   ├── security.py            # Upload validation, sanitization & PII masking
│   ├── database.py            # SQLite schema, CRUD, audit log & stats
│   ├── ocr_engine.py          # RapidOCR wrapper & geometry-aware field parser
│   ├── forensics.py           # OpenCV ELA, noise, seam, copy-move & overlays
│   ├── gemini_inspector.py    # Live Gemini Vision multimodal inspector
│   ├── verification_engine.py # DB matching, risk fusion & safety guardrails
│   ├── reporting.py           # Masked PDF (ReportLab), CSV & JSON exporters
│   ├── sample_data.py         # Fictional identities & synthetic ID generator
│   └── ui_components.py       # Streamlit UI pages & Plotly visualizations
├── data/
│   ├── id_shield.db           # Auto-created SQLite database (gitignored)
│   └── samples/               # Generated genuine/invalid/tampered sample IDs
└── tests/
    ├── __init__.py
    └── test_pipeline.py       # End-to-end pytest suite
```

---

## Setup & Installation

### 1. Create and activate a virtual environment (recommended)

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure Gemini API key (optional but recommended)

Copy `.env.example` to `.env` and add your Gemini API key:

```powershell
Copy-Item .env.example .env
```

Edit `.env`:
```env
GEMINI_API_KEY=your_actual_gemini_api_key
GEMINI_MODEL=gemini-2.5-flash
ENABLE_GEMINI=true
```

> If `GEMINI_API_KEY` is omitted, ID Shield runs cleanly in **Local Mode** (RapidOCR + SQLite Registry + OpenCV Forensics) and explicitly marks Gemini Vision as `unavailable`—it never invents fake AI results.

---

## Running the Application

```bash
streamlit run app.py
```

The app opens in your browser (default: `http://localhost:8501`). On first launch, it automatically initializes the SQLite database, seeds **7 fictional registered campus IDs**, and generates **7 synthetic test ID images** inside `data/samples/`.

You can also pre-generate demo assets from the CLI:
```bash
python -m src.sample_data
```

### Streamlit Cloud Deployment

This repo includes [packages.txt](packages.txt) (`libgl1`, `libglib2.0-0`) required by OpenCV (`cv2`, pulled in by `rapidocr-onnxruntime`) on Linux containers.

1. Push the repository (including `packages.txt` and `requirements.txt`) to GitHub.
2. In Streamlit Cloud, deploy `app.py`.
3. Optionally add `GEMINI_API_KEY = "your_key"` in **App Settings → Secrets** (or reboot the app after pushing `packages.txt` so the OS packages are installed).

---

## Running Tests

Run the full automated `pytest` suite covering upload security, PII masking, SQLite persistence, genuine/revoked/expired/unregistered/tampered/blurry verification paths, AI guardrails, Gemini missing-key handling, and PDF/CSV/JSON exports:

```bash
pytest -v
```

---

## Limitations

Digital image analysis is a **triage aid**, not a replacement for physical inspection of holograms, UV marks, microprint, embossed seals, or smartcard/NFC credentials. JPEG re-saving (e.g. screenshots or messaging apps) and harsh flash glare can trigger benign forensic anomalies—always escalate flagged cards to trained personnel.


demo link : https://id-shield-ai.streamlit.app/
