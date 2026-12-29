# 🔍 DocuVerify AI
### AI-Powered Document Classification & Verification API

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.168.3-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![EasyOCR](https://img.shields.io/badge/EasyOCR-1.7.2-2B5B84)](https://github.com/JaidedAI/EasyOCR)
[![Ollama](https://img.shields.io/badge/Ollama-qwen3--vl%3A2b--instruct-000000)](https://ollama.com/)

A privacy-focused document verification REST API built using **FastAPI**, **EasyOCR**, and **local Ollama vision-language models**. It supports document classification, full-document OCR, document-specific keyword validation, cardholder name matching, preliminary document integrity screening, and an independent offline authenticity assessment interface.

---

## 📚 Table of Contents

- [Overview](#-overview)
- [Key Features](#-key-features)
- [Supported Documents](#-supported-documents)
- [Technology Stack](#️-technology-stack)
- [System Architecture](#️-system-architecture)
- [Project Workflow](#-project-workflow)
- [Project Structure](#-project-structure)
- [Installation & Setup](#️-installation--setup)
- [Running the Application](#-running-the-application)
- [API Documentation](#-api-documentation)
- [Sample API Request](#-sample-api-request)
- [Sample API Response](#-sample-api-response)
- [Privacy & Security](#-privacy--security)
- [Limitations](#️-limitations)
- [Testing](#-testing)
- [Future Enhancements](#-future-enhancements)
- [Contributing](#-contributing)
- [License](#-license)
- [Author](#-author)

---

## 🌟 Overview

Manual verification of submitted identity documents and government certificates is slow, error-prone, and difficult to scale consistently across diverse state layouts. At the same time, uploading sensitive personal identity documents to external cloud AI APIs introduces privacy and compliance risks.

**DocuVerify AI** addresses this by running **100% locally**:
- **EasyOCR** extracts the full text of every page on CPU with contrast enhancement and orientation correction.
- **Local Ollama (`qwen3-vl:2b-instruct`)** inspects the document image(s) alongside the extracted OCR text and detected keywords.
- **Deterministic backend services** normalize document-type aliases, enforce issuing-authority and document-specific keyword evidence, and compare the cardholder's name conservatively.

> **Important:** DocuVerify AI assists with document classification, description matching, and name comparison. It does **not** guarantee that a document is a genuine government-issued original.

---

## ✨ Key Features

- **Full-Document OCR (EasyOCR):** Extracts header, title, body declarations, issuing authority, and footer text across all pages.
- **Document-Specific Keyword Extraction:** Detects issuing-authority and document-specific indicators across 8 Indian document categories.
- **OCR Error Tolerance & Normalization:** Handles common OCR character substitutions, punctuation noise, and missing spaces without cross-category false positives.
- **Local Multimodal VLM Analysis (`qwen3-vl:2b-instruct`):** Evaluates both visual layout and OCR text locally via Ollama with strict JSON Schema output and `keep_alive` support.
- **Canonical Document-Type Normalization:** Maps aliases, abbreviations, subtypes (e.g., `Scheduled Caste Certificate`, `OBC Certificate`, `General Caste Certificate`), and minor typos to canonical categories.
- **Cardholder Name Comparison:** Case-insensitive, conservative name matching with honorific stripping, token reordering, and `REVIEW_REQUIRED` fallback for initials or OCR uncertainty.
- **Deterministic Keyword Validation:** Enforces issuing-authority + document-specific evidence in backend decision logic.
- **Preliminary Document Integrity Screening:** Independent heuristic checks (editing metadata, ELA recompression variance, region sharpness, blur/resolution) that flag suspicious indicators for manual review without claiming fraud detection.
- **PDF & Image Upload Support:** Validates `.pdf`, `.jpg`, `.jpeg`, and `.png` uploads (extension, MIME type, magic bytes, size, and integrity).
- **Automatic Temporary Cleanup:** Stores uploads in UUID-named temporary files and deletes them immediately after rendering.
- **Interactive Swagger UI:** Built-in OpenAPI documentation at `/docs` and `/redoc`.

---

## 📄 Supported Documents

DocuVerify AI supports **8 Indian document categories** across multiple state-specific layouts, subtypes, and naming variations:

| # | Category | Canonical ID | Examples of Recognized Terminology / Subtypes |
|---|---|---|---|
| 1 | **PAN Card** | `PAN_CARD` | PAN, PAN Card, Permanent Account Number Card, Income Tax Department |
| 2 | **Aadhaar Card** | `AADHAAR_CARD` | Aadhaar, Aadhar, UIDAI Card, Unique Identification Authority of India |
| 3 | **Voter ID** | `VOTER_ID` | Voter ID, EPIC, Elector Photo Identity Card, Election Commission of India |
| 4 | **Driving Licence** | `DRIVING_LICENCE` | Driving Licence/License, DL, Indian Union Driving Licence, State Transport Authority, RTO |
| 5 | **Caste Certificate** | `CASTE_CERTIFICATE` | Caste Certificate, Scheduled Caste (SC), Scheduled Tribe (ST), OBC, SEBC, General Caste, Community Certificate |
| 6 | **Income Certificate** | `INCOME_CERTIFICATE` | Income Certificate, Annual Income Certificate, Family Income Certificate |
| 7 | **Domicile Certificate** | `DOMICILE_CERTIFICATE` | Domicile Certificate, Residence Certificate, Nativity Certificate |
| 8 | **Birth Certificate** | `BIRTH_CERTIFICATE` | Birth Certificate, Certificate of Birth, Registrar of Births and Deaths, Municipal Corporation |

---

## 🛠️ Technology Stack

| Technology | Role in Project |
|---|---|
| 🐍 **Python 3.12** | Primary backend runtime |
| ⚡ **FastAPI (`0.168.3`)** | REST API framework, request validation, OpenAPI/Swagger UI |
| 🦄 **Uvicorn (`0.58.0`)** | ASGI server for running FastAPI |
| 👁️ **EasyOCR (`1.7.2`)** | Local CPU-based full-document text extraction |
| 🦙 **Ollama (`qwen3-vl:2b-instruct`)** | Local multimodal Vision-Language Model inference server |
| 🌐 **HTTPX (`0.29.0`)** | Async HTTP client for local Ollama `/api/chat` and `/api/tags` calls |
| 📄 **PyMuPDF (`2.3`)** | PDF rendering to RGB images and PDF signature-field inspection |
| 🖼️ **Pillow (`13.0.0`)** | Image loading, EXIF orientation, resizing, and integrity checks |
| 🔬 **OpenCV (`5.1.0.95`)** | Grayscale/CLAHE preprocessing and Laplacian sharpness screening |
| 🔢 **NumPy (`2.5.5`)** | Array operations for OCR and heuristic integrity screening |
| ✅ **Pydantic (`2.14.4`)** | Strict request/response and VLM JSON schema validation |
| 🧪 **Pytest (`9.2.0`)** | Automated unit and API regression testing |

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    User["User / Client"] --> Upload["FastAPI Upload Endpoint (POST /verify-document)"]
    Upload --> Val["File Validation (extension, MIME, magic bytes, size)"]
    Val --> Render["PDF / Image Processing (PyMuPDF & Pillow)"]
    Render --> OCR["EasyOCR Full-Document Text Extraction (CPU)"]
    OCR --> KW["Document Keyword Extraction"]
    Render --> VLM["Local Ollama Qwen3-VL Analysis (GPU / Local)"]
    OCR --> VLM
    KW --> VLM
    VLM --> Norm["Document Type Normalization (document_type_service)"]
    KW --> DetVal["Deterministic Keyword Validation (ocr_service / decision_service)"]
    Norm --> DetVal
    VLM --> NameCheck["Independent Name Verification (name_service)"]
    Render -.->|"Independent Module"| Integrity["Document Integrity Screening (document_integrity_service)"]
    Render -.->|"Independent Module (Offline Stub)"| Auth["Authenticity Assessment (authenticity_service)"]
    DetVal --> Resp["Verification Response JSON"]
    NameCheck --> Resp
```

> **Note:** Document-type classification, cardholder name verification, heuristic integrity screening (`document_integrity_service.py`), and authenticity assessment (`authenticity_service.py`) are designed as **independent, non-interchangeable** modules.

---

## 🔄 Project Workflow

1. **Upload & Validation:** Client submits `description`, `cardholder_name` (required for ID cards, optional for certificates), and `file` (`PDF`, `JPG`, `JPEG`, or `PNG`). `file_validator.py` verifies extension, MIME type, size limit, magic bytes, and image integrity.
2. **Rendering & Cleanup:** `file_service.py` writes bytes to a UUID-named temporary file, `pdf_service.py` renders pages to RGB images, and the temp file is deleted immediately.
3. **Full-Document OCR:** `ocr_service.py` applies EXIF orientation correction + CLAHE contrast enhancement and runs EasyOCR once across all pages, keeping raw text strictly in memory and extracting document-specific keywords.
4. **Local VLM Analysis:** `ollama_service.py` resizes oversized images (`max_image_dim=1280`) and sends images, delimited `<USER_DESCRIPTION>`, `<DETECTED_KEYWORDS>`, and `<OCR_TEXT>` to local `qwen3-vl:2b-instruct` with a strict JSON Schema.
5. **Normalization & Deterministic Decision:** `decision_service.py` normalizes both the user description and VLM-detected type via `document_type_service.py`, validates issuing-authority + document-specific OCR evidence, and outputs:
   - **`MATCH`**: Canonical types match and required authority + document evidence are present.
   - **`MISMATCH`**: Canonical types clearly belong to different known document categories.
   - **`REVIEW_REQUIRED`**: Evidence is incomplete, ambiguous, low-confidence, or the local VLM is unavailable/timed out.
6. **Independent Name Check:** When `cardholder_name` is supplied, `name_service.py` compares it conservatively against the VLM-extracted name (`MATCH`, `MISMATCH`, or `REVIEW_REQUIRED`) without overwriting the document-type decision.

---

## 📁 Project Structure

```text
DocuVerify-AI/
├── app/
│   ├── __init__.py
│   ├── config.py                         # Pydantic Settings & environment configuration
│   ├── main.py                           # FastAPI app factory & lifespan startup
│   ├── routes/
│   │   ├── __init__.py
│   │   ├── health.py                     # GET / and GET /health endpoints
│   │   └── verify.py                     # POST /verify-document endpoint
│   ├── schemas/
│   │   ├── __init__.py
│   │   └── verification.py               # Request/response Pydantic models & OpenAPI examples
│   ├── services/
│   │   ├── __init__.py
│   │   ├── authenticity_service.py       # Independent offline authenticity assessment stub
│   │   ├── classifier_service.py         # Legacy YOLO classifier (unused in active runtime)
│   │   ├── decision_service.py           # Canonical matching & deterministic keyword gating
│   │   ├── document_integrity_service.py # Independent heuristic manipulation screening
│   │   ├── document_type_service.py      # Canonical document-type alias & subtype normalizer
│   │   ├── file_service.py               # Temporary upload file context manager & cleanup
│   │   ├── gemini_service.py             # Shared verification payload/result Pydantic schemas
│   │   ├── name_service.py               # Case-insensitive conservative name comparison
│   │   ├── ocr_service.py                # EasyOCR extraction, CLAHE preprocessing & keyword rules
│   │   ├── ollama_service.py             # Local Ollama Qwen3-VL multimodal client
│   │   └── pdf_service.py                # PyMuPDF PDF-to-image rendering & Pillow loader
│   └── validators/
│       ├── __init__.py
│       └── file_validator.py             # Extension, MIME, size, magic-byte & image validation
├── tests/
│   ├── __init__.py
│   ├── conftest.py                       # Pytest fixtures & deterministic mocks
│   ├── test_authenticity_service.py      # Offline authenticity unit tests
│   ├── test_document_integrity.py        # Heuristic integrity screening tests
│   ├── test_name_verification.py         # Name normalization, comparison & extraction tests
│   ├── test_ocr_and_decision.py          # OCR keyword, Ollama parsing & decision tests
│   └── test_verification_api.py          # FastAPI endpoint & OpenAPI schema tests
├── .env.example                          # Safe placeholder environment variables
├── .gitignore
├── README.md
└── requirements.txt
```

---

## ⚙️ Installation & Setup

### 1. Clone the repository & create a virtual environment (Windows PowerShell)

```powershell
git clone https://github.com/PrarthanaPanikar/DocuVerify-AI.git
cd DocuVerify-AI

python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2. Install Python dependencies

Install CPU-only PyTorch wheels first, then the remaining dependencies:

```powershell
python -m pip install torch==2.16.0+cpu torchvision==0.29.2+cpu --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

### 3. Configure environment variables

```powershell
Copy-Item .env.example .env
```

### 4. Install Ollama and pull the VLM model

1. Download and install Ollama for Windows from [ollama.com](https://ollama.com/).
2. Pull the required multimodal model:

```powershell
ollama pull qwen3-vl:2b-instruct
```

> **Note:** On Windows, Ollama typically runs automatically as a background service after installation. Only run `ollama serve` if the Ollama service is not already running.

---

## 🚀 Running the Application

Start the FastAPI server from the project root:

```powershell
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Once running, access:
- **API Base URL:** `http://127.0.0.1:8000`
- **Swagger UI:** `http://127.0.0.1:8000/docs`
- **ReDoc:** `http://127.0.0.1:8000/redoc`
- **Health Check:** `http://127.0.0.1:8000/health`

---

## 📡 API Documentation

### `GET /`
Returns service metadata (`service`, `version`, `status`, `docs_url`, `health_url`).

### `GET /health`
Performs a lightweight check on EasyOCR availability and local Ollama `/api/tags` readiness (no inference or model weight download on health checks).

### `POST /verify-document`
Accepts `multipart/form-data`:

| Field | Type | Required | Description |
|---|---|---|---|
| `description` | `string` | Yes (`3–1000` chars) | Natural-language description of the expected document (e.g., `"PAN Card"`, `"Caste Certificate"`). |
| `cardholder_name` | `string` | Conditional (`max 120` chars) | **Required** (min 2 chars) for PAN, Aadhaar, Voter ID, Driving Licence, and Passport; **optional** for Caste, Income, Domicile, and Birth Certificates. |
| `file` | `file` | Yes | Uploaded document in **PDF, JPG, JPEG, or PNG** format (max 10 MB, max 5 PDF pages by default). |

---

## 🧪 Sample API Request

```bash
curl -X POST "http://127.0.0.1:8000/verify-document" \
  -F "description=PAN Card" \
  -F "cardholder_name=Rahul Kumar" \
  -F "file=@sample_pan_card.png"
```

---

## 📤 Sample API Response

*Illustrative example using synthetic data:*

```json
{
  "filename": "sample_pan_card.png",
  "description": "PAN Card",
  "decision": "MATCH",
  "confidence": 0.95,
  "detected_document_type": "PAN Card",
  "ocr_status": "success",
  "reason": "Detected document type (PAN_CARD) matches the requested document type (PAN_CARD).",
  "name_verification": {
    "status": "MATCH",
    "reason": "Extracted name matches the provided cardholder name.",
    "confidence": 1.0
  }
}
```

---

## 🔐 Privacy & Security

- **Local Processing:** Both EasyOCR and Ollama (`qwen3-vl:2b-instruct`) run locally on your machine; no documents or extracted text are sent to external cloud AI APIs.
- **Temporary Upload Handling:** Uploaded bytes are written to UUID-named files in `uploads/tmp/` only during image/PDF rendering and deleted immediately in a `finally` block.
- **No Permanent Document Storage:** The API does not persist uploaded documents or extracted OCR text to a database or disk store.
- **PII-Safe Logging:** Raw OCR text, extracted cardholder names, and document images are never logged or returned in public `VerificationResponse` fields.
- **No Implicit Authenticity Claims:** Passing classification, keyword validation, or name matching does **not** prove a document is authentic or legally valid.

---

## ⚠️ Limitations

- **Low-Resolution / Blurry Images:** EasyOCR may miss or garble small text on low-resolution thumbnails, causing deterministic validation to fall back to `REVIEW_REQUIRED`.
- **AI Prediction Limits:** Vision-language model predictions (`qwen3-vl:2b-instruct`) can be mistaken; backend canonical normalization and keyword gating mitigate but cannot eliminate all errors.
- **Keyword Matching ≠ Authenticity:** Detecting official phrases or ID formats only supports document-type classification and cannot verify whether a document is genuine.
- **Heuristic Integrity Screening:** `document_integrity_service.py` checks heuristic signals (metadata, ELA, sharpness variance) and cannot guarantee detection of Photoshop or image tampering.
- **Offline Issuer Verification:** True authenticity verification (e.g., PAN status, eDistrict QR portals, PKI certificate revocation) requires authorized online issuer integration.
- **`REVIEW_REQUIRED` Outcome:** Indicates incomplete, ambiguous, or uncertain evidence where human review is recommended.

---

## 🧪 Testing

Run the complete automated test suite from the project root:

```powershell
pytest -v
```

Latest verified test run:

```text
123 passed, 0 failed, 0 skipped
```

*(Note: Automated tests use synthetic data and mocked Ollama/OCR services where appropriate; private/reference identity images are excluded via `.gitignore`.)*

---

## 🔮 Future Enhancements

*(Planned / future work — not currently implemented)*

- React + TypeScript + Vite web frontend for document upload and review dashboards.
- Further image-preprocessing improvements for skewed or low-DPI mobile captures.
- Cryptographic PDF digital signature & signed-QR verification with pinned issuer public keys.
- Authorized government/issuer API integration (e.g., DigiLocker / NSDL).
- Structured audit logging (privacy-safe) and deeper document-tampering analysis.

---

## 👨‍💻 Contributing

Contributions are welcome! To contribute:
1. Fork the repository and create a feature branch (`git checkout -b feature/your-feature`).
2. Keep changes focused, preserve privacy/security rules, and add synthetic unit tests.
3. Run `pytest -v` and ensure all tests pass before opening a Pull Request.

---

## 📜 License

No `LICENSE` file has been selected or added to this repository yet.

---

## 👤 Author

**Prarthana Panikar**
GitHub: [@PrarthanaPanikar](https://github.com/PrarthanaPanikar)
