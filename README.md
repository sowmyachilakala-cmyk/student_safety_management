# Student Safety Monitoring System

A local-first, web-enabled computer vision and deep learning application for classroom and campus safety monitoring. The system analyzes uploaded videos, live browser webcam streams, and RTSP IP CCTV feeds using a **multi-branch AI pipeline** to detect high-risk physical safety incidents (**Fight** and **Fall**), extract contextual **facial emotion telemetry**, verify and store **evidence-backed incidents**, and isolate every mentor's workspace with dedicated local SQLite storage.

---

## Table of Contents

- [Key Features](#key-features)
- [AI Pipeline & Models](#ai-pipeline--models)
- [System Architecture](#system-architecture)
- [Project Structure](#project-structure)
- [Prerequisites & Dependencies](#prerequisites--dependencies)
- [Quick Start (Running Locally)](#quick-start-running-locally)
- [Authentication & Multi-Mentor Database Isolation](#authentication--multi-mentor-database-isolation)
- [API Overview](#api-overview)
- [Running Tests](#running-tests)
- [Ethical Safeguards & Repository Notes](#ethical-safeguards--repository-notes)
- [Additional Documentation](#additional-documentation)

---

## Key Features

- **Multi-Source Video Ingestion**
  - **Uploaded Videos:** Supports `.mp4`, `.avi`, `.mov`, `.mkv`, and `.webm` uploads with progress tracking and browser-playable H.264 (`libx264` / `yuv420p` / `+faststart`) annotated output generation.
  - **Built-in Sample Clips:** Quick testing using sample assets bundled under `tests/assets/`.
  - **Live Browser Webcam:** Captures camera frames in the browser via `getUserMedia()` and streams them to FastAPI for real-time annotation and incident detection.
  - **IP CCTV / RTSP Streaming:** Connects to private-network RTSP streams in background sessions via `CCTVSession`.
- **Decoupled Multi-Branch AI Analysis**
  - **Person Detection & Tracking:** `YOLO11n` + `ByteTrack` assigns persistent track IDs across frames.
  - **Pose & Behaviour Classification:** `MediaPipe PoseLandmarker` extracts 33 3D skeletal keypoints into a `165`-feature representation (99 normalized coordinates + 33 sequential landmark distances + 33 frame-to-frame velocities) classified across `30`-frame sequences by a 3-layer **BiLSTM** into `NonFight / Normal`, `Fight`, or `Fall`.
  - **Facial Detection & Emotion Recognition:** `BlazeFace` (`blaze_face_short_range.tflite`, with pose-landmark head fallback) detects faces and a fine-tuned **EfficientNetB0** classifies 7 RAF-DB emotions (`Surprise`, `Fear`, `Disgust`, `Happy`, `Sad`, `Angry`, `Neutral`).
  - **Geometric Face-to-Person Association:** Matches detected faces to person bounding boxes using top-40% head-zone spatial containment and ambiguity margin checks without automated facial identity recognition.
- **Evidence-First Incident Detection & Review Workflow**
  - High-risk incidents are triggered strictly by persistent body-behaviour predictions (`Fight` / `Fall`, `confidence >= 0.50`, `min_persistence_frames = 2`, `cooldown_frames = 45`).
  - An incident is persisted **only** when a valid, non-empty, decodable JPEG evidence screenshot exists on disk inside the mentor's approved evidence directory.
  - Reviewed incidents (`reviewed` / `dismissed` / `audited`) move out of the active pending queue immediately while preserving full audit history and evidence files.
  - Includes **View Saved Evidence** gallery inspection and manual track-to-person linking (`verified_persons`).
- **Mentor Authentication & Strict Data Isolation**
  - Central `storage/users.db` handles registration, login (`PBKDF2-HMAC-SHA256`), `HttpOnly` session cookies, and one-mentor-per-class/section enforcement.
  - Each registered mentor permanently maps to an isolated SQLite WAL database (`storage/mentors/<storage_key>/incidents.db`) and dedicated media directories (`uploads/`, `outputs/`, `evidence/`, `verification_frames/`).
  - Returning mentors automatically reconnect to their existing database and restore their previous analysis state (`GET /api/dashboard/latest-state`).

---

## AI Pipeline & Models

All 5 pre-trained model files reside under `weights/`:

| Module | Model / Architecture | Weight File | Size | Classes / Output |
| :--- | :--- | :--- | :---: | :--- |
| **Person Detection & Tracking** | Ultralytics YOLO11n + ByteTrack (`persist=True`) | `weights/yolo/yolo11n.pt` | ~5.35 MB | Person boxes (`class 0`, `conf >= 0.35`, `iou = 0.50`) + Track IDs |
| **Pose Estimation** | MediaPipe Tasks `PoseLandmarker` (Lite) | `weights/pose/pose_landmarker_lite.task` | ~5.51 MB | 33 3D body landmarks `(x, y, z)` per tracked person |
| **Behaviour Classification** | 3-Layer BiLSTM (Focal Loss, `(30, 165)` input) | `weights/behaviour/behaviour_model_rich_165_v2_best.keras` | ~5.97 MB | `NonFight / Normal`, `Fight`, `Fall` |
| **Face Detection** | MediaPipe `FaceDetector` (BlazeFace Short-Range) | `weights/face/blaze_face_short_range.tflite` | ~0.22 MB | Face bounding boxes (`conf >= 0.45`) + crops |
| **Emotion Classification** | Fine-tuned `EfficientNetB0` (`224x224` RGB) | `weights/emotion/rafdb_emotion_best.keras` | ~44.79 MB | `Surprise`, `Fear`, `Disgust`, `Happy`, `Sad`, `Angry`, `Neutral` |

---

## System Architecture

```mermaid
flowchart LR
    UI["Frontend SPA (HTML5 / CSS3 / Vanilla JS)<br>/login, /register, / (Dashboard)"]
    API["FastAPI + Uvicorn Server (backend/app/main.py)<br>Auth Guard + Video / Webcam / CCTV / Incident Routes"]
    AI["VideoBehaviourPipeline<br>YOLO11n + ByteTrack -> Pose + BiLSTM<br>+ BlazeFace + EfficientNetB0 -> Face-Person Assoc"]
    Det["IncidentDetector + PIL Evidence Validator"]
    UsersDB[("storage/users.db<br>mentors, sessions")]
    MentorDB[("storage/mentors/&lt;storage_key&gt;/incidents.db<br>analysis_sessions, tracks, incidents,<br>evidence, verified_persons, person_track_associations")]

    UI <-->|"HTTP JSON / Multipart / MP4 / JPEG"| API
    API --> UsersDB
    API --> AI --> Det --> MentorDB
```

---

## Project Structure

```text
prjct2/
├── run.py                                  # Unified launcher (verifies weights, checks port 8050, starts Uvicorn, opens browser)
├── start_app.bat                           # Windows double-click batch launcher (python run.py)
├── behaviour_tracker (1).py                # MediaPipe Pose 165-feature extractor, Focal Loss, & BiLSTM sequence tracker
├── video_behaviour_pipeline.py             # Root compatibility facade for VideoBehaviourPipeline
├── backend/
│   └── app/
│       ├── config.py                       # Installation-anchored storage, DB, frontend, & weight paths
│       ├── main.py                         # FastAPI application, auth dependencies, & REST/streaming endpoints
│       └── services/
│           ├── auth_service.py             # Central users.db manager, PBKDF2 hashing, & session lifecycle
│           ├── mentor_storage.py           # Per-mentor isolated directories & IncidentDatabase provisioning
│           ├── video_behaviour_pipeline.py # Core 5-model frame pipeline + PyAV H.264 WebVideoWriter
│           ├── face_service.py             # BlazeFace detection + pose-landmark head fallback
│           ├── emotion_service.py          # EfficientNetB0 7-class facial emotion inference
│           ├── association_service.py      # Top-40% head-zone geometric face-to-person matching
│           ├── incident_service.py         # WAL SQLite IncidentDatabase, evidence verification, & IncidentDetector
│           ├── risk_aggregator.py          # Decoupled 70:30 risk scoring helper (retained for reference/testing)
│           ├── cctv_service.py             # Background OpenCV RTSP stream worker (CCTVSession)
│           └── unified_pipeline.py         # Service-level compatibility facade
├── frontend/
│   ├── index.html                          # Main monitoring dashboard SPA
│   ├── login.html                          # Mentor login page
│   ├── register.html                       # Mentor registration page (unique email & unique class/section)
│   ├── css/dashboard.css                   # Teal/Aqua/Slate dashboard theme & responsive styles
│   └── js/dashboard.js                     # Auth session handling, uploads, webcam/CCTV polling, evidence & audit modals
├── weights/                                # Pre-trained YOLO11, MediaPipe, BiLSTM, & EfficientNetB0 weights
├── tests/                                  # 27 automated/verification test scripts + sample assets under tests/assets/
├── storage/                                # Local SQLite databases & runtime uploads/outputs/evidence
├── Untitled15.ipynb                        # Google Colab training notebook for EfficientNetB0 (RAF-DB)
├── Untitled5 (2).ipynb                     # Google Colab training notebook for BiLSTM behaviour model
├── PROJECT_COMPLETE_TECHNICAL_ANALYSIS.md
└── RESEARCH_READINESS_AND_EXPERIMENTAL_DETAILS.md
```

---

## Prerequisites & Dependencies

- **Python:** `3.11+` (verified in active environment on Python `3.11.9` / Windows 11).
- **Web Browser:** Modern Chromium/Edge/Firefox browser (required for `getUserMedia()` webcam access and HTML5 H.264 playback).

> **Note:** This repository does not include a `requirements.txt` file. Install the required runtime packages in your virtual environment:

```bash
pip install fastapi uvicorn pydantic ultralytics torch torchvision tensorflow keras mediapipe opencv-python av numpy pillow
```

For running the test suite:

```bash
pip install pytest httpx requests
```

---

## Quick Start (Running Locally)

1. **Navigate to the project root directory:**
   ```bash
   cd prjct2
   ```

2. **Start the application:**
   - **Option A — Python launcher (Windows / Linux / macOS):**
     ```bash
     python run.py
     ```
     You can specify a custom host or port via CLI flags or environment variables:
     ```bash
     python run.py --host 127.0.0.1 --port 8050
     ```
   - **Option B — Windows batch file:**
     Double-click `start_app.bat` (or run `start_app.bat` from Command Prompt).
   - **Option C — Direct Uvicorn command:**
     ```bash
     uvicorn backend.app.main:app --host 127.0.0.1 --port 8050
     ```

3. **Open the application:**
   The launcher automatically verifies all 5 model weight files in `weights/`, creates required `storage/` folders if missing, starts FastAPI on `http://127.0.0.1:8050/`, and opens your browser.
   - **First-time setup:** Register a mentor account at `/register` with a unique **Email** and **Class / Section**, then manage monitoring from the dashboard (`/`).
   - **Stop the server:** Press `Ctrl+C` in the terminal window.

---

## Authentication & Multi-Mentor Database Isolation

1. **Central Account Database (`storage/users.db`):**
   - Stores only mentor account credentials (`mentors`) and active login sessions (`sessions`).
   - Enforces unique emails (`COLLATE NOCASE`) and **one mentor per class/section** (`COLLATE NOCASE`).
   - Passwords are hashed using `PBKDF2-HMAC-SHA256` (`200,000` iterations + random 16-byte salt).
2. **Per-Mentor Application Databases (`storage/mentors/<storage_key>/incidents.db`):**
   - Created fresh when a mentor registers (zero shared or seeded development incidents).
   - Contains 6 SQLite tables in WAL mode: `analysis_sessions`, `tracks`, `incidents`, `evidence`, `verified_persons`, and `person_track_associations`.
   - Each mentor's uploaded videos, annotated outputs, and evidence screenshots remain strictly isolated on disk under `storage/mentors/<storage_key>/` and persist across logouts and server restarts.

---

## API Overview

| Category | Key Endpoints |
| :--- | :--- |
| **Pages & Health** | `GET /`, `GET /login`, `GET /register`, `GET /api/health` |
| **Authentication** | `POST /api/auth/register`, `POST /api/auth/login`, `POST /api/auth/logout`, `GET /api/auth/me` |
| **Video Analysis** | `GET /api/dashboard/latest-state`, `GET /api/sample-videos`, `POST /api/use-sample/{sample_name}`, `POST /api/upload`, `POST /api/analyze/{video_id}`, `GET /api/progress/{video_id}`, `GET /api/video/{video_id}/input`, `GET /api/video/{video_id}/annotated` |
| **Incidents & Evidence** | `GET /api/incidents`, `GET /api/incidents/evidence-review`, `GET /api/incidents/stats/summary`, `GET /api/incidents/{incident_id}`, `GET /api/incidents/{incident_id}/evidence`, `PATCH /api/incidents/{incident_id}/review`, `DELETE /api/incidents/{incident_id}`, `POST /api/incidents/retention/apply` |
| **Sessions & Person Linking** | `GET /api/sessions`, `GET /api/sessions/{session_id}`, `GET /api/verified-persons`, `POST /api/verified-persons`, `POST /api/sessions/{session_id}/tracks/{track_id}/link`, `POST /api/incidents/{incident_id}/link-person` |
| **Live Webcam & CCTV** | `POST /api/webcam/start`, `POST /api/webcam/frame`, `POST /api/webcam/stop`, `GET /api/webcam/status`, `POST /api/cctv/start`, `POST /api/cctv/stop`, `GET /api/cctv/status`, `GET /api/cctv/frame` |

---

## Running Tests

Test suites are located under `tests/`. Run isolated unit and integration tests with `pytest`:

```bash
pytest tests/test_mentor_login_and_isolated_databases.py tests/test_evidence_review.py tests/test_evidence_storage_and_audit_lifecycle.py tests/test_bugfix_regressions.py
```

Or run the entire test directory:

```bash
pytest tests/
```

*(Note: Some standalone verification scripts inside `tests/` touch default `storage/` paths when invoked directly rather than using temporary fixtures, and automated webcam/CCTV tests use mocked streams rather than physical camera hardware.)*

---

## Ethical Safeguards & Repository Notes

- **Assistive Monitoring Only:** Automated model outputs are statistical observations intended to assist human mentors and **do not establish guilt, intent, or real-world identity**.
- **No Automated Facial Recognition:** Facial emotion inference is decoupled from high-risk incident generation; identity linkage (`verified_persons`) is strictly manual.
- **Before Pushing to GitHub:** While `.gitignore` excludes `*.db`, `storage/uploads/*`, `storage/outputs/*`, and `storage/evidence/*`, verify that `storage/mentors/` and any personal/test media files are not staged before committing to a public repository.

---

## Additional Documentation

- [PROJECT_COMPLETE_TECHNICAL_ANALYSIS.md](PROJECT_COMPLETE_TECHNICAL_ANALYSIS.md) — Detailed module-by-module source analysis, database schemas, API specs, and diagrams.
- [RESEARCH_READINESS_AND_EXPERIMENTAL_DETAILS.md](RESEARCH_READINESS_AND_EXPERIMENTAL_DETAILS.md) — Dataset provenance, training evaluation audit, CPU latency/memory benchmarks, and research publication notes.
