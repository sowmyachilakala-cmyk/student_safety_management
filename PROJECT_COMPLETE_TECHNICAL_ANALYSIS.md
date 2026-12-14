# PROJECT COMPLETE TECHNICAL ANALYSIS
## Student Safety Monitoring System (`prjct2`)

**Inspection Scope:** Full read-only source code, model archive, Jupyter notebook, frontend, API, test suite, and SQLite database schema inspection of `c:\Users\91630\Desktop\sdc1\prjct2`.  
**Report Purpose:** Ground-truth technical reference and academic research paper foundation derived strictly from verifiable repository artifacts.

---

## Table of Contents
1. [Overall Project Purpose and Objectives](#1-overall-project-purpose-and-objectives)
2. [Complete Technology Stack and Dependencies Discovered](#2-complete-technology-stack-and-dependencies-discovered)
3. [Implemented Modules and Repository Inventory](#3-implemented-modules-and-repository-inventory)
4. [Detailed Source-Code Analysis (Classes, Functions, and Constants)](#4-detailed-source-code-analysis-classes-functions-and-constants)
5. [Complete System Architecture and Component Interactions](#5-complete-system-architecture-and-component-interactions)
6. [Algorithms, Deep Learning Models, and Technical Approaches](#6-algorithms-deep-learning-models-and-technical-approaches)
7. [Dataset Information and Preprocessing Methods](#7-dataset-information-and-preprocessing-methods)
8. [Complete Input-to-Output Processing Workflows](#8-complete-input-to-output-processing-workflows)
9. [Frontend, Backend, APIs, and Database Implementation](#9-frontend-backend-apis-and-database-implementation)
10. [Available Training Results, Evaluation Metrics, and Experimental Evidence](#10-available-training-results-evaluation-metrics-and-experimental-evidence)
11. [Actual Technical Contributions and Distinctive Implementation Features](#11-actual-technical-contributions-and-distinctive-implementation-features)
12. [Implemented, Partially Implemented, Disconnected, and Incomplete Functionalities](#12-implemented-partially-implemented-disconnected-and-incomplete-functionalities)
13. [Technical Limitations and Missing Experimental Information](#13-technical-limitations-and-missing-experimental-information)
14. [Architecture and Workflow Diagrams](#14-architecture-and-workflow-diagrams)
15. [Additional Information Required for Preparing an Academic Research Paper](#15-additional-information-required-for-preparing-an-academic-research-paper)
16. [Information Not Determinable Through Repository Inspection (Requires Confirmation)](#16-information-not-determinable-through-repository-inspection-requires-confirmation)

---

## 1. Overall Project Purpose and Objectives

### 1.1 Stated Project Purpose
Based on `backend/app/main.py`, `backend/app/services/video_behaviour_pipeline.py`, `backend/app/services/incident_service.py`, `backend/app/services/auth_service.py`, and `frontend/index.html`, the **Student Safety Monitoring System (SSMS)** is a local-first, web-enabled multi-branch computer vision and deep learning application designed to monitor video streams for high-risk physical safety events—specifically **physical altercations (`Fight`)** and **medical/accidental collapses (`Fall`)**—while separately reporting facial affective emotion telemetry (`Surprise`, `Fear`, `Disgust`, `Happy`, `Sad`, `Angry`, `Neutral`) as decoupled contextual information.

### 1.2 Verified Core Objectives
1. **Multi-Source Video Ingestion:** Support pre-recorded video uploads (`.mp4`, `.avi`, `.mov`, `.mkv`, `.webm`), built-in sample asset selection, browser live webcam frame streaming (`getUserMedia()`), and private-network IP CCTV RTSP streams (`CCTVSession`).
2. **Multi-Branch Perceptual Analysis:**
   - **Branch 1 (Person Detection, Tracking, & Body Behaviour):** Detect persons (`YOLO11n`, class `0`), assign persistent tracker IDs (`ByteTrack` via Ultralytics `track(persist=True)`), extract 33 normalized 3D skeletal keypoints plus engineered geometric/kinematic features (`165` features/frame via `MediaPipe PoseLandmarker`), and classify 30-frame temporal sequences into `NonFight / Normal`, `Fight`, or `Fall` via a Bidirectional LSTM (`BiLSTM`).
   - **Branch 2 (Independent Facial Detection & Emotion Classification):** Independently localize faces (`MediaPipe FaceDetector` using `blaze_face_short_range.tflite`, with a pose-landmark head fallback) and classify 7 facial emotions using fine-tuned `EfficientNetB0`.
   - **Branch 3 (Geometric Face-to-Person Association):** Associate detected faces to tracked person bounding boxes using upper-body head-zone spatial containment rules without facial recognition or identity embeddings.
3. **Ethics-Constrained Automated Incident Capture:** Trigger incident records **strictly** from persistent body-behaviour high-risk predictions (`Fight` / `Fall`), never from facial emotion alone, and **only** persist incidents when a non-empty, decodable JPEG evidence screenshot is verified on disk.
4. **Human-in-the-Loop Audit & Manual Identity Linkage:** Enable authorized mentors to review evidence-backed incidents (`pending` → `reviewed` / `dismissed` / `audited`) and manually link ephemeral YOLO track IDs to pre-registered `verified_persons` records.
5. **Independent Local Storage & Mentor-Level Multi-Tenant Data Isolation:** Ensure each installation operates locally without cloud DBs, and every registered mentor (one mentor per unique `class_section`) gets an isolated SQLite database (`incidents.db`) and isolated media directories under `storage/mentors/<storage_key>/`, indexed only for login via a central `storage/users.db`.

---

## 2. Complete Technology Stack and Dependencies Discovered

> **Important Repository Finding:** There is **no** `requirements.txt`, `pyproject.toml`, `setup.py`, `environment.yml`, or `package.json` in `prjct2/`. Dependencies below are verified directly from `import` statements across the codebase, notebook installation cells (`Untitled15.ipynb`, `Untitled5 (2).ipynb`), and `importlib.metadata` inspection of the active Python environment (`Python 3.11.9` on Windows).

### 2.1 Verified Runtime Python Environment & Packages

| Layer / Role | Package / Tool | Verified Version (Active Env) | Where Imported / Used |
| :--- | :--- | :--- | :--- |
| **Language Runtime** | Python | `3.11.9` (observed via pytest/env) | Entire backend, launcher, and test suites |
| **Web API Framework** | `fastapi` | `0.142.2` | `backend/app/main.py` |
| **ASGI Server** | `uvicorn` | `0.54.0` | `run.py` |
| **Schema Validation** | `pydantic` | `2.13.5` | `backend/app/main.py` (`RegisterRequest`, `LoginRequest`, `ReviewUpdateRequest`, etc.) |
| **Deep Learning (YOLO)** | `ultralytics` | `8.4.173` | `backend/app/services/video_behaviour_pipeline.py` (`YOLO`) |
| **Tensor Backend (PyTorch)** | `torch` / `torchvision` | `2.14.1` / `0.29.1` | Underlying runtime for `ultralytics` YOLO11n (`yolo11n.pt`) |
| **Deep Learning (BiLSTM & CNN)** | `tensorflow` / `keras` | `2.21.0` / `3.14.1` | `behaviour_tracker (1).py`, `backend/app/services/emotion_service.py` |
| **Pose & Face Perception** | `mediapipe` | `1.0.1` | `behaviour_tracker (1).py` (`PoseLandmarker`), `backend/app/services/face_service.py` (`FaceDetector`) |
| **Computer Vision** | `opencv-python` / `opencv-contrib-python` | `5.0.0.93` | `main.py`, `video_behaviour_pipeline.py`, `cctv_service.py`, `incident_service.py`, `face_service.py`, `emotion_service.py`, `behaviour_tracker (1).py` |
| **H.264 Video Encoding** | `av` (PyAV) | `18.1.0` | `backend/app/services/video_behaviour_pipeline.py` (`WebVideoWriter`, `libx264`, `yuv420p`) |
| **Numerical Arrays** | `numpy` | `2.4.4` | All AI inference, geometry, and frame preprocessing modules |
| **Image Verification** | `pillow` (`PIL`) | `13.0.0` | `backend/app/services/incident_service.py` (`Image.open`, `img.verify()`, `img.load()`) |
| **Database Engine** | `sqlite3` (Python stdlib) | Built-in | `backend/app/services/auth_service.py`, `backend/app/services/incident_service.py` |
| **Cryptography / Auth** | `hashlib`, `hmac`, `secrets` (stdlib) | Built-in | `backend/app/services/auth_service.py` (PBKDF2-HMAC-SHA256, `token_urlsafe`) |
| **Testing & HTTP Clients** | `pytest` / `httpx` / `requests` | `9.2.0` / `0.28.1` / `2.34.0` | `tests/*.py` (`FastAPI TestClient`, live HTTP verification) |

### 2.2 Training-Only / Notebook Dependencies (Not Installed in Runtime Env)
- `scikit-learn`: **NOT INSTALLED** in the local Windows runtime environment (verified via `importlib.metadata`), but used in Google Colab notebooks `Untitled5 (2).ipynb` and `Untitled15.ipynb` (`train_test_split`, `compute_class_weight`, `resample`, `classification_report`, `confusion_matrix`).
- `pandas`, `matplotlib`, `seaborn`, `kaggle`, `google.colab`: Used exclusively inside `Untitled15.ipynb` and `Untitled5 (2).ipynb` in Google Colab during offline model training.

### 2.3 Frontend Technologies
- **HTML5:** `frontend/index.html`, `frontend/login.html`, `frontend/register.html` (`<video>`, `<canvas>`, `getUserMedia()`).
- **CSS3:** `frontend/css/dashboard.css` (2,076 lines; custom CSS variables, responsive CSS Grid/Flexbox, Teal Blue `#26758A` / Soft Aqua `#DDEDEC` / Slate `#263746` theme; Google Fonts `Plus Jakarta Sans` and `Inter`).
- **Vanilla JavaScript (ES6+):** `frontend/js/dashboard.js` (1,997 lines) plus inline `<script>` tags in `index.html`, `login.html`, and `register.html`. No frontend build system, bundler, or external JS framework (no React/Vue/Node runtime dependency for app execution).

---

## 3. Implemented Modules and Repository Inventory

### 3.1 Complete Project File Map (`c:\Users\91630\Desktop\sdc1\prjct2`)

| File / Directory | Size / Scope | Functional Role |
| :--- | :--- | :--- |
| `run.py` | 172 lines | Unified Windows/CLI launcher: checks 5 model weights, ensures storage dirs, checks port `8050` (with fallback probing), launches `uvicorn`, opens browser |
| `start_app.bat` | 8 lines | Windows batch wrapper executing `python run.py %*` |
| `.gitignore` | 36 lines | Ignores `.db`, `.db-wal`, `.db-shm`, runtime `storage/uploads/*`, `storage/outputs/*`, `storage/evidence/*`, etc. |
| `behaviour_tracker (1).py` | 327 lines | `BehaviourTracker` class + `focal_loss()` + `CLASS_NAMES`/`RISK_LEVEL` + MediaPipe Pose 165-feature extraction + BiLSTM sequence prediction & smoothing |
| `video_behaviour_pipeline.py` | 32 lines | Root compatibility facade re-exporting `VideoBehaviourPipeline` and `UnifiedVideoPipeline` |
| `backend/app/config.py` | 79 lines | Installation-anchored path resolution (`PROJECT_ROOT`, `STORAGE_DIR`, `DB_PATH`, `USERS_DB_PATH`, `MENTORS_DIR`, `FRONTEND_DIR`, `ASSETS_DIR`, `WEIGHTS_DIR`) |
| `backend/app/main.py` | 2,032 lines | FastAPI server, Pydantic schemas, auth dependency (`get_current_mentor`), video upload/analysis/streaming, incident/evidence/review/person endpoints, webcam & CCTV APIs |
| `backend/app/services/__init__.py` | 12 lines | Exports service classes |
| `backend/app/services/auth_service.py` | 372 lines | `UserManager` managing central `storage/users.db` (`mentors` & `sessions` tables, PBKDF2 hashing, registration, authentication, session lifecycle) |
| `backend/app/services/mentor_storage.py` | 206 lines | `MentorEnvironment` & `MentorStorageManager`: provisions & caches isolated `storage/mentors/<storage_key>/` directories and `IncidentDatabase`/`IncidentDetector` instances |
| `backend/app/services/video_behaviour_pipeline.py` | 929 lines | `WebVideoWriter` (PyAV `libx264` + OpenCV fallback) and `VideoBehaviourPipeline` (orchestrates YOLO11, `BehaviourTracker`, `FaceDetectionService`, `EmotionInferenceService`, `FacePersonAssociationService`, annotation rendering) |
| `backend/app/services/face_service.py` | 263 lines | `FaceDetectionService` (primary `MediaPipe FaceDetector` via BlazeFace TFLite; fallback via `PoseLandmarker` landmarks 0–10) |
| `backend/app/services/emotion_service.py` | 146 lines | `EmotionInferenceService` (preprocessing + `EfficientNetB0` 7-class emotion inference) |
| `backend/app/services/association_service.py` | 294 lines | `FacePersonAssociationService` (head-zone geometric scoring, ambiguity rejection, greedy 1-to-1 matching) |
| `backend/app/services/risk_aggregator.py` | 138 lines | `RiskAggregator` (`BEHAVIOUR_WEIGHT=0.7`, `EMOTION_WEIGHT=0.3`, `EMOTION_RISK_MAP`, per-track deque smoothing) — **implemented & tested, not invoked in runtime pipeline** |
| `backend/app/services/incident_service.py` | 1,538 lines | Evidence validation (`validate_evidence_file`, `resolve_approved_evidence_path`), `IncidentDatabase` (6 SQLite tables, WAL mode, queries, migrations), `IncidentDetector` (persistence, cooldown, evidence capture) |
| `backend/app/services/cctv_service.py` | 244 lines | `CCTVSession` managing background OpenCV `CAP_FFMPEG` RTSP read loop, frame inference, incident detection, JPEG buffering |
| `backend/app/services/unified_pipeline.py` | 19 lines | Compatibility facade re-exporting `VideoBehaviourPipeline` / `UnifiedVideoPipeline` |
| `frontend/index.html` | 717 lines | Main SPA dashboard: session check, header, video upload, live webcam card, IP CCTV card, dual video player, saved evidence panel, incident table, review/link/zoom modals |
| `frontend/login.html` | 315 lines | Mentor login page (`POST /api/auth/login`) |
| `frontend/register.html` | 405 lines | Mentor registration page (`POST /api/auth/register`) |
| `frontend/css/dashboard.css` | 2,076 lines | Application stylesheet |
| `frontend/js/dashboard.js` | 1,997 lines | Client state restoration, upload/analysis polling, WebRTC webcam loop, RTSP CCTV polling, evidence gallery, review & link modals, logout |
| `weights/` | ~67.85 MB | 5 pre-trained model weights (`yolo11n.pt`, `pose_landmarker_lite.task`, `behaviour_model_rich_165_v2_best.keras`, `blaze_face_short_range.tflite`, `rafdb_emotion_best.keras`) |
| `behaviour_model_rich_165_v2_best.keras.zip` & `rafdb_emotion_best.keras.zip` | ~53.23 MB | Zipped backups of the two `.keras` weights in project root |
| `Untitled5 (2).ipynb` & `Untitled15.ipynb` | 15 & 30 cells | Google Colab training/evaluation notebooks for BiLSTM (`behaviour_model_rich_165_v2_best.keras`) and EfficientNetB0 (`rafdb_emotion_best.keras`) |
| `tests/` | 27 `.py` scripts + `assets/` | Pytest suites, standalone model checks, live verification scripts, sample images/videos |
| `scratch/` & `backend/temp_inspect_schema.py` | 3 small scripts | Ad-hoc inspection scripts (`check_env.py`, `db_check.py`, `temp_inspect_schema.py`; note `db_check.py` queries outdated columns like `start_ts`/`final_risk_score`) |

---

## 4. Detailed Source-Code Analysis (Classes, Functions, and Constants)

### 4.1 `backend/app/config.py`
Anchors all paths to `PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent` so terminal working directory changes do not split databases:
- `STORAGE_DIR`: defaults to `<PROJECT_ROOT>/storage` (overridable via `SSMS_STORAGE_DIR`).
- `UPLOAD_DIR`, `OUTPUT_DIR`, `EVIDENCE_DIR`: `storage/uploads`, `storage/outputs`, `storage/evidence` (legacy/fallback directories).
- `DB_PATH`: defaults to `storage/incidents.db` (overridable via `SSMS_DB_PATH`).
- `USERS_DB_PATH`: `storage/users.db`.
- `MENTORS_DIR`: `storage/mentors`.
- `FRONTEND_DIR`, `ASSETS_DIR`, `WEIGHTS_DIR`: `frontend/`, `tests/assets/`, `weights/`.
- `resolve_storage_asset(path_value)`: converts relative `storage/...` POSIX paths into resolved installation paths.

### 4.2 `behaviour_tracker (1).py`
Loaded dynamically in `video_behaviour_pipeline.py` via `importlib.util.spec_from_file_location("bt_original_module", ...)` because of the space/parentheses in the filename `behaviour_tracker (1).py`.
- **Constants:** `CLASS_NAMES = {0: "NonFight / Normal", 1: "Fight", 2: "Fall"}`, `RISK_LEVEL = {0: "Low", 1: "High", 2: "High"}`, `DEBUG_BEHAVIOUR = True`.
- **`focal_loss(gamma=2.0, alpha=0.25)`:** Custom Keras loss function registered via `custom_objects={"loss": focal_loss(gamma=2.0, alpha=0.25)}` when loading `.keras` model.
- **`BehaviourTracker`:**
  - `__init__(..., sequence_length=30, confidence_threshold=0.55, smooth_window=7, max_fail_frames=20)`: Initializes `vision.PoseLandmarker` in `RunningMode.IMAGE` (`num_poses=1`, `min_pose_detection_confidence=0.45`, `min_pose_presence_confidence=0.45`). Note: `video_behaviour_pipeline.py` passes `max_fail_frames=20`.
  - `_extract_features(frame, track_id) -> Optional[np.ndarray]`: Converts crop BGR→RGB, detects pose, checks `np.mean(np.abs(coords[:, :2])) < 0.005`, centers coordinates at midpoint of hips (`coords[23], coords[24]`), scales by 2D shoulder distance (`coords[11], coords[12]`, fallback `1.0` if `< 1e-5`), computes `pos_features` (`99`), `dist_features` (`33`, sequential `||coords[i] - coords[i+1]||` + trailing `0.0`), and `velocity` (`33`, Euclidean difference vs `self.prev_coords[track_id]`), concatenating into `(165,)` float32 vector.
  - `update(track_id, person_crop) -> Optional[Dict]`: Maintains `deque(maxlen=30)` per `track_id`. Returns `{"status": "collecting", ...}` when `< 30` frames; when `== 30`, calls `_predict(sequence)` and `_get_smoothed_prediction(track_id, raw_pred)`.
  - `_predict(sequence)`: Runs `self.model.predict`. If `confidence < self.confidence_threshold` (`0.55`) **and `class_id != 2`**, forces `class_id = 0` (`NonFight / Normal`). Thus **`Fall` (`class_id == 2`) bypasses the `0.55` confidence override** inside `_predict`, though `IncidentDetector` later checks `b_conf >= 0.50`.
  - `_get_smoothed_prediction(track_id, raw_pred)`: Majority vote (`np.bincount(history, minlength=3)`) over the last `smooth_window=7` predicted class IDs.
  - `_handle_failed_frame(track_id)`: Increments `fail_count[track_id]`. If `> max_fail_frames` (`20`), clears buffer and returns `"Pose Unavailable"`. If buffer already has `30` frames, returns `last_good_pred[track_id]` during temporary pose dropouts.

### 4.3 `backend/app/services/face_service.py`
- **`FaceDetectionService`:**
  - Primary engine (`"mediapipe_face"`): `vision.FaceDetector` using `weights/face/blaze_face_short_range.tflite`, `RunningMode.IMAGE`, `min_detection_confidence=0.45`. Filters detections `< 10x10` pixels and returns clamped `[x1, y1, x2, y2]`, `confidence`, and BGR `crop`.
  - Fallback engine (`"pose_landmarks"`): Only initialized if BlazeFace asset fails to load; uses `PoseLandmarker` (`num_poses=4`) facial landmarks `0..10` expanded with margins (`0.35` horizontal, `0.65` top, `0.35` bottom).

### 4.4 `backend/app/services/emotion_service.py`
- **`EmotionInferenceService`:**
  - `EMOTION_CLASSES = ["Surprise", "Fear", "Disgust", "Happy", "Sad", "Angry", "Neutral"]` (0-indexed RAF-DB mapping).
  - `__init__`: Loads `weights/emotion/rafdb_emotion_best.keras` with `compile=False` and runs a `(1, 224, 224, 3)` warm-up prediction.
  - `preprocess_crop(face_crop, input_format="BGR")`: Rejects `< 5x5` px or non-3-channel crops, converts BGR→RGB, resizes to `(224, 224)` (`cv2.INTER_AREA` downscale / `cv2.INTER_LINEAR` upscale), casts to `float32` in **`[0.0, 255.0]`** (no `/ 255.0` division because `EfficientNetB0` contains internal rescaling), and adds batch dim.
  - `predict_emotion`: Returns `{"emotion", "class_id", "confidence", "probabilities"}`.

### 4.5 `backend/app/services/association_service.py`
- **`FacePersonAssociationService`:**
  - Default parameters in service (`upper_body_ratio=0.40`, `min_containment=0.35`, `min_match_score=0.40`, `ambiguity_margin=0.15`), matching values passed by `VideoBehaviourPipeline`.
  - `compute_match_score(face_bbox, person_bbox)`:
    - Defines person head zone = top 40% of person bounding box (`head_zone_y2 = py1 + int(ph * 0.40)`).
    - Computes `containment = inter_area(face, head_zone) / face_area`. Rejects (`0.0`) if `containment < 0.35` and face center is outside the head zone.
    - Weighted composite match score: `0.55 * containment + 0.25 * alignment_score + 0.20 * v_score`, clipped to `[0.0, 1.0]`.
  - `associate_frame(person_tracks, face_detections)`:
    - Builds `[Num_Faces x Num_Persons]` score matrix.
    - Marks any face as `ambiguous` if `>= 2` persons score `>= 0.40` and `(top1 - top2) < 0.15`.
    - Performs greedy descending 1-to-1 matching on non-ambiguous pairs `>= 0.40`.
    - Sets unmatched persons to `emotion.status = "ambiguous"` (if near an ambiguous face) or `"unavailable"` (`"no_face_matched"` / `"no_face_detected"`).

### 4.6 `backend/app/services/risk_aggregator.py`
- **`RiskAggregator`:**
  - `BEHAVIOUR_WEIGHT = 0.7`, `EMOTION_WEIGHT = 0.3`.
  - `EMOTION_RISK_MAP = {"Angry": 1.0, "Disgust": 0.8, "Fear": 0.7, "Surprise": 0.6, "Sad": 0.4, "Neutral": 0.2, "Happy": 0.0}`.
  - `_behaviour_score`: `(P(Fight) + P(Fall)) * 0.7`.
  - `_raw_emotion_score`: `sum(P(label) * factor) * 0.3`, or `None` if unavailable.
  - `_smoothed_emotion_score`: Moving average over `deque(maxlen=smoothing_window)` (`smoothing_window=5`).
  - `aggregate(records)`: Computes `final_risk_score = behaviour_score + (emotion_score or 0.0)` and maps `< 0.30` → `"Low"`, `< 0.60` → `"Medium"`, `>= 0.60` → `"High"`.
  - **Crucial Fact:** While `VideoBehaviourPipeline.__init__` sets `self.risk_aggregator = RiskAggregator(smoothing_window=5)`, `aggregate()` is **never called** in `video_behaviour_pipeline.py`, `main.py`, or `incident_service.py`.

### 4.7 `backend/app/services/video_behaviour_pipeline.py`
- **`WebVideoWriter`:** Encodes MP4 via PyAV (`av.open(..., options={"movflags": "+faststart"})`, `libx264`, `yuv420p`, `crf=23`, `preset=fast`), rounding dimensions down to even integers. Falls back to OpenCV `VideoWriter` (`avc1`, `H264`, `mp4v`) if PyAV fails.
- **`VideoBehaviourPipeline`:**
  - `process_frame(...)`:
    1. Runs `self.yolo.track(frame, persist=True, classes=[0], conf=0.35, iou=0.50)`.
    2. For tracks with persistent YOLO ID (`raw_tid is not None`), pads bbox by 8% (`pad_w`, `pad_h`) and calls `self.behaviour_tracker.update(track_id, person_crop)`.
    3. For detections where YOLO returns `id=None` (`is_temporary_id = True`), matches locally to negative provisional IDs (`<= -1000`) via IoU `> 0.5` and centroid distance `<= 0.1 * max(w, h)` **for display only** — sets `status: "untracked"` without feeding `BehaviourTracker`.
    4. Cleans expired tracks unseen for `> max_missed_frames` (`30`).
    5. Runs `face_service.detect_faces` and `emotion_service.predict_emotion` for each detected face.
    6. Runs `association_service.associate_frame`.
    7. Renders HUD banner, adaptive font scales, non-overlapping pill collision placement (`find_non_overlapping_slot`), RED (`Fight`/`Fall`), GREEN (`Normal`), AMBER (`Collecting`/`Pose Unavailable`/`Untracked`) person boxes, and cyan face boxes.
  - `process_video(...)`: Calls `self.reset_all()` before & after, iterates video frames (up to `max_frames` if provided), invokes `incident_detector.process_frame` and `progress_callback(frame_idx, target_frames)`, writes annotated frames, returns full telemetry dict.

### 4.8 `backend/app/services/incident_service.py`
- **Evidence Validation (`resolve_approved_evidence_path` & `validate_evidence_file`):**
  - Blocks null bytes (`\x00`), path traversal (`..`), and paths outside `approved_evidence_dir`.
  - Restricts extensions to `{".jpg", ".jpeg", ".png", ".webp", ".bmp"}`.
  - Verifies existence, file type, `st_size > 0`, and full image decoding (`Image.open()` → `verify()` → reopen & `load()` with positive width/height).
  - Caches `(resolved_path_str, st_mtime_ns, st_size)` up to `2048` entries in an `OrderedDict` LRU cache (can be bypassed with `fresh=True`).
- **`IncidentDatabase`:** See [Section 9.4](#94-complete-database-architecture-and-schemas) for all 6 tables, indexes, WAL pragmas, and migrations.
  - `insert_incident(..., require_valid_evidence=True)`: Validates screenshot file on disk before inserting into `incidents` and auto-syncing a row in `evidence` (`id = f"ev_{inc_id}"`).
  - `update_review(...)`: Re-validates evidence on disk (`fresh=True`), enforces status in `{"pending", "reviewed", "dismissed", "audited"}`.
  - `list_incidents(..., evidence_only=False)`: When `evidence_only=True`, fetches batches of `200`, calls `get_valid_evidence_for_incidents()`, filters out any record whose file is missing/corrupt on disk, and paginates accurately.
  - `delete_incident` & `apply_retention_policy(retention_days=30)`: Deletes DB rows and unlinks verified files inside storage root.
- **`IncidentDetector`:**
  - Defaults: `min_persistence_frames=2`, `cooldown_frames=45`, `min_confidence=0.50`.
  - Ignores `tid is None or tid <= 0`.
  - Checks `is_high_risk_body`: `status == "predicted"`, risk `"High"` or class `1/2` (`Fight`/`Fall`), `b_conf >= 0.50`.
  - State machine per `track_id`: requires `2` consecutive high-risk frames to trigger `inc_{video_id[:8]}_{tid}_{frame_idx}`. Captures annotated frame via `_save_evidence_screenshot` (JPEG quality `88`) and validates before `insert_incident`. While high-risk continues, updates `end_frame` and `MAX(confidence)`. Once high-risk stops (or track vanishes), counts `45` frames of cooldown before closing `active_incident_id`.

### 4.9 `backend/app/services/auth_service.py` & `mentor_storage.py`
- **`UserManager`** (`storage/users.db`):
  - Password hashing: PBKDF2-HMAC-SHA256 (`200,000` iterations, 16-byte random hex salt, constant-time verification via `hmac.compare_digest`).
  - `register_mentor`: Normalizes email (lowercase, stripped) and class/section (collapsed whitespace, case-insensitive unique index `COLLATE NOCASE`). Rejects passwords `< 6` chars or mismatched confirm password. Generates `mentor_id = f"mentor_{secrets.token_hex(8)}"` and sets `storage_key = mentor_id` (legacy accounts created earlier in `users.db` had an independent random `mentor_<hex8>` `storage_key`).
  - Sessions: `secrets.token_urlsafe(32)`, 24-hour (`86400`s) expiration persisted in `users.db.sessions`.
- **`MentorStorageManager` & `MentorEnvironment`:**
  - Maps `storage_key` safely (sanitizing to `[alnum, '-', '_']` and verifying `is_relative_to(base_mentors_dir)` / prefix match).
  - Creates isolated directory tree `storage/mentors/<storage_key>/` with `incidents.db`, `evidence/`, `uploads/`, `outputs/`, `verification_frames/`, and dedicated `IncidentDatabase` + `IncidentDetector` instances cached in memory by `mentor_id` and `storage_key`.

### 4.10 `backend/app/services/cctv_service.py`
- **`CCTVSession`:** Opens RTSP stream via `cv2.VideoCapture(rtsp_url, cv2.CAP_FFMPEG)` in a daemon thread (`CCTV-<session_id>`). Masks credentials (`user:pass@`) via `_mask_url` before storing in `analysis_sessions`. Retries up to `3` failed reads with `0.5 * retry_count`s backoff. Encodes latest annotated frame as JPEG bytes in memory (`latest_frame_bytes`) for polling.

---

## 5. Complete System Architecture and Component Interactions

### 5.1 Architectural Layers
1. **Client SPA Layer (`frontend/`):** Static HTML/CSS/JS served directly by FastAPI (`/`, `/login`, `/register`, `/static/*`). Checks session via `GET /api/auth/me` immediately in `<head>` of `index.html`, redirecting HTTP `401` to `/login`. Uses `HttpOnly` cookie `ssms_session` automatically on same-origin `fetch()` calls.
2. **API & Concurrency Layer (`backend/app/main.py`):**
   - **Three Separate Lazy-Initialized Pipeline Singletons:**
     1. `_pipeline_instance` + `_video_pipeline_lock` (offline uploaded/sample video analysis).
     2. `_webcam_pipeline_instance` + `_webcam_pipeline_lock` (live browser camera frame stream).
     3. `_cctv_pipeline_instance` + `_cctv_pipeline_lock` (RTSP background stream).
   - Each singleton loads all 5 AI models into memory separately when first accessed by its respective modality! (If all three modes are used in one server lifetime, 3 copies of the 5 models exist in RAM/VRAM.)
3. **Authentication & Tenant Isolation Layer (`auth_service.py`, `mentor_storage.py`):**
   - `Depends(get_current_mentor)` reads `ssms_session` cookie or `Authorization: Bearer <token>`, queries `users.db` via `user_manager.get_session_mentor(token)`, and injects the mentor's `MentorEnvironment`.
   - **Anonymous Fallback Flag:** If `SSMS_ANONYMOUS_ACCESS=1` env var is set **or** `main.incident_db` is monkeypatched by a test fixture (`incident_db is not _DEFAULT_INCIDENT_DB`), `get_current_mentor` returns an anonymous `MentorEnvironment` pointing to the global/patched `incident_db`. Otherwise unauthenticated calls fail with HTTP `401`.
4. **AI Inference Pipeline Layer (`video_behaviour_pipeline.py` & sibling services):** Executes per-frame YOLO11+ByteTrack → MediaPipe Pose + BiLSTM → BlazeFace + EfficientNetB0 → `FacePersonAssociationService` → `IncidentDetector` → `WebVideoWriter`.
5. **Local Persistence Layer (`storage/`):** Central `users.db` + per-mentor `storage/mentors/<storage_key>/incidents.db` in SQLite WAL mode, paired with per-mentor disk directories for videos and evidence images.

---

## 6. Algorithms, Deep Learning Models, and Technical Approaches

### 6.1 Summary of All 5 Model Assets on Disk (`prjct2/weights/`)

| # | Module | File Path | File Size | Model / Framework | Input Tensor / Shape | Output |
| :-: | :--- | :--- | :---: | :--- | :--- | :--- |
| 1 | Person Detector & Tracker | `weights/yolo/yolo11n.pt` | `5,613,764` bytes (~5.35 MB) | Ultralytics YOLO11n + ByteTrack (`persist=True`, `classes=[0]`) | BGR video frame (`H x W x 3`) | Person bboxes `[x1, y1, x2, y2]`, `conf >= 0.35`, `iou=0.50`, integer track IDs |
| 2 | Pose Estimator | `weights/pose/pose_landmarker_lite.task` | `5,777,746` bytes (~5.51 MB) | MediaPipe Tasks `PoseLandmarker` (Lite, `IMAGE` mode) | RGB person crop (+8% pad) | 33 3D normalized body landmarks `(x, y, z)` + visibility |
| 3 | Behaviour Classifier | `weights/behaviour/behaviour_model_rich_165_v2_best.keras` | `6,259,180` bytes (~5.97 MB) | Custom Stacked BiLSTM (Keras `3.13.2`, `513,219` params) | `(batch, 30, 165)` float32 | Softmax over 3 classes: `NonFight / Normal`, `Fight`, `Fall` |
| 4 | Face Detector | `weights/face/blaze_face_short_range.tflite` | `229,746` bytes (~0.22 MB) | MediaPipe Tasks `FaceDetector` (BlazeFace short-range) | RGB full frame | Face bboxes `[x1, y1, x2, y2]`, `conf >= 0.45`, BGR crops (`>= 10x10` px) |
| 5 | Emotion Classifier | `weights/emotion/rafdb_emotion_best.keras` | `46,970,484` bytes (~44.79 MB) | Fine-tuned `EfficientNetB0` + classification head (`4,384,426` params) | `(batch, 224, 224, 3)` float32 RGB in `[0.0, 255.0]` | Softmax over 7 RAF-DB emotions (`Surprise`, `Fear`, `Disgust`, `Happy`, `Sad`, `Angry`, `Neutral`) |

*(Note: Zipped duplicates `behaviour_model_rich_165_v2_best.keras.zip` (6,259,180 bytes) and `rafdb_emotion_best.keras.zip` (46,970,484 bytes) also reside at the root of `prjct2/`.)*

### 6.2 Exact Neural Network Architectures (Verified from Saved `.keras` `config.json` & Notebooks)

#### A. BiLSTM Behaviour Model (`behaviour_model_rich_165_v2_best.keras`, saved `2026-09-24@07:21:15` with Keras `3.13.2`)
Sequential model (`513,219` total parameters: `513,091` trainable, `128` non-trainable):
1. `Input(shape=(30, 165))`
2. `Bidirectional(LSTM(128, return_sequences=True))` → `(None, 30, 256)`, `301,056` params
3. `Dropout(0.35)`
4. `Bidirectional(LSTM(64, return_sequences=True))` → `(None, 30, 128)`, `164,352` params
5. `Dropout(0.35)`
6. `Bidirectional(LSTM(32, return_sequences=True))` → `(None, 30, 64)`, `41,216` params
7. `Dropout(0.30)`
8. `GlobalAveragePooling1D()` → `(None, 64)`
9. `Dense(64, activation='relu')` → `4,160` params
10. `BatchNormalization()` → `256` params (`128` non-trainable)
11. `Dropout(0.35)`
12. `Dense(32, activation='relu')` → `2,080` params
13. `Dropout(0.25)`
14. `Dense(3, activation='softmax')` → `99` params
- **Loss Function:** Multi-class Focal Loss ($\gamma = 2.0, \alpha = 0.25$): $\text{FL}(y, \hat{y}) = \sum_c \alpha y_c (1 - \hat{y}_c)^\gamma (-\log \hat{y}_c)$.

#### B. EfficientNetB0 Emotion Model (`rafdb_emotion_best.keras`, saved `2026-09-21@06:51:42` with Keras `3.13.2`)
Functional model (`4,384,426` total parameters: `3,563,523` trainable, `820,903` non-trainable):
1. `Input(shape=(224, 224, 3))`
2. `Sequential(name="augmentation")`: `RandomFlip("horizontal")`, `RandomRotation(0.08)`, `RandomZoom(0.10)`, `RandomContrast(0.10)` (active only during training)
3. `EfficientNetB0(include_top=False, weights="imagenet", input_shape=(224, 224, 3))` called with `training=True` in training graph; earlier layers frozen (`base_model.layers[:-80]` non-trainable, last 80 layers fine-tuned)
4. `GlobalAveragePooling2D()`
5. `BatchNormalization()`
6. `Dropout(0.4)`
7. `Dense(256, activation="relu")`
8. `Dropout(0.3)`
9. `Dense(7, activation="softmax")`
- **Loss & Optimizer:** `SparseCategoricalCrossentropy()` with `AdamW(learning_rate=1e-4, weight_decay=1e-5)`.

### 6.3 Pose Feature Engineering (`165` Features per Frame)
Verified directly in `behaviour_tracker (1).py` lines 115–156:
1. Extract 33 `(x, y, z)` MediaPipe landmarks. Reject frame if `mean(|x, y|) < 0.005`.
2. **Translation Normalization:** Subtract hip midpoint $\mathbf{h} = \frac{\mathbf{L}_{23} + \mathbf{L}_{24}}{2}$.
3. **Scale Normalization:** Divide by 2D shoulder width $s = \|\mathbf{L}_{11}[:2] - \mathbf{L}_{12}[:2]\|_2$ (fallback `1.0` if $s < 10^{-5}$).
4. **Vector Concatenation (`165` dimensions):**
   - **99 Position Features:** Flattened normalized `(33, 3)` coordinates.
   - **33 Adjacent Joint Distances:** Euclidean distance between consecutive landmark indices $\|\mathbf{L}_i - \mathbf{L}_{i+1}\|_2$ for $i = 0 \dots 31$ (`32` distances) plus `0.0` padding at index `32` (`33` values). *(Note: this computes sequential index-to-index distances $0 \to 1, 1 \to 2, \dots, 31 \to 32$ rather than anatomical limb pairs.)*
   - **33 Joint Velocities:** Frame-to-frame Euclidean displacement $\|\mathbf{L}_i^{(t)} - \mathbf{L}_i^{(t-1)}\|_2$ for each of the 33 landmarks relative to `self.prev_coords[track_id]` (zeros on first frame).

---

## 7. Dataset Information and Preprocessing Methods

### 7.1 Behaviour Recognition Dataset (`Untitled5 (2).ipynb`)
- **Source Observed:** Pre-extracted numpy arrays loaded from Google Drive: `/content/drive/MyDrive/BehaviourRisk_System/final_dataset_rich/final_X_rich.npy` and `final_y.npy` (alongside an earlier 99-feature `final_X.npy` of shape `(11976, 30, 99)`).
- **Raw Video Provenance:** **Cannot be determined from repository** (see Section 16). Only the preprocessed sequence tensors are referenced.
- **Dimensions & Class Mapping:**
  - `X` shape: `(11976, 30, 165)` (11,976 sequences of 30 frames × 165 features).
  - Original class distribution:
    - `0` (`NonFight / Normal`): `5,719` sequences (`47.75%`)
    - `1` (`Fight`): `6,110` sequences (`51.02%`)
    - `2` (`Fall`): `147` sequences (`1.23%`)
- **Resampling & Train/Validation Split (Critical Observation):**
  - Minority class `Fall` (`147` samples) was oversampled with replacement (`sklearn.utils.resample(..., replace=True, n_samples=2500, random_state=42)`) to `2,500` sequences, yielding `14,329` total sequences (`5719` NonFight, `6110` Fight, `2500` Fall).
  - **Stratified 80/20 split (`train_test_split(..., test_size=0.2, random_state=42, stratify=y_balanced)`) was executed AFTER oversampling:**
    - Training set: `11,463` sequences `(11463, 30, 165)`
    - Validation set: `2,866` sequences `(2866, 30, 165)` (`1,144` NonFight, `1,222` Fight, `500` Fall).
  - Because oversampling occurred prior to splitting, the `500` `Fall` validation sequences are resampled duplicates from the same `147` original `Fall` sequences present in `X_train` (train-validation leakage for the `Fall` class).
  - **No separate held-out test set** exists in `Untitled5 (2).ipynb`.
  - In v2 (`Cell 6`, producing `behaviour_model_rich_165_v2_best.keras`), custom class weights `{0: 1.8, 1: 1.0, 2: 1.2}` were set manually to increase `NonFight` penalty and curb false-positive `Fight` predictions.

### 7.2 Facial Emotion Dataset (`Untitled15.ipynb`)
- **Source Observed:** Kaggle `shuvoalok/raf-db-dataset` (RAF-DB aligned images), downloaded in Colab (`37.7 MB` zip).
- **Split Sizes & Class Distribution:**
  - Original `train_labels.csv`: `12,271` images (`Surprise: 1290`, `Fear: 281`, `Disgust: 717`, `Happy: 4772`, `Sad: 1982`, `Angry: 705`, `Neutral: 2524`).
  - Stratified 90/10 split (`random_state=42`) of `train_df`:
    - **Train:** `11,043` (`Surprise: 1161`, `Fear: 253`, `Disgust: 645`, `Happy: 4295`, `Sad: 1784`, `Angry: 634`, `Neutral: 2271`).
    - **Validation:** `1,228` (`Surprise: 129`, `Fear: 28`, `Disgust: 72`, `Happy: 477`, `Sad: 198`, `Angry: 71`, `Neutral: 253`).
  - **Official Test Set (`test_labels.csv`):** `3,068` completely held-out images (`Surprise: 329`, `Fear: 74`, `Disgust: 160`, `Happy: 1185`, `Sad: 478`, `Angry: 162`, `Neutral: 680`).
- **Preprocessing & Imbalance Handling:**
  - Decoded as 3-channel RGB, resized to `224x224`, cast to `float32` (`[0.0, 255.0]`), batched at `32`.
  - Balanced `class_weight` computed from `train_labels`: `{0 (Surprise): 1.3588, 1 (Fear): 6.2355, 2 (Disgust): 2.4458, 3 (Happy): 0.3673, 4 (Sad): 0.8843, 5 (Angry): 2.4883, 6 (Neutral): 0.6947}`.
  - Training augmentation layers: horizontal flip, rotation (`0.08`), zoom (`0.10`), contrast (`0.10`).

---

## 8. Complete Input-to-Output Processing Workflows

### 8.1 Uploaded / Sample Video Analysis Workflow
1. **Ingestion:** User selects a file (`POST /api/upload`) or sample asset (`POST /api/use-sample/{name}`). Backend assigns 12-hex `video_id`, validates OpenCV readability, dimensions (`w, h > 0`), and frame count (`fc > 0`), saves to `storage/mentors/<storage_key>/uploads/<video_id>_<filename>`, registers in in-memory `video_registry`.
2. **Execution (`POST /api/analyze/{video_id}`):**
   - Acquires `_video_pipeline_lock`, creates `analysis_sessions` record (`status="processing"`), resets `mentor.incident_detector` with new `session_id`.
   - Frontend polls `GET /api/progress/{video_id}` every `500ms`.
   - Pipeline reads frame-by-frame up to `max_frames`: YOLO11+ByteTrack → MediaPipe Pose + BiLSTM → BlazeFace + EfficientNetB0 → `FacePersonAssociationService` → `IncidentDetector.process_frame()` → annotation rendering → `WebVideoWriter` (`outputs/<video_id>_annotated.mp4`).
3. **Persistence:** Inserts per-track summaries into `tracks`, updates `analysis_sessions` (`status="completed"`, `metrics_json` storing `response_data`), writes `outputs/<video_id>_result.json`, caches result in `analysis_progress[video_id]`.
4. **Playback & Display:** Frontend mounts `/api/video/{video_id}/input` and `/api/video/{video_id}/annotated` in HTML5 `<video>` tags and refreshes `/api/incidents`.

### 8.2 Live Browser Webcam Workflow
1. Frontend requests webcam via `navigator.mediaDevices.getUserMedia({video: {width: {ideal: 640}, height: {ideal: 480}, facingMode: "user"}, audio: false})`.
2. Calls `POST /api/webcam/start` (resets `_webcam_pipeline_instance`, creates `ses_cam_<hex8>` in `mentor.incident_db`).
3. Every `~220ms` (throttled by `camFrameInFlight`), draws `<video>` to hidden `<canvas>`, encodes `toDataURL("image/jpeg", 0.75)`, sends to `POST /api/webcam/frame`.
4. Backend decodes JPEG → runs `get_webcam_pipeline().process_frame()` (preserving temporal BiLSTM buffers across frames) → feeds `IncidentDetector` → returns base64 annotated JPEG + per-person telemetry + `new_incidents`.
5. On stop, `POST /api/webcam/stop` updates `analysis_sessions` (`status="completed"`) and resets pipeline buffers.

### 8.3 IP CCTV RTSP Workflow
1. User inputs `rtsp://...` URL and optional camera name (`POST /api/cctv/start`).
2. `_validate_rtsp_url` enforces `rtsp` scheme, resolves DNS, and restricts IP to private non-loopback networks (`ip.is_private and not ip.is_loopback` via `_is_allowed_ip`).
3. `CCTVSession` opens `cv2.VideoCapture(rtsp_url, cv2.CAP_FFMPEG)` in a background thread, feeds `get_cctv_pipeline().process_frame()` + `mentor.incident_detector.process_frame()`, encodes JPEG to `latest_frame_bytes`.
4. Frontend polls `GET /api/cctv/frame?session_id=...` every `200ms`.

### 8.4 Incident Detection, Evidence Capture, Review & Identity Linkage
1. Only persistent tracks (`tid > 0`) with `status == "predicted"`, High Risk (`Fight`/`Fall`), and `b_conf >= 0.50` count toward persistence (`min_persistence_frames=2`).
2. On frame 2 of high risk: generates `inc_{video_id[:8]}_{tid}_{frame_idx}`, writes JPEG screenshot (`quality=88`) to `mentor.evidence_dir`, validates with `validate_evidence_file(..., fresh=True)`, and inserts into `incidents` + `evidence`.
3. Subsequent high-risk frames update `end_frame` and `MAX(confidence)`. Absence of high risk for `45` frames (`cooldown_frames`) resets the state machine.
4. Clicking **"View Saved Evidence"** expands the gallery (`GET /api/incidents/evidence-review?status=pending`). Clicking **"Review & Audit"** opens a modal displaying evidence + metadata (`PATCH /api/incidents/{id}/review`). Submitting updates `review_status` (`reviewed`/`dismissed`) and removes the card from pending queues into Audit History.
5. **"Link Person"** populates registered persons (`GET /api/verified-persons`) and records manual association (`POST /api/sessions/{session_id}/tracks/{track_id}/link` or `/api/incidents/{id}/link-person`).

---

## 9. Frontend, Backend, APIs, and Database Implementation

### 9.1 Frontend Architecture (`frontend/`)
- **`login.html` & `register.html`:** Standalone glassmorphic auth pages matching the teal/aqua theme (`#26758A`, `#19A6B5`, `#173B49`, `#DDEDEC`).
- **`index.html` & `dashboard.js`:**
  - Immediate inline `<script>` auth guard calling `/api/auth/me` before body JS initializes.
  - Displays logged-in `name` and `class_section` in header alongside `#systemHealthBadge` and `#btnLogout`.
  - Auto-restores latest mentor video/session/players on load via `GET /api/dashboard/latest-state`.
  - Note: Previous dashboard telemetry/distribution/pipeline-architecture sections were intentionally removed from the UI (underlying backend calculations remain active).
  - Note: `frontend/index.html` does **not** expose a UI modal/form to *create* `verified_persons` (only a dropdown inside `#linkPersonModal` calling `GET /api/verified-persons`, whereas `POST /api/verified-persons` exists on the backend).

### 9.2 Complete FastAPI Endpoint Reference (`backend/app/main.py`)

| Method | Path | Auth Required? | Purpose & DB Operations |
| :---: | :--- | :---: | :--- |
| `GET` | `/` | Redirects HTML to `/login` if unauth | Serves `frontend/index.html` |
| `GET` | `/login`, `/register` | No | Serves `login.html` / `register.html` |
| `GET` | `/static/*` | No | Serves CSS/JS static assets from `frontend/` |
| `POST` | `/api/auth/register` | No | Validates fields, inserts `users.db.mentors` + `sessions`, provisions `storage/mentors/<storage_key>/incidents.db`, sets `ssms_session` cookie |
| `POST` | `/api/auth/login` | No | Verifies PBKDF2 hash in `users.db.mentors`, inserts `users.db.sessions`, sets cookie |
| `POST` | `/api/auth/logout` | Cookie/Bearer | Deletes token from `users.db.sessions`, deletes cookie |
| `GET` | `/api/auth/me` | Yes (`get_current_mentor`) | Returns `{authenticated: true, mentor: {...}}` |
| `GET` | `/api/dashboard/latest-state` | Yes | Reads latest `analysis_sessions` / uploads / `result.json` from mentor DB & disk |
| `GET` | `/api/health` | No | Returns status, `storage_mode`, `pipeline_initialized`, 5 model descriptions, formats |
| `GET` | `/api/sample-videos` | **No** | Lists `.mp4` files in `tests/assets` (excluding `*output*`) |
| `POST` | `/api/use-sample/{sample_name}` | Yes | Copies sample video to `mentor.upload_dir` |
| `POST` | `/api/upload` | Yes | Validates extension & OpenCV readability, saves to `mentor.upload_dir` |
| `POST` | `/api/analyze/{video_id}` | Yes (cross-mentor blocked) | Creates `analysis_sessions`, runs `VideoBehaviourPipeline`, inserts `tracks`, `incidents`, `evidence`, updates session & writes `<id>_result.json` |
| `GET` | `/api/progress/{video_id}` | **No** | Returns in-memory `analysis_progress[video_id]` (includes result payload on completion) |
| `GET` | `/api/video/{video_id}/input` | Yes (with global fallback) | Streams input video from `mentor.upload_dir` (falls back to `UPLOAD_DIR`) |
| `GET` | `/api/video/{video_id}/annotated` | Yes (with global fallback) | Streams `mentor.output_dir/<id>_annotated.mp4` (falls back to `OUTPUT_DIR`) |
| `GET` | `/api/incidents` | Yes | Filtered list (`status`, `video_id`, `session_id`, `behaviour`, `evidence_only`, `refresh`) from `mentor.incident_db` |
| `GET` | `/api/incidents/evidence-review` | Yes | Same as `/api/incidents` with `evidence_only=True` forced |
| `GET` | `/api/incidents/stats/summary` | Yes | Returns pending/reviewed/dismissed/evidence-backed counts |
| `GET` | `/api/incidents/{incident_id}` | Yes | Single sanitized incident record |
| `GET` | `/api/incidents/{incident_id}/evidence` | Yes | Validates & streams JPEG/image evidence (`evidence_id` optional) |
| `PATCH` | `/api/incidents/{incident_id}/review` | Yes | Re-validates evidence on disk; updates `review_status`, `reviewer_notes`, `reviewed_at`, `reviewed_by` |
| `DELETE` | `/api/incidents/{incident_id}` | Yes | Deletes incident & evidence rows + unlinks safe disk image |
| `POST` | `/api/incidents/retention/apply` | Yes | Deletes incidents/evidence older than `retention_days` (`1..365`) |
| `GET` | `/api/sessions` | Yes | Lists `analysis_sessions` in `mentor.incident_db` |
| `GET` | `/api/sessions/{session_id}` | Yes | Returns session, `tracks`, and sanitized `incidents` |
| `GET` | `/api/verified-persons` | Yes | Lists `verified_persons` |
| `POST` | `/api/verified-persons` | Yes | Upserts `verified_persons` record |
| `POST` | `/api/sessions/{session_id}/tracks/{track_id}/link` | Yes | Validates evidence if `incident_id` provided; upserts `person_track_associations` |
| `POST` | `/api/incidents/{incident_id}/link-person` | Yes | Requires valid evidence; links incident's track to `verified_persons` |
| `POST` | `/api/webcam/start` | Yes | Starts global `_webcam_session`, creates `ses_cam_*` in `mentor.incident_db` |
| `POST` | `/api/webcam/frame` | Yes | Processes base64 frame via `_webcam_pipeline_instance`, triggers `mentor.incident_detector` |
| `POST` | `/api/webcam/stop` | Yes | Stops `_webcam_session`, finalizes DB session |
| `GET` | `/api/webcam/status` | **No** | Returns global `_webcam_session` counters |
| `POST` | `/api/cctv/start` | Yes | Validates private RTSP URL, launches `CCTVSession` with `mentor.incident_db` |
| `POST` | `/api/cctv/stop` | **No** | Stops session in `_cctv_sessions`, updates DB `status="stopped"` |
| `GET` | `/api/cctv/status` | **No** | Lists active `_cctv_sessions` |
| `GET` | `/api/cctv/frame` | **No** | Returns latest base64 JPEG from `_cctv_sessions` |

### 9.3 Complete Database Architecture and Schemas

#### A. Central Authentication Database: `storage/users.db`
Verified via read-only `sqlite_master` inspection (`journal_mode=wal`, 15 mentors & 23 sessions currently on disk):

1. **Table `mentors`:**
   - `mentor_id TEXT PRIMARY KEY`
   - `name TEXT NOT NULL`
   - `email TEXT NOT NULL COLLATE NOCASE` (Unique Index `idx_mentors_email` on `email COLLATE NOCASE`)
   - `password_hash TEXT NOT NULL`
   - `password_salt TEXT NOT NULL`
   - `class_section TEXT NOT NULL COLLATE NOCASE` (Unique Index `idx_mentors_section` on `class_section COLLATE NOCASE`)
   - `storage_key TEXT NOT NULL UNIQUE`
   - `created_at REAL NOT NULL`
2. **Table `sessions`:**
   - `session_token TEXT PRIMARY KEY`
   - `mentor_id TEXT NOT NULL` (`FOREIGN KEY(mentor_id) REFERENCES mentors(mentor_id) ON DELETE CASCADE`)
   - `created_at REAL NOT NULL`
   - `expires_at REAL NOT NULL`
   - Indexes: `idx_sessions_mentor(mentor_id)`, `idx_sessions_expires(expires_at)`

#### B. Application Databases (`storage/mentors/<storage_key>/incidents.db` & legacy `storage/incidents.db`)
Verified via read-only `sqlite_master` inspection (`journal_mode=wal`, `busy_timeout=30000`, `synchronous=NORMAL`, `timeout=30.0`):

1. **Table `analysis_sessions`:**
   - `id TEXT PRIMARY KEY`, `video_id TEXT NOT NULL`, `source_filename TEXT NOT NULL`, `total_frames INTEGER NOT NULL`, `fps REAL NOT NULL`, `status TEXT NOT NULL`, `created_at REAL NOT NULL`, `completed_at REAL`, `metrics_json TEXT`
   - Indexes: `idx_sessions_video_id(video_id)`, `idx_sessions_created_at(created_at)`
2. **Table `tracks`:**
   - `id TEXT PRIMARY KEY`, `session_id TEXT NOT NULL` (`FOREIGN KEY(session_id) REFERENCES analysis_sessions(id)`), `track_id INTEGER NOT NULL`, `is_persistent INTEGER NOT NULL DEFAULT 1`, `first_frame INTEGER NOT NULL`, `last_frame INTEGER NOT NULL`, `total_frames INTEGER NOT NULL`, `primary_behaviour TEXT`, `primary_emotion TEXT`, `highest_conf REAL`, `highest_risk TEXT`, `metadata_json TEXT`
   - Indexes: `idx_tracks_session_id(session_id)`, `idx_tracks_track_id(track_id)`
3. **Table `incidents`:**
   - `id TEXT PRIMARY KEY`, `video_id TEXT NOT NULL`, `source_filename TEXT NOT NULL`, `track_id INTEGER`, `behaviour_label TEXT NOT NULL`, `confidence REAL NOT NULL`, `risk_level TEXT NOT NULL`, `start_frame INTEGER NOT NULL`, `end_frame INTEGER NOT NULL`, `event_time_sec REAL NOT NULL`, `evidence_image_path TEXT`, `associated_emotion TEXT`, `emotion_confidence REAL`, `review_status TEXT NOT NULL DEFAULT 'pending'`, `reviewer_notes TEXT DEFAULT ''`, `reviewed_at REAL`, `reviewed_by TEXT`, `created_at REAL NOT NULL`, `updated_at REAL NOT NULL`, `dedup_signature TEXT`, `session_id TEXT`
   - Indexes: `idx_incidents_video_id`, `idx_incidents_session_id`, `idx_incidents_review_status`, `idx_incidents_behaviour`, `idx_incidents_created_at`
   - Note: `incidents` does **not** declare a SQLite `FOREIGN KEY` on `session_id`, because `session_id` was added via `ALTER TABLE incidents ADD COLUMN session_id TEXT;` migration for backward compatibility.
4. **Table `evidence`:**
   - `id TEXT PRIMARY KEY`, `incident_id TEXT NOT NULL` (`FOREIGN KEY(incident_id) REFERENCES incidents(id)`), `session_id TEXT`, `frame_idx INTEGER NOT NULL`, `timestamp_sec REAL NOT NULL`, `file_path TEXT NOT NULL`, `created_at REAL NOT NULL`
   - Indexes: `idx_evidence_incident_id(incident_id)`, `idx_evidence_session_id(session_id)`
5. **Table `verified_persons`:**
   - `id TEXT PRIMARY KEY`, `official_id TEXT UNIQUE NOT NULL`, `full_name TEXT NOT NULL`, `role TEXT NOT NULL DEFAULT 'student'`, `profile_photo_path TEXT`, `notes TEXT DEFAULT ''`, `created_at REAL NOT NULL`
   - Index: `idx_verified_persons_official_id(official_id)`
6. **Table `person_track_associations`:**
   - `id TEXT PRIMARY KEY`, `session_id TEXT NOT NULL`, `track_id INTEGER NOT NULL`, `person_id TEXT NOT NULL` (`FOREIGN KEY(person_id) REFERENCES verified_persons(id)`), `linked_by TEXT NOT NULL`, `linked_at REAL NOT NULL`, `notes TEXT DEFAULT ''`
   - Index: `idx_associations_session_track(session_id, track_id)`

> **Note:** There is **no** separate `incident_reviews` table. Review status, reviewer notes, reviewer identity, and review timestamp are stored directly as columns on `incidents`. Also note that `IncidentDatabase._get_connection()` does **not** execute `PRAGMA foreign_keys = ON;` (unlike `UserManager._get_connection()`, which does).

---

## 10. Available Training Results, Evaluation Metrics, and Experimental Evidence

All quantitative model results discovered in the repository come from the two Colab training notebooks (`Untitled15.ipynb` and `Untitled5 (2).ipynb`).

### 10.1 BiLSTM Behaviour Model Evaluation (`Untitled5 (2).ipynb`)

#### Variant 1 (`behaviour_model_rich_165_best.keras`, Cell 5 — Balanced Class Weights, Dropout 0.30/0.30/0.25/0.30/0.20, LR `1e-3`):
- EarlyStopping stopped at Epoch 28, restored **Epoch 16** weights (`val_loss = 0.0241`, `val_accuracy = 0.8294`).
- Validation Classification Report (`support = 2,866`):
  - `NonFight`: Precision `0.88`, Recall `0.66`, F1 `0.76` (`1,144`)
  - `Fight`: Precision `0.76`, Recall `0.92`, F1 `0.83` (`1,222`)
  - `Fall`: Precision `0.92`, Recall `1.00`, F1 `0.96` (`500`)
  - Macro Avg F1: `0.85`, Weighted Avg F1: `0.82`
- Confusion Matrix (`[[756, 346, 42], [101, 1121, 0], [0, 0, 500]]`)

#### Variant 2 (Deployed Runtime Model: `behaviour_model_rich_165_v2_best.keras`, Cell 6 — Custom Weights `{0: 1.8, 1: 1.0, 2: 1.2}`, Dropout 0.35/0.35/0.30/0.35/0.25, LR `7e-4`):
- **Important Checkpoint Discrepancy Observed in Cell 6 Output:**
  - `ModelCheckpoint` monitored `val_accuracy` and saved `behaviour_model_rich_165_v2_best.keras` at **Epoch 35** (`val_accuracy = 0.87125`, `val_loss = 0.0329`, `train_accuracy = 0.9279`).
  - `EarlyStopping` monitored `val_loss` (`patience=12`), stopped at Epoch 36, and restored **Epoch 24** weights (`val_loss = 0.0241`, `val_accuracy = 0.8430`) into memory for final evaluation & saving as `v2_final.keras`.
  - Therefore, the confusion matrix and classification report printed in Cell 6 reflect **Epoch 24 (`v2_final`)**, NOT the **Epoch 35 (`v2_best`)** checkpoint deployed in `weights/behaviour/behaviour_model_rich_165_v2_best.keras`:
  - **Epoch 24 Evaluation Metrics (`val_loss = 0.0241`, `val_accuracy = 0.8430`, `support = 2,866`):**
    - `NonFight`: Precision `0.80`, Recall `0.81`, F1 `0.81` (`1,144`)
    - `Fight`: Precision `0.84`, Recall `0.81`, F1 `0.82` (`1,222`)
    - `Fall`: Precision `0.94`, Recall `1.00`, F1 `0.97` (`500` — inflated due to oversampling from 147 sequences before split)
    - Macro Avg: Precision `0.86`, Recall `0.87`, F1 `0.87`
    - Weighted Avg: Precision `0.84`, Recall `0.84`, F1 `0.84`
  - **Epoch 24 Confusion Matrix:** `[[931, 182, 31], [237, 985, 0], [0, 0, 500]]` (reduced `NonFight`→`Fight` false positives from `346` in v1 down to `182` in v2).

### 10.2 EfficientNetB0 Emotion Model Evaluation (`Untitled15.ipynb`, Cells 20–23)
- Best validation checkpoint at **Epoch 15** (`val_accuracy = 0.76140`), early stopping triggered at Epoch 21.
- **Held-out Official RAF-DB Test Set (`3,068` images):**
  - **Test Accuracy:** `0.7575` (`75.75%`)
  - **Test Loss:** `0.7530`
  - **Per-Class Classification Report:**
    - `Surprise`: Precision `0.6731`, Recall `0.8511`, F1 `0.7517` (`329`)
    - `Fear`: Precision `0.5467`, Recall `0.5541`, F1 `0.5503` (`74`)
    - `Disgust`: Precision `0.4211`, Recall `0.5500`, F1 `0.4770` (`160`)
    - `Happy`: Precision `0.9671`, Recall `0.7949`, F1 `0.8726` (`1,185`)
    - `Sad`: Precision `0.6974`, Recall `0.7908`, F1 `0.7412` (`478`)
    - `Angry`: Precision `0.6166`, Recall `0.7346`, F1 `0.6704` (`162`)
    - `Neutral`: Precision `0.7223`, Recall `0.7000`, F1 `0.7110` (`680`)
    - **Macro Avg:** Precision `0.6635`, Recall `0.7108`, F1 `0.6820`
    - **Weighted Avg:** Precision `0.7822`, Recall `0.7575`, F1 `0.7643`

### 10.3 Software Verification & Test Suites (`prjct2/tests/`)
27 Python test/verification scripts exist covering model sanity checks (`test_behaviour_model.py`, `test_emotion_model.py`, `test_pose_and_yolo.py`), pipeline integration (`test_unified_pipeline.py`, `test_stage9b_fixes.py`, `test_stage9c_end_to_end_real_video.py`, `test_full_video_verification.py`), CCTV/webcam/API/regression tests (`test_cctv_api.py`, `test_bugfix_regressions.py`, `test_dashboard_tracking_and_deduplication.py`), evidence lifecycle (`test_evidence_review.py`, `test_evidence_storage_and_audit_lifecycle.py`), and multi-mentor DB isolation (`test_mentor_login_and_isolated_databases.py`).  
*(Note: No fresh full-suite `pytest` execution was run during this strictly read-only analysis.)*

---

## 11. Actual Technical Contributions and Distinctive Implementation Features

1. **Decoupled Dual-Branch Architecture with Explicit Ethics Guardrails:** Body behaviour and facial emotion run in separate branches; facial emotion never triggers incidents or overrides body risk, and automated biometric facial recognition is deliberately excluded.
2. **Upper-Body Geometric Containment & Ambiguity Rejection (`FacePersonAssociationService`):** Replaces ad-hoc bounding-box overlaps with a top-40% head-zone score (`0.55*containment + 0.25*alignment + 0.20*vertical`) plus a top-2 candidate margin check (`0.15`) to avoid misattributing faces in crowded interactions.
3. **Resilient Pose-Dropout Handling (`BehaviourTracker`):** Keeps sequence collection resilient (`fail_count <= 20`) during brief motion-blur/occlusion dropouts while retaining `last_good_pred`, paired with `7`-frame majority-vote temporal smoothing and explicit prevention of buffer pollution from unassigned negative YOLO track IDs.
4. **Disk-Verified Evidence-First Incident Persistence:** Incidents cannot be stored (`insert_incident(..., require_valid_evidence=True)`) or reviewed (`update_review`) unless an actual JPEG inside the approved mentor evidence directory passes path-containment, byte-size, and full `PIL.Image` decode checks (memoized via `(path, mtime_ns, size)` LRU cache).
5. **Browser-Playable PyAV H.264 Encoding & Anti-Collision Annotation Layout:** Uses `libx264`/`yuv420p`/`+faststart` with even-dimension clamping and a spiral search collision-avoidance algorithm (`find_non_overlapping_slot`) for HUD/label pills.
6. **Two-Tier Multi-Mentor Local SQLite Isolation:** Central `users.db` enforces 1-mentor-per-section and maps each mentor to a self-contained SQLite WAL database (`incidents.db`) and isolated media directories, combined with automatic session restoration (`GET /api/dashboard/latest-state`) across logouts and restarts.

---

## 12. Implemented, Partially Implemented, Disconnected, and Incomplete Functionalities

| Status | Feature / Component | Exact Evidence in Codebase |
| :--- | :--- | :--- |
| **Implemented** | Multi-mentor auth (`users.db`), isolated DBs (`incidents.db`), PBKDF2 hashing, unique section enforcement | `auth_service.py`, `mentor_storage.py`, `login.html`, `register.html` |
| **Implemented** | Video upload, sample selection, H.264 annotated generation, progress polling, state restoration | `main.py`, `video_behaviour_pipeline.py`, `dashboard.js` |
| **Implemented** | Live webcam (`getUserMedia` → base64 JPEG → backend pipeline → annotated JPEG + incidents) | `main.py` (`/api/webcam/*`), `dashboard.js`, `index.html` |
| **Implemented** | 5-model inference + geometric face-person association + incident persistence/cooldown + JPEG evidence verification | `behaviour_tracker (1).py`, `face_service.py`, `emotion_service.py`, `association_service.py`, `incident_service.py` |
| **Implemented** | Evidence-backed review queue, review modal, audit history persistence, retention API (`apply_retention_policy`) | `incident_service.py`, `main.py`, `dashboard.js` |
| **Partially Implemented** | **Verified Person Registry UI:** `GET`/`POST /api/verified-persons` and linking modal (`#linkPersonModal`) exist, **but** no UI form exists in `index.html` to register new `verified_persons` | `main.py` lines 1317–1340 vs `index.html` lines 644–680 |
| **Partially Implemented** | **IP CCTV RTSP Isolation & Session Controls:** `cctv_start` injects `mentor.incident_db`, **but** `/api/cctv/stop`, `/api/cctv/status`, `/api/cctv/frame` have no `Depends(get_current_mentor)` auth check and share a global `_cctv_sessions` dict | `main.py` lines 1923–1995 |
| **Partially Implemented** | **Webcam Multi-Tenancy:** `/api/webcam/start|frame|stop` require mentor auth, **but** use a single global `_webcam_session` dict (only 1 webcam stream server-wide) and `/api/webcam/status` is unauthenticated | `main.py` lines 133–147, 1544–1871 |
| **Partially Implemented** | **Video & Progress Scoping:** `GET /api/progress/{video_id}` lacks `get_current_mentor` auth; `stream_input_video` and `stream_annotated_video` fall back to global `UPLOAD_DIR`/`OUTPUT_DIR` if missing in mentor dir | `main.py` lines 470–482, 1064–1100 |
| **Disconnected / Unused** | **`RiskAggregator` (70:30 weighting & emotion smoothing):** Class is complete and instantiated in `VideoBehaviourPipeline.__init__`, **but never invoked** in runtime pipeline (`aggregate()` unused) | `risk_aggregator.py`, `video_behaviour_pipeline.py` line 206, `test_risk_aggregator.py` |
| **Incomplete / Missing** | **Packaging & Documentation:** No `requirements.txt`, `pyproject.toml`, `README.md`, or `.env.example`; `scratch/db_check.py` is outdated (`start_ts`, `final_risk_score`) | Repo root inspection |
| **Incomplete / Missing** | **Audit Log Table / Retention Trigger UI / Password Reset / HTTPS:** No separate `incident_reviews` history table (single current audit state on `incidents`), no UI button for retention cleanup, no password reset flow, plain HTTP on `127.0.0.1:8050` | `incident_service.py`, `main.py`, `index.html` |

---

## 13. Technical Limitations and Missing Experimental Information

1. **Train/Validation Leakage in BiLSTM `Fall` Class (`Untitled5 (2).ipynb`):** Oversampling `147` `Fall` sequences to `2,500` **before** `train_test_split` caused validation `Fall` samples (`500`) to overlap with training sequences (`recall = 1.00` is inflated).
2. **Checkpoint Selection Mismatch (`Untitled5 (2).ipynb` Cell 6):** Saved `v2_best.keras` corresponds to Epoch 35 (`val_accuracy = 0.87125`), whereas printed classification report/confusion matrix were evaluated on Epoch 24 (`val_accuracy = 0.8430`, `v2_final.keras`). Neither notebook reports evaluation on an independent held-out video test set for behaviour.
3. **Pose Distance Feature Limitation:** In `behaviour_tracker (1).py`, the 33 joint distance features calculate distances between consecutive landmark indices (`i` and `i+1`) rather than anatomically meaningful joint pairs (e.g., wrist-to-hip, head-to-ankle).
4. **Synchronous Blocking Inference & Multi-Pipeline RAM Overhead:** `POST /api/analyze/{video_id}` runs synchronously under `_video_pipeline_lock`; separate model instances are instantiated for uploaded video, webcam, and CCTV streams.
5. **Security & Concurrency Gaps Observed:**
   - Unauthenticated `GET /api/progress/{video_id}`, `GET /api/webcam/status`, and `/api/cctv/{stop,status,frame}`.
   - `PRAGMA foreign_keys = ON` is set in `UserManager._get_connection()` (`users.db`) but omitted in `IncidentDatabase._get_connection()` (`incidents.db`).
   - `CORS` allows `allow_origins=["*"]` with `allow_credentials=True`.
   - Single-process in-memory `video_registry`, `analysis_progress`, `_webcam_session`, and `_cctv_sessions` do not scale across multiple Uvicorn worker processes.
6. **Missing Experimental Benchmarks for Academic Publication:** No systematic end-to-end evaluation exists in the repo measuring: (a) frame-level / event-level precision, recall, F1, false alarm rate on real campus/benchmark videos; (b) multi-person occlusion/crowding failure rates; (c) CPU vs. GPU FPS latency per branch (YOLO vs. Pose vs. BiLSTM vs. BlazeFace vs. EfficientNet); or (d) face-person association accuracy and `RiskAggregator` ablation results.

---

## 14. Architecture and Workflow Diagrams

### 14.1 High-Level System Architecture
```mermaid
flowchart TB
    Browser["Web Browser (HTML5 / CSS3 / JS)<br>login.html, register.html, index.html, dashboard.js"]
    
    subgraph FastAPI_Server["FastAPI + Uvicorn Server (backend/app/main.py, Port 8050)"]
        AuthDep["get_current_mentor()<br>Cookie / Bearer Validation"]
        AuthRoutes["/api/auth/* (register, login, logout, me)"]
        VideoRoutes["/api/upload, /api/use-sample, /api/analyze, /api/progress, /api/video/*, /api/dashboard/latest-state"]
        LiveRoutes["/api/webcam/* & /api/cctv/* (CCTVSession)"]
        IncRoutes["/api/incidents/*, /api/sessions/*, /api/verified-persons"]
        
        PipeVideo["VideoBehaviourPipeline (_pipeline_instance)"]
        PipeCam["VideoBehaviourPipeline (_webcam_pipeline_instance)"]
        PipeCCTV["VideoBehaviourPipeline (_cctv_pipeline_instance)"]
    end

    subgraph Storage["Local Storage (storage/)"]
        UsersDB[("users.db (SQLite WAL)<br>mentors, sessions")]
        MentorDir["storage/mentors/<storage_key>/"]
        MentorDB[("incidents.db (SQLite WAL)<br>analysis_sessions, tracks, incidents,<br>evidence, verified_persons, person_track_associations")]
        MediaDirs["uploads/, outputs/, evidence/, verification_frames/"]
    end

    Browser <-->|"HTTP JSON / Multipart / MP4 / JPEG"| FastAPI_Server
    AuthRoutes <--> UsersDB
    AuthDep --> UsersDB
    AuthDep --> MentorDir
    VideoRoutes --> AuthDep
    IncRoutes --> AuthDep
    VideoRoutes --> PipeVideo
    LiveRoutes --> PipeCam
    LiveRoutes --> PipeCCTV
    MentorDir --> MentorDB
    MentorDir --> MediaDirs
```

### 14.2 Per-Frame Multi-Branch AI Processing Pipeline (`VideoBehaviourPipeline.process_frame`)
```mermaid
flowchart LR
    Frame["Input BGR Frame (H x W x 3)"]
    
    subgraph Branch1["Branch 1: Person Tracking & Behaviour"]
        YOLO["YOLO11n (classes=[0], conf=0.35, iou=0.50)<br>+ ByteTrack (persist=True)"]
        CheckTID{"Persistent<br>track_id > 0?"}
        Prov["Negative Provisional Match<br>(status='untracked', No BiLSTM)"]
        Crop["Crop Person + 8% Pad"]
        Pose["MediaPipe PoseLandmarker<br>(33 3D Landmarks)"]
        Feat["165-Feat Extractor<br>(99 Norm XYZ + 33 Seq Dist + 33 Vel)"]
        Buf["Sliding Deque (maxlen=30)"]
        BiLSTM["3-Layer BiLSTM (Focal Loss)<br>NonFight / Fight / Fall"]
        Smooth["7-Frame Majority Vote"]
    end

    subgraph Branch2["Branch 2: Face & Emotion"]
        Blaze["BlazeFace TFLite (conf>=0.45)<br>(Fallback: Pose Landmarks 0-10)"]
        CropF["BGR->RGB, Resize 224x224<br>float32 [0..255]"]
        EffNet["EfficientNetB0<br>(7 RAF-DB Emotions)"]
    end

    subgraph Branch3["Branch 3: Geometric Association & Output"]
        Assoc["FacePersonAssociationService<br>Top-40% Head Zone, Ambiguity Margin 0.15"]
        Annot["Visual Overlay (RED/GREEN/AMBER + Cyan Face)<br>& Collision-Free Pills"]
        IncDet["IncidentDetector (tid>0, High Risk, conf>=0.50)<br>Persistence>=2, Cooldown=45, JPEG Verify"]
    end

    Frame --> YOLO --> CheckTID
    CheckTID -- "No (id=None)" --> Prov --> Assoc
    CheckTID -- "Yes" --> Crop --> Pose --> Feat --> Buf
    Buf -- "<30 frames" --> Assoc
    Buf -- "==30 frames" --> BiLSTM --> Smooth --> Assoc
    Frame --> Blaze --> CropF --> EffNet --> Assoc
    Assoc --> Annot --> IncDet
```

### 14.3 Incident Detection State Machine & Database Entity Relationships
```mermaid
stateDiagram-v2
    [*] --> Monitoring: Track tid > 0
    Monitoring --> PersistenceCheck: High Risk (Fight/Fall, conf >= 0.50)
    PersistenceCheck --> Monitoring: Normal / Unavailable
    PersistenceCheck --> ActiveIncident: consecutive_high_frames >= 2 AND<br>JPEG Screenshot Validated on Disk
    ActiveIncident --> ActiveIncident: High Risk Continues -> Update end_frame & MAX(conf)
    ActiveIncident --> Cooldown: Normal / Missing Frame
    Cooldown --> ActiveIncident: High Risk Resumes (cooldown reset)
    Cooldown --> Monitoring: cooldown_counter >= 45 (Event Finalized)
```

```mermaid
erDiagram
    MENTORS ||--o{ SESSIONS : "authenticates"
    MENTORS ||--|| MENTOR_STORAGE : "maps storage_key (1:1)"
    ANALYSIS_SESSIONS ||--o{ TRACKS : "aggregates"
    ANALYSIS_SESSIONS ||--o{ INCIDENTS : "records (session_id)"
    INCIDENTS ||--o{ EVIDENCE : "requires valid files"
    VERIFIED_PERSONS ||--o{ PERSON_TRACK_ASSOCIATIONS : "identifies"

    MENTORS {
        TEXT mentor_id PK
        TEXT name
        TEXT email UK
        TEXT password_hash
        TEXT password_salt
        TEXT class_section UK
        TEXT storage_key UK
        REAL created_at
    }
    SESSIONS {
        TEXT session_token PK
        TEXT mentor_id FK
        REAL created_at
        REAL expires_at
    }
    ANALYSIS_SESSIONS {
        TEXT id PK
        TEXT video_id
        TEXT source_filename
        INTEGER total_frames
        REAL fps
        TEXT status
        REAL created_at
        REAL completed_at
        TEXT metrics_json
    }
    TRACKS {
        TEXT id PK
        TEXT session_id FK
        INTEGER track_id
        INTEGER is_persistent
        INTEGER first_frame
        INTEGER last_frame
        INTEGER total_frames
        TEXT primary_behaviour
        TEXT primary_emotion
        REAL highest_conf
        TEXT highest_risk
        TEXT metadata_json
    }
    INCIDENTS {
        TEXT id PK
        TEXT video_id
        TEXT source_filename
        INTEGER track_id
        TEXT behaviour_label
        REAL confidence
        TEXT risk_level
        INTEGER start_frame
        INTEGER end_frame
        REAL event_time_sec
        TEXT evidence_image_path
        TEXT associated_emotion
        REAL emotion_confidence
        TEXT review_status
        TEXT reviewer_notes
        REAL reviewed_at
        TEXT reviewed_by
        REAL created_at
        REAL updated_at
        TEXT dedup_signature
        TEXT session_id
    }
    EVIDENCE {
        TEXT id PK
        TEXT incident_id FK
        TEXT session_id
        INTEGER frame_idx
        REAL timestamp_sec
        TEXT file_path
        REAL created_at
    }
    VERIFIED_PERSONS {
        TEXT id PK
        TEXT official_id UK
        TEXT full_name
        TEXT role
        TEXT profile_photo_path
        TEXT notes
        REAL created_at
    }
    PERSON_TRACK_ASSOCIATIONS {
        TEXT id PK
        TEXT session_id
        INTEGER track_id
        TEXT person_id FK
        TEXT linked_by
        REAL linked_at
        TEXT notes
    }
```

---

## 15. Additional Information Required for Preparing an Academic Research Paper

To elevate this codebase from an engineering system implementation into a publishable **academic journal paper**, a researcher will need to conduct and document the following additions beyond what currently exists in the repository:
1. **Clean Re-Split & Re-Evaluation of BiLSTM Model:** Re-run BiLSTM training by splitting raw video/clip sources **before** oversampling `Fall` sequences (`train_test_split` at video/subject level, never sequence level), and evaluate on a strictly untouched held-out test set to replace the leaked `Fall recall = 1.00` figure.
2. **Epoch Alignment:** Report metrics specifically for the deployed checkpoint (`behaviour_model_rich_165_v2_best.keras` at Epoch 35) rather than mixing Epoch 35 weights with Epoch 24 evaluation numbers.
3. **Ablation Studies:**
   - 99 raw landmarks (`final_X.npy`) vs. 165 engineered features (`final_X_rich.npy`).
   - Unidirectional LSTM vs. BiLSTM vs. ST-GCN / Transformer baseline.
   - Focal Loss ($\gamma=2.0, \alpha=0.25$) vs. Categorical Cross-Entropy; standard balanced weights vs. custom `{0: 1.8, 1: 1.0, 2: 1.2}` weights.
   - Effect of 7-frame majority smoothing (`smooth_window=7`) and `min_persistence_frames=2, cooldown_frames=45` on False Positive Rate per hour.
   - Geometric `FacePersonAssociationService` evaluation (precision/recall of head-zone matching under multi-person occlusion).
4. **End-to-End Runtime Benchmarking:** Measure per-stage latency (ms/frame) for YOLO11n, MediaPipe Pose, BiLSTM, BlazeFace, EfficientNetB0, and PyAV encoding on documented CPU/GPU hardware specs.
5. **Decision on `RiskAggregator`:** Clarify in methodology whether the paper presents strictly decoupled branches (matching current `VideoBehaviourPipeline` runtime) or evaluates `RiskAggregator`'s 70:30 heuristic fusion as a separate module.

---

## 16. Information Not Determinable Through Repository Inspection (Requires Confirmation)

The following items **could not be determined** from inspecting all source files, notebooks, model archives, databases, and test assets in `c:\Users\91630\Desktop\sdc1\prjct2`, and **require direct author confirmation** before finalizing a research paper or formal specification:

1. **Origin & Composition of the Behaviour Training Dataset (`final_X_rich.npy` / `final_y.npy`):** Which original video datasets (e.g., RWF-2000, Hockey Fight, UR Fall Detection, NTU RGB+D, custom recorded clips, or synthetic splits) were used to construct the `11,976` sequences (`5,719` NonFight, `6,110` Fight, `147` Fall), how clips were segmented into 30-frame windows (stride/overlap), and whether multiple persons from the same video clip appear across train/validation splits.
2. **Feature Extraction Script Used to Build `final_X_rich.npy`:** The Colab script that converted raw videos into `(11976, 30, 165)` is not in the repository (only `Untitled5 (2).ipynb`, which loads the already-generated `.npy` files, is present). Exact confirmation is needed that the training-time normalization/distance/velocity formula matched `behaviour_tracker (1).py` identically.
3. **Training Hardware & Hyperparameter Rationale (Colab Environment):** Specific GPU model used in Google Colab during `Untitled5 (2).ipynb` and `Untitled15.ipynb` runs, and the empirical tuning rationale behind thresholds (`behaviour_conf_thresh=0.55`, `IncidentDetector min_confidence=0.50`, `min_persistence_frames=2`, `cooldown_frames=45`, `max_fail_frames=20`).
4. **Intended Status of `RiskAggregator`:** Whether `RiskAggregator` (`risk_aggregator.py`, `70:30` rule + `EMOTION_RISK_MAP`) was intentionally deprecated in favor of the UI's decoupled telemetry policy ("not combined into... unvalidated composite metrics" in `index.html`), or is planned for a future risk-alerting view.
5. **Intended Target Production Hardware & Deployment Environment:** Exact CPU, RAM, GPU (if any), camera resolution/FPS, and expected simultaneous camera/mentor concurrency in the intended campus deployment.
6. **Live Webcam & IP CCTV Real-World Evaluation Results:** Whether real RTSP IP cameras or multi-student live classroom feeds were tested end-to-end (beyond `test_cctv_api.py` unit tests and pre-recorded `WhatsApp Video` / `test_person_tracking_35f.mp4` assets).
7. **Exact Test Suite Current Pass/Fail Status on Latest Code:** Because this analysis was strictly read-only and did not execute `pytest`, the current pass/fail status of all 27 files in `tests/` against the latest multi-mentor persistence changes is unverified in this session (outside earlier partial test runs documented prior to this task).
8. **Target Academic Journal / Formatting Requirements & Authorship:** Intended publication venue, target page limit, and author affiliations/ethics approval status for human-subject video assets (e.g., `WhatsApp Video` clips in `storage/uploads/`).
