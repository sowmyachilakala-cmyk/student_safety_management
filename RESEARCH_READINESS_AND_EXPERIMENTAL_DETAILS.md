# RESEARCH READINESS AND EXPERIMENTAL DETAILS
## Student Safety Monitoring System (`prjct2`)

**Inspection Mode:** Strictly non-destructive, read-only code/notebook/database/asset audit plus an in-memory, non-persisting inference latency & memory benchmark (`output_path=None`, `incident_detector=None`). No source code, model weights, datasets, or SQLite databases were altered.  
**Purpose:** Evidence-backed experimental inventory for preparing an academic journal research paper, explicitly separating **Verified Facts**, **Existing Experimental Results**, **Controlled Local Benchmark Results**, **Missing / Unverifiable Information**, and **Recommended Additional Experiments**.

---

## Table of Contents
1. [Dataset Details & Provenance Audit](#1-dataset-details--provenance-audit)
2. [Existing Model Evaluation & Checkpoint Audit](#2-existing-model-evaluation--checkpoint-audit)
3. [System Performance & Controlled Local Benchmark](#3-system-performance--controlled-local-benchmark)
4. [Hardware & Software Environment Information](#4-hardware--software-environment-information)
5. [Testing & Real-World Functionality Audit](#5-testing--real-world-functionality-audit)
6. [Dataset Licensing, Identifiable Media & Research Ethics](#6-dataset-licensing-identifiable-media--research-ethics)
7. [Consolidated Checklist: Information Requiring Researcher Confirmation](#7-consolidated-checklist-information-requiring-researcher-confirmation)
8. [Recommended Experimental Protocol for Academic Publication](#8-recommended-experimental-protocol-for-academic-publication)

---

## 1. Dataset Details & Provenance Audit

### 1.1 Summary Table of Datasets Identified Across the Repository

| AI Task / Model | Classes Supported | Dataset Identifier Found | Evidence Location | Status of Provenance |
| :--- | :--- | :--- | :--- | :--- |
| **Facial Emotion Recognition** (`rafdb_emotion_best.keras`) | `Surprise` (`0`), `Fear` (`1`), `Disgust` (`2`), `Happy` (`3`), `Sad` (`4`), `Angry` (`5`), `Neutral` (`6`) | **RAF-DB** via Kaggle slug `shuvoalok/raf-db-dataset` (`37.7 MB` archive) | `Untitled15.ipynb` (Cells 4–15), `backend/app/services/emotion_service.py` | **Fully Verified** (splits, labels, counts, preprocessing code intact) |
| **Body Behaviour Classification** (`behaviour_model_rich_165_v2_best.keras`) | `NonFight / Normal` (`0`), `Fight` (`1`), `Fall` (`2`) | Precomputed NumPy arrays on Google Drive: `final_dataset_rich/final_X_rich.npy` (`11976, 30, 165`) & `final_y.npy` (`11976,`), plus earlier `final_dataset/final_X.npy` (`11976, 30, 99`) | `Untitled5 (2).ipynb` (Cells 0, 5, 6), `behaviour_tracker (1).py` | **Partially Verified** (array shapes & label counts verified; **raw video sources & sequence extraction script absent**) |
| **Person Detection & Tracking** (`yolo11n.pt`) | Class `0` (`person` in COCO) | Pre-trained Ultralytics YOLO11n weight file (`5,613,764` bytes) | `weights/yolo/yolo11n.pt`, `video_behaviour_pipeline.py` | **Pre-trained Off-the-Shelf** (no custom fine-tuning dataset or notebook in repo) |
| **Pose Landmark Estimation** (`pose_landmarker_lite.task`) | `33` 3D human body keypoints | Pre-trained MediaPipe Pose Landmarker Lite (`5,777,746` bytes) | `weights/pose/pose_landmarker_lite.task`, `behaviour_tracker (1).py` | **Pre-trained Off-the-Shelf** (no custom training in repo) |
| **Face Detection** (`blaze_face_short_range.tflite`) | Single face class + bbox | Pre-trained MediaPipe BlazeFace Short-Range (`229,746` bytes) | `weights/face/blaze_face_short_range.tflite`, `face_service.py` | **Pre-trained Off-the-Shelf** (no custom training in repo) |

---

### 1.2 Facial Emotion Dataset Details (`Untitled15.ipynb`) — **Verified Facts**
- **Kaggle Download Command:** `!kaggle datasets download -d shuvoalok/raf-db-dataset` (`37.7 MB`, unzipped to `/content/RAF-DB` containing `DATASET/train/`, `DATASET/test/`, `train_labels.csv`, `test_labels.csv`).
- **Original Label Mapping (1-indexed in CSV → 0-indexed for training & `emotion_service.py`):**
  - `1 → 0`: `Surprise`
  - `2 → 1`: `Fear`
  - `3 → 2`: `Disgust`
  - `4 → 3`: `Happy`
  - `5 → 4`: `Sad`
  - `6 → 5`: `Angry`
  - `7 → 6`: `Neutral`
- **Image Files Used:** Aligned face images (e.g., `/content/RAF-DB/DATASET/train/6/train_03783_aligned.jpg`).
- **Preprocessing (`load_image` in Cell 16):**
  - `tf.io.read_file` → `tf.image.decode_jpeg(..., channels=3)` → `tf.image.resize(..., (224, 224))` → `tf.cast(..., tf.float32)` keeping pixel range `[0.0, 255.0]` (matching EfficientNetB0's internal normalization; `emotion_service.py` preserves this exact `[0.0, 255.0]` RGB pipeline).
- **Training Augmentations (Cell 18, applied only during `training=True`):**
  - `RandomFlip("horizontal")`, `RandomRotation(0.08)`, `RandomZoom(0.10)`, `RandomContrast(0.10)`.
- **Dataset Splits (Cell 9, 10, 14 — Stratified `train_test_split` with `test_size=0.10`, `random_state=42` on `train_df`):**

| Class ID (0-idx) | Emotion | Original Train (`train_labels.csv`) | Training Split (`90%`) | Validation Split (`10%`) | Official Held-Out Test (`test_labels.csv`) | Computed Class Weight (Cell 17) |
| :-: | :--- | :---: | :---: | :---: | :---: | :---: |
| `0` | `Surprise` | `1,290` | `1,161` | `129` | `329` | `1.3588` |
| `1` | `Fear` | `281` | `253` | `28` | `74` | `6.2355` |
| `2` | `Disgust` | `717` | `645` | `72` | `160` | `2.4458` |
| `3` | `Happy` | `4,772` | `4,295` | `477` | `1,185` | `0.3673` |
| `4` | `Sad` | `1,982` | `1,784` | `198` | `478` | `0.8843` |
| `5` | `Angry` | `705` | `634` | `71` | `162` | `2.4883` |
| `6` | `Neutral` | `2,524` | `2,271` | `253` | `680` | `0.6947` |
| **Total** | **All 7 Classes** | **`12,271`** | **`11,043`** | **`1,228`** | **`3,068`** | — |

---

### 1.3 Behaviour Dataset Details (`Untitled5 (2).ipynb`) — **Verified Facts vs. Unverifiable Gaps**
- **Verified Array Shapes & Distributions (`Untitled5 (2).ipynb` Cells 0, 5, 6):**
  - Precomputed feature arrays loaded from Google Drive:
    - Phase 0 / Baseline array (`Cell 0`): `/content/drive/MyDrive/BehaviourRisk_System/final_dataset/final_X.npy` with shape `(11976, 30, 99)` and `final_y.npy` with shape `(11976,)`.
    - Rich-feature array (`Cells 5 & 6`): `/content/drive/MyDrive/BehaviourRisk_System/final_dataset_rich/final_X_rich.npy` with shape `(11976, 30, 165)` and `final_y.npy` with shape `(11976,)`.
  - **Original Sequence Distribution (`11,976` sequences of `30` frames × `165` features):**
    - `0` (`NonFight / Normal`): `5,719` (`47.75%`)
    - `1` (`Fight`): `6,110` (`51.02%`)
    - `2` (`Fall`): `147` (`1.23%`)
- **Sequence Preprocessing & Splitting Steps (Cells 5 & 6):**
  1. Minority class `Fall` (`147` sequences) was upsampled **with replacement** using `sklearn.utils.resample(X_2, y_2, replace=True, n_samples=2500, random_state=42)` to `2,500` sequences.
  2. Combined dataset shape became **`(14329, 30, 165)`** (`5,719` NonFight, `6,110` Fight, `2,500` Fall).
  3. **Stratified 80/20 Split (`train_test_split(X_balanced, y_balanced, test_size=0.2, random_state=42, stratify=y_balanced)`):**
     - **Training Set:** `11,463` sequences (`(11463, 30, 165)`): `4,575` NonFight, `4,888` Fight, `2,000` Fall (approximate stratified counts).
     - **Validation Set:** `2,866` sequences (`(2866, 30, 165)`): exact support verified in classification report = `1,144` NonFight, `1,222` Fight, `500` Fall.
     - **Independent Held-Out Test Set:** **None** exists in `Untitled5 (2).ipynb`.
  4. **Runtime Feature Extraction Logic (`behaviour_tracker (1).py` lines 99–156):** `33` MediaPipe Pose landmarks `(x, y, z)` → quality gate `mean(|x, y|) >= 0.005` → translate by midpoint of hips `(L23 + L24)/2` → scale by 2D shoulder distance `||L11[:2] - L12[:2]||_2` → concatenate `99` coords + `33` consecutive landmark distances (`||L_i - L_{i+1}||_2`, padded with `0.0`) + `33` frame-to-frame velocities (`||L_i^(t) - L_i^(t-1)||_2`).

- **What CANNOT Be Verified About the Behaviour Dataset From Repository Inspection:**
  1. **Raw Video Sources:** Which public datasets (e.g., RWF-2000, Hockey Fight, Violent Flows, UR Fall Detection, Multiple Cameras Fall, NTU RGB+D, or custom recordings) were used to produce `final_X_rich.npy` and `final_y.npy`. *(Repository keyword scan confirmed zero mentions of those source datasets in `Untitled5 (2).ipynb` or `.py` files.)*
  2. **Sequence Extraction Script:** The upstream script that ran YOLO/MediaPipe over raw training videos to build `(11976, 30, 165)` is **not** in the repository, so it cannot be independently verified from code whether training feature extraction used identical sequential distances (`||L_i - L_{i+1}||_2`), hip/shoulder normalization, and sliding window stride as runtime `behaviour_tracker (1).py`.
  3. **Video-Level / Subject-Level Grouping:** Whether multiple 30-frame windows from the same source video or same human subject appear in both `X_train` and `X_val`.

---

## 2. Existing Model Evaluation & Checkpoint Audit

### 2.1 Facial Emotion Model (`weights/emotion/rafdb_emotion_best.keras`) — `Untitled15.ipynb`
- **Checkpoint Identity:** Saved via `ModelCheckpoint("/content/rafdb_emotion_best.keras", monitor="val_accuracy", save_best_only=True, mode="max")`. File archive metadata (`metadata.json` inside `weights/emotion/rafdb_emotion_best.keras`): `keras_version: "3.13.2"`, `date_saved: "2026-09-21@06:51:42"`.
- **Training Trajectory (Validation = `1,228` images; Training = `11,043` images):**
  - Optimizer: `AdamW(learning_rate=1e-4, weight_decay=1e-5)`, Loss: `SparseCategoricalCrossentropy()`, `class_weight` balanced, `ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=2, min_lr=1e-7)`, `EarlyStopping(monitor="val_accuracy", patience=6, restore_best_weights=True)`.
  - Epoch 1: `acc=0.3066, loss=2.2263, val_acc=0.4748, val_loss=1.3952`
  - **Best Checkpoint — Epoch 15:** `val_accuracy = 0.76140` (logged as saved best checkpoint).
  - Epoch 21: `acc=0.8600, loss=0.3041, val_acc=0.7581, val_loss=0.7854` → EarlyStopping triggered; restored **Epoch 15** weights.
- **Independent Held-Out Test Set Results (`3,068` RAF-DB test images — Cells 21–23):**
  - **Test Accuracy:** `0.7575` (`75.7497%`)
  - **Test Loss:** `0.7530` (`0.7529885`)
  - **Confusion Matrix Note:** Cell 22 plotted the 7×7 confusion matrix as a Matplotlib PNG figure (`[IMAGE/PNG present]`), without printing raw numeric matrix text to stdout.

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| `Surprise` | `0.6731` | `0.8511` | `0.7517` | `329` |
| `Fear` | `0.5467` | `0.5541` | `0.5503` | `74` |
| `Disgust` | `0.4211` | `0.5500` | `0.4770` | `160` |
| `Happy` | `0.9671` | `0.7949` | `0.8726` | `1,185` |
| `Sad` | `0.6974` | `0.7908` | `0.7412` | `478` |
| `Angry` | `0.6166` | `0.7346` | `0.6704` | `162` |
| `Neutral` | `0.7223` | `0.7000` | `0.7110` | `680` |
| **Accuracy / Total** | — | — | **`0.7575`** | **`3,068`** |
| **Macro Avg** | `0.6635` | `0.7108` | `0.6820` | `3,068` |
| **Weighted Avg** | `0.7822` | `0.7575` | `0.7643` | `3,068` |

---

### 2.2 Body Behaviour BiLSTM Model (`Untitled5 (2).ipynb`)

Two variants were trained in `Untitled5 (2).ipynb` (Cell 5 and Cell 6). Only **Variant 2 (`v2_best`)** is deployed in `weights/behaviour/behaviour_model_rich_165_v2_best.keras` (archive `metadata.json`: `keras_version: "3.13.2"`, `date_saved: "2026-09-24@07:21:15"`).

#### Variant 1 (`Cell 5` — `behaviour_model_rich_165_best.keras` [Not Deployed])
- Hyperparameters: LR `1e-3`, Dropouts `0.30/0.30/0.25/0.30/0.20`, balanced `compute_class_weight` `{0: 0.8352, 1: 0.7817, 2: 1.9105}`, Focal Loss ($\gamma=2.0, \alpha=0.25$).
- `EarlyStopping(monitor='val_loss', patience=12)` stopped at Epoch 28 and restored **Epoch 16** (`val_loss = 0.0241`, `val_accuracy = 0.8294`), while `ModelCheckpoint(monitor='val_accuracy')` reached `val_accuracy = 0.8569` at Epoch 28.
- **Validation Evaluation (Epoch 16 restored weights, `support = 2,866`, NO independent test set):**
  - `NonFight`: P `0.88`, R `0.66`, F1 `0.76` (`1,144`)
  - `Fight`: P `0.76`, R `0.92`, F1 `0.83` (`1,222`)
  - `Fall`: P `0.92`, R `1.00`, F1 `0.96` (`500`)
  - **Accuracy:** `0.83` (`0.8294`), **Macro Avg F1:** `0.85`, **Weighted Avg F1:** `0.82`
  - **Validation Confusion Matrix:** `[[756, 346, 42], [101, 1121, 0], [0, 0, 500]]`

#### Variant 2 (`Cell 6` — Deployed `behaviour_model_rich_165_v2_best.keras`)
- Hyperparameters: LR `7e-4`, Dropouts `0.35/0.35/0.30/0.35/0.25`, custom class weights `{0: 1.8, 1: 1.0, 2: 1.2}`, Focal Loss ($\gamma=2.0, \alpha=0.25$).
- **CRITICAL CHECKPOINT MISMATCH DISCOVERED:**
  - `ModelCheckpoint` monitored `val_accuracy` and overwrote `behaviour_model_rich_165_v2_best.keras` up through **Epoch 35**:
    - Epoch 35 metrics: `train_accuracy = 0.9279`, `train_loss = 0.0128`, **`val_accuracy = 0.8712` (`0.87125`)**, `val_loss = 0.0329`.
  - Meanwhile, `EarlyStopping` monitored `val_loss` (`patience=12, restore_best_weights=True`), stopped at Epoch 36 (`val_loss=0.0340, val_acc=0.8468`), and restored **Epoch 24** (`val_loss = 0.0241`, `val_accuracy = 0.8430`, `train_accuracy = 0.8687`) into memory before printing the classification report and saving `v2_final.keras`!
  - **Result:** The confusion matrix and classification report printed in `Untitled5 (2).ipynb` Cell 6 measure **Epoch 24 (`v2_final`)**, whereas the deployed runtime weight `weights/behaviour/behaviour_model_rich_165_v2_best.keras` holds **Epoch 35 (`val_accuracy = 0.87125`)**, for which no separate per-class classification report exists in the notebook!

- **Validation Evaluation Printed in Cell 6 (Epoch 24 restored weights, `support = 2,866`, `val_loss = 0.0241`, `val_accuracy = 0.8430`):**

| Class | Precision | Recall | F1-Score | Support | Methodological Caveat |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `NonFight` | `0.80` | `0.81` | `0.81` | `1,144` | Validation split only (no held-out test set) |
| `Fight` | `0.84` | `0.81` | `0.82` | `1,222` | Validation split only (no held-out test set) |
| `Fall` | `0.94` | `1.00` | `0.97` | `500` | **Data Leakage:** Oversampled with replacement from `147` originals *before* 80/20 split |
| **Accuracy / Total** | — | — | **`0.84` (`0.8430`)** | **`2,866`** | Evaluated on Epoch 24, not deployed Epoch 35 checkpoint |
| **Macro Avg** | `0.86` | `0.87` | `0.87` | `2,866` | Skewed upward by `Fall` duplicate leakage |
| **Weighted Avg** | `0.84` | `0.84` | `0.84` | `2,866` | — |

- **Epoch 24 Validation Confusion Matrix (Actual vs. Predicted):**
  - Actual `NonFight` (`1,144`): `931` NonFight, `182` Fight, `31` Fall
  - Actual `Fight` (`1,222`): `237` NonFight, `985` Fight, `0` Fall
  - Actual `Fall` (`500`): `0` NonFight, `0` Fight, `500` Fall

### 2.3 Evaluation Limitations Summary
1. **Oversampling-Before-Split Leakage (`Fall` class):** Almost certainly every one of the `500` `Fall` sequences in `X_val` has exact duplicates inside `X_train` (from the `147` original `Fall` sequences). Hence `Fall` recall (`1.00`) and precision (`0.94`) cannot be claimed as generalization performance in a peer-reviewed paper.
2. **Epoch 35 vs. Epoch 24 Checkpoint Mismatch:** Deployed `v2_best` (`val_accuracy=0.87125` at Epoch 35, `val_loss=0.0329`) lacks its own printed confusion matrix and per-class P/R/F1 report.
3. **No End-to-End Video-Level Accuracy Metrics:** Neither notebook nor any test script evaluates **video-level or event-level precision/recall/F1/FAR** for the combined pipeline (`YOLO11n` + `ByteTrack` + `PoseLandmarker` + `BiLSTM` + `BlazeFace` + `EfficientNetB0` + `FacePersonAssociationService` + `IncidentDetector`).
4. **No Evaluation Recorded for `RiskAggregator`:** `risk_aggregator.py` (`70:30` weighting) is untested on labelled multimodal ground truth and unused at runtime.

---

## 3. System Performance & Controlled Local Benchmark

### 3.1 Existing Performance Measurements Found in Repository
Before running any benchmark, repository inspection found:
- **Training epoch step timings** in `Untitled15.ipynb` (Colab T4 GPU: ~`46–49s/epoch`, `126–129ms/step` at `batch_size=32`; `96/96` test batches in `9s` = `93ms/step`) and `Untitled5 (2).ipynb` (Colab T4 GPU: ~`81–88s/epoch`, `208–225ms/step` at `batch_size=32`).
- **Absence of systematic latency/memory tables:** Existing test scripts (`test_full_video_pipeline_run.py`, `test_api_and_dashboard.py`, `test_stage9c_end_to_end_real_video.py`) print elapsed time/FPS dynamically at runtime when executed, but **no committed log files or recorded benchmark tables** exist in the repository.

### 3.2 Controlled Read-Only In-Memory Benchmark Results (Current Host)
To provide verifiable empirical runtime figures without altering any files or databases, two read-only in-memory benchmark runs were executed directly on the local Windows workstation (`output_path=None`, `incident_detector=None`, no DB connections opened, no files created).

#### Host Benchmark Conditions
- **Machine:** `11th Gen Intel(R) Core(TM) i5-1135G7 @ 2.40GHz` (`4` cores / `8` logical processors), `16,952,647,680` bytes (~`15.79 GiB`) RAM, Windows 11 Home (`10.0.26300`, 64-bit).
- **Compute Mode:** **CPU-only** (`PyTorch 2.14.1+cpu`, CUDA `False`; `TensorFlow 2.21.0`, GPUs `[]`; MediaPipe TFLite XNNPACK CPU delegate).
- **Pipeline Configuration:** Default `VideoBehaviourPipeline()` thresholds (`yolo_conf=0.35`, `yolo_iou=0.50`, `face_conf=0.45`, `sequence_length=30`, `smooth_window=7`, `max_missed_frames=30`).

#### Measurement 1: Initialization Time & Process Memory Footprint (`tasklist` Working Set RSS)
| Measurement Point | Working Set RSS (MB) | Notes |
| :--- | :---: | :--- |
| Python baseline before pipeline import | `36.11 MB` | Clean interpreter prior to model loading |
| After `VideoBehaviourPipeline()` initialization | `688.82 MB` (`+652.71 MB`) | Loads all 5 models + `EmotionInferenceService` `(1, 224, 224, 3)` warm-up |
| Cold initialization wall-clock time (Run 1) | `12.744 s` | First load from disk + TensorFlow/MediaPipe init |
| Warm OS-cache initialization time (Run 2) | `3.667 s` | Immediate subsequent process start |
| During/after 35-frame `810x1080` video inference | `848.8 MB` | Peak working set across `test_person_tracking_35f.mp4` |
| During/after 60-frame `320x240` video inference | `878.5 MB` | Peak working set across `WhatsApp Video` (60 frames) |

> **Architectural Memory Implication:** Because `backend/app/main.py` initializes **three separate `VideoBehaviourPipeline` singletons** (`_pipeline_instance`, `_webcam_pipeline_instance`, `_cctv_pipeline_instance`), running all three modalities concurrently in one server process loads 3 full model ensembles (`~2.0+ GB` combined memory overhead).

#### Measurement 2: End-to-End `process_frame()` Throughput (Includes Annotation Rendering, Excludes H.264 Disk Encoding)

| Test Video Asset | Resolution & Source FPS | Frames Benchmarked | Total Elapsed | Overall FPS | Frames 1–29 Mean Latency (Collecting) | Frames 30+ Mean / Median Latency (BiLSTM Active) | Steady-State FPS (Frames 30+) | Detections Observed |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `tests/assets/test_person_tracking_35f.mp4` | `810x1080`, `15.00 fps` | `35 / 35` | `10.304 s` | **`3.40 FPS`** | `271.75 ms` (includes cold frame-1 spike `3946.03 ms`) | `385.16 ms` mean / `277.49 ms` median | **`2.60 FPS`** | `12` BiLSTM predictions (`Track 2`, `Track 3`); `0` faces detected |
| `storage/uploads/a94dc34536e4_WhatsApp Video 2026-10-06 at 3.03.12 PM.mp4` | `320x240`, `30.00 fps` | `60 / 1550` | `8.755 s` | **`6.85 FPS`** | `113.09 ms` | `175.85 ms` mean / `166.13 ms` median (min `107.87 ms`, max `250.78 ms`) | **`5.69 FPS`** | `58` BiLSTM predictions (incl. `Track 5` Fight `0.9296–0.9515`); `0` faces detected |

#### Measurement 3: Per-Stage Mean Latency Breakdown (Isolated Timing Pass, CPU-Only)

| Pipeline Stage | `test_person_tracking_35f.mp4` (`810x1080`, 35f) | `WhatsApp Video` (`320x240`, 60f) | Notes |
| :--- | :---: | :---: | :--- |
| **1. `yolo.track` (YOLO11n + ByteTrack)** | `119.23 ms` all / `56.82 ms` warm (`f2..35`) | `42.15 ms` all / `41.55 ms` warm | Cold JIT/first-inference spike on frame 1 |
| **2a. `BehaviourTracker` (Pose only, Frames 1–29)** | `77.67 ms` | `65.21 ms` | `MediaPipe PoseLandmarker` per persistent track |
| **2b. `BehaviourTracker` (Pose + BiLSTM, Frames 30+)** | `301.05 ms` | `128.18 ms` | BiLSTM `.predict()` runs per active track with `len(buffer) == 30` |
| **3. `FaceDetectionService` (`BlazeFace`)** | `4.37 ms` | `2.22 ms` | Runs on every full frame (`0` faces found in these two clips) |
| **4. `EmotionInferenceService` (`EfficientNetB0`)** | `0.00 ms` (`0` faces) | `0.00 ms` (`0` faces) | Skipped when `faces == []`; see static face benchmark below |
| **5. `FacePersonAssociationService`** | `0.016 ms` | `0.013 ms` | Negligible geometric matrix overhead |

#### Measurement 4: Facial Emotion Branch Latency on Face-Containing Test Images (`5` Runs Each, Warm Pipeline)
- `tests/assets/single_face.jpg` (`510x200x3`, `1` face detected): BlazeFace mean = **`2.10 ms`**, EfficientNetB0 mean = **`80.27 ms`**.
- `tests/assets/multiple_faces.jpg` (`200x350x3`, `2` faces detected): BlazeFace mean = **`2.08 ms`**, EfficientNetB0 mean = **`153.30 ms`** (~`76.6 ms` per face sequentially).

> **Benchmark Caveat for Publication:** Neither video in `tests/assets` / `storage/uploads` triggered `EfficientNetB0` during the video benchmark (`faces_total=0` due to `320x240` resolution or non-frontal faces). When faces are detected on video frames, each visible face adds **~`76–80 ms`** on this CPU (`~153 ms` for 2 faces), reducing `320x240` active steady-state throughput from `5.69 FPS` (~`176 ms`) toward `~3.0 FPS` (~`329 ms`). Also note `WebVideoWriter` (`libx264`) encoding time was excluded in this read-only pass.

---

## 4. Hardware & Software Environment Information

### 4.1 Current Local Workstation (Verified via Windows WMI / CIM & Python Runtime)
- **Operating System:** Microsoft Windows 11 Home Single Language (Build `10.0.26300`, 64-bit)
- **Processor (CPU):** `11th Gen Intel(R) Core(TM) i5-1135G7 @ 2.40GHz` (`4` physical cores, `8` logical processors, max clock `2419 MHz`)
- **System Memory (RAM):** `16,952,647,680` bytes (~`15.79 GiB` / `16 GB`)
- **Integrated Display GPU:** `Intel(R) Iris(R) Xe Graphics` (AdapterRAM reported `1 GB`, Driver `30.0.101.1692`) — **NOT used by PyTorch or TensorFlow**
- **Compute Execution Backend Verified:**
  - `Python 3.11.9`
  - `PyTorch 2.14.1+cpu` (`torch.cuda.is_available() == False`, `device_count == 0`)
  - `TensorFlow 2.21.0` (`tf.config.list_physical_devices('GPU') == []`; TensorFlow logs: *"GPU support is not available on native Windows for TensorFlow >= 2.11"*)
  - `Keras 3.14.1`, `Ultralytics 8.4.173`, `MediaPipe 1.0.1` (TFLite XNNPACK CPU delegate), `OpenCV 5.0.0.93`, `PyAV 18.1.0`, `FastAPI 0.142.2`, `Uvicorn 0.54.0`, `NumPy 2.4.4`, `Pillow 13.0.0`.

### 4.2 Original Model Training Hardware & Environment (Verified From Colab Notebooks)
> **Critical Distinction:** The local Windows i5-1135G7 laptop was **NOT** used to train the deep learning models. Both `.keras` models were trained in **Google Colab** on an **NVIDIA T4 GPU**.

- **Verified from `Untitled15.ipynb` (Emotion Model — `rafdb_emotion_best.keras`):**
  - Notebook metadata: `"colab": {"gpuType": "T4"}`, `"accelerator": "GPU"`
  - Runtime output (Cell 13): `TensorFlow: 2.20.0`, `GPU: [PhysicalDevice(name='/physical_device:GPU:0', device_type='GPU')]`
  - Saved model metadata (`metadata.json` inside `.keras`): `keras_version: "3.13.2"`, `date_saved: "2026-09-21@06:51:42"`
- **Verified from `Untitled5 (2).ipynb` (Behaviour Model — `behaviour_model_rich_165_v2_best.keras`):**
  - Notebook metadata: `"colab": {"gpuType": "T4"}`, `"accelerator": "GPU"`
  - Notebook pip logs: Python `3.13` (`/usr/local/lib/python3.13/dist-packages`), `mediapipe-1.0.1`, `ultralytics-8.4.161` / `8.4.165`, `opencv-contrib-python 4.14.0.94` / `5.0.0.93`
  - Saved model metadata (`metadata.json` inside `.keras`): `keras_version: "3.13.2"`, `date_saved: "2026-09-24@07:21:15"`

---

## 5. Testing & Real-World Functionality Audit

### 5.1 Complete Classification of Test Suite (`prjct2/tests/` — 27 Python Files)

| Functionality Under Test | Test File(s) | Input Type Actually Used | Real Hardware / Live Camera Used? | Recorded Outcome / Evidence in Repo |
| :--- | :--- | :--- | :---: | :--- |
| **Uploaded Video Pipeline (Tracking, Behaviour, Output H.264, Incidents)** | `test_api_and_dashboard.py`, `test_stage9b_fixes.py`, `test_stage9c_end_to_end_real_video.py`, `test_full_video_pipeline_run.py`, `test_full_video_verification.py`, `test_unified_pipeline.py`, `test_video_behaviour_pipeline.py`, `verify_pipeline_details.py`, `probe_whatsapp_video.py`, `test_whatsapp_probe.py` | **Real pre-recorded MP4 videos** (`test_person_tracking_35f.mp4` [35f], `test_sample.mp4` [10f], `WhatsApp Video 2026-10-06 at 3.03.12 PM.mp4` [1,550f]) + synthetic black/empty canvases | Pre-recorded clips only (no live camera) | Scripts assert `Track 2`/`Track 5` Fight detection (`conf >= 0.70`), H.264 `yuv420p` decodability, `1550/1550` frame match, RED/GREEN/AMBER pixel checks, and end-to-end DB/API incident flow. *(Note: `test_unified_pipeline.py` falls back to a fake YOLO box on `person_sample.jpg` if `len(records)==0`.)* |
| **Face & Emotion Services + Association** | `test_face_service.py`, `test_emotion_service.py`, `test_emotion_model.py`, `test_face_person_association.py` | **Real static images** (`single_face.jpg`, `multiple_faces.jpg`, `no_face.jpg`) + synthetic arrays (`np.zeros`, `np.random.uniform`) | No live camera | Unit tests verify `BlazeFace`, `EfficientNetB0` softmax validity, and 1-to-1 / ambiguous / unavailable association rules |
| **Pose & BiLSTM Model Sanity** | `test_pose_and_yolo.py`, `test_behaviour_model.py` | `test_person_tracking_35f.mp4`, `person_sample.jpg`, `np.zeros((1, 30, 165))` | No | Verifies `(None, 30, 165) -> (None, 3)` shapes, Focal Loss loading, YOLO11n + Pose Landmarker |
| **Live Browser Webcam (`/api/webcam/*`)** | `test_bugfix_regressions.py` (`test_webcam_session_frame_bytes_cleared_and_race_safe`), `test_evidence_review.py`, `test_evidence_storage_and_audit_lifecycle.py` | **100% Mocked Pipeline + Synthetic JPEG frames** (`FakeCamPipeline`, `_DummyPipeline`, `FakeWebcamPipeline` returning `np.zeros`/`np.full` with mocked `_high_risk_record`) | **NO** — `getUserMedia()` & real webcam hardware never tested automatically in repo | Verifies API state locking, base64 decoding, incident persistence gating, and cleanup against mocked pipeline outputs only |
| **IP CCTV / RTSP (`/api/cctv/*`, `CCTVSession`)** | `test_cctv_api.py`, `test_bugfix_regressions.py` (`test_cctv_error_status_preserved_and_cap_released`) | **100% Mocked Capture & DNS** (`MockVideoCapture`, `FailOpenCapture`, `DropStreamCapture` returning `np.zeros`, `mock_gethostbyname`, `DummyPipeline`) | **NO** — Zero real RTSP cameras tested in repo | Verifies URL scheme/private-IP validation, credential masking, lock acquisition, and `error` status handling against mocks only |
| **Multi-Mentor Auth, Isolation & Persistence** | `test_mentor_login_and_isolated_databases.py`, `test_independent_local_storage.py`, `test_saved_evidence_and_fresh_install.py`, `test_evidence_review.py`, `test_evidence_storage_and_audit_lifecycle.py`, `test_incident_management.py`, `test_dashboard_tracking_and_deduplication.py` | Isolated `tmp_path` FastAPI `TestClient` + Node.js VM DOM check (`dashboard.js`) + `test_person_tracking_35f.mp4` | N/A | Tests cover registration/login, unique section rule, cross-mentor 404 blocking, evidence validation, audit history removal without page reload, and DB persistence |

### 5.2 Explicit Truths Regarding Real-World Deployment Claims
- **Verified:** End-to-end uploaded video execution (`YOLO11n` → `PoseLandmarker` → `BiLSTM` → `BlazeFace` → `EfficientNetB0` → `IncidentDetector` → `WebVideoWriter` → SQLite + FastAPI streaming) is genuinely backed by real video tests.
- **NOT Verified (Cannot Claim in Research Paper Without New Experiments):**
  1. Real-world browser webcam streaming under `getUserMedia()` over multi-minute sessions on physical cameras.
  2. Real-world IP CCTV RTSP network streaming latency, packet-loss recovery, and continuous `CCTVSession` reliability.
  3. Real-world campus / classroom lighting, crowd occlusion (>5 students), distance-to-camera bounds, and multi-hour false alarm rates.
  4. **Current pass/fail run of all 27 `tests/*.py` files:** Not re-executed during this strictly read-only audit (note that `test_stage9c_end_to_end_real_video.py` and `test_api_and_dashboard.py` touch global `storage/incidents.db` or `storage/uploads/` when run directly).

---

## 6. Dataset Licensing, Identifiable Media & Research Ethics

### 6.1 Dataset Sources & Licensing Found in Repository
1. **RAF-DB (`shuvoalok/raf-db-dataset` in `Untitled15.ipynb`):**
   - Kaggle CLI output in Cell 5 explicitly records: `Dataset URL: https://www.kaggle.com/datasets/shuvoalok/raf-db-dataset` and **`License(s): other`**.
   - **Research Requirement:** Original RAF-DB dataset terms (Li & Deng, IEEE CVPR 2017 / IEEE TIP 2019) restrict usage strictly to **non-commercial academic research** and require proper academic citation and compliance with RAF-DB redistribution restrictions. (Raw RAF-DB images are **not** stored inside the repo; only the trained `rafdb_emotion_best.keras` weight file is present.)
2. **Behaviour Training Dataset (`final_X_rich.npy` / `final_y.npy`):**
   - **License and source attribution are UNKNOWN** from repository inspection because original dataset identifiers and preprocessing scripts are absent. Must be documented by the authors before submission to avoid copyright/licensing rejection.
3. **Pre-Trained Model Licenses (External Dependencies Requiring Attribution):**
   - **Ultralytics YOLO11 (`yolo11n.pt`):** Ultralytics software/weights are typically distributed under **AGPL-3.0** (unless an enterprise license is held).
   - **MediaPipe (`pose_landmarker_lite.task`, `blaze_face_short_range.tflite`):** Google MediaPipe assets (Apache 2.0).

### 6.2 Custom Media & Potentially Identifiable Personal Data Present in Repository
Inspection of repository media directories revealed the following files containing human subjects/faces/accounts:
- **Uploaded & Test Videos (`storage/uploads/` [39 files], `tests/assets/` [18 files], `storage/outputs/` [37 files], `storage/mentors/` [15 mentor directories]):**
  - `a94dc34536e4_WhatsApp Video 2026-10-06 at 3.03.12 PM.mp4` (`1,550` frames, `320x240`, subway altercation clip referenced in `test_stage9c_end_to_end_real_video.py`)
  - `WhatsApp Video 2026-10-06 at 3.03.07 PM.mp4`
  - `videoplayback.mp4`
  - `test_person_tracking_35f.mp4` & `test_sample.mp4` (`810x1080`)
  - `person_sample.jpg`, `single_face.jpg`, `multiple_faces.jpg`, plus `35` evidence screenshots in `storage/evidence/` and `26` frames in `storage/verification_frames/`.
- **Account Records (`storage/users.db` & `storage/incidents.db`):**
  - `storage/users.db` contains `15` mentor entries (`23` session rows), predominantly automated test accounts plus at least one real-looking mentor email/name created during live testing. (Password hashes/salts are stored via PBKDF2-HMAC-SHA256, never plaintext.)
  - `storage/incidents.db` contains `55` incident rows, `96` sessions, `211` tracks, and `55` evidence entries from development/test runs.
- **Warning for Public Repository Sharing / Paper Artifacts:** Before making the GitHub repository public or publishing screenshots/frames in a research paper, runtime `storage/` files (including `users.db`, `incidents.db`, `storage/mentors/`, `WhatsApp Video*.mp4`, `videoplayback.mp4`, and evidence `.jpg` frames) must be excluded (`.gitignore` already ignores `.db` and `storage/{evidence,outputs,uploads}/*`, though `storage/mentors/` is **not** explicitly listed in `.gitignore`!).

### 6.3 Existing Ethical Safeguards in Codebase vs. Items Needing Researcher Confirmation
- **Implemented Safeguards (`incident_service.py`, `main.py`, `index.html`):**
  - Explicit prohibition of automated biometric facial recognition (`verified_persons` linkage is manual-only).
  - Strict separation of emotion telemetry from high-risk incident triggering.
  - Mandatory UI & API `ethics_notice`: *"Model predictions are assistive statistical observations and do not establish guilt, intent, or real-world identity."*
- **Ethics / Compliance Items Requiring Author Confirmation:**
  1. Whether Institutional Review Board (IRB) / college ethics approval was obtained for any human-subject test clips or campus safety pilot usage.
  2. Source and usage rights/consent for `WhatsApp Video*.mp4`, `videoplayback.mp4`, `test_person_tracking_35f.mp4`, `single_face.jpg`, `multiple_faces.jpg`, and `person_sample.jpg` before including sample frames as figures in a journal paper.
  3. Privacy compliance note: `storage/mentors/` is currently not listed in `.gitignore` (only `storage/**/*.db` and `storage/{uploads,outputs,evidence}/*` are), creating risk of accidentally committing mentor videos/screenshots if pushed to GitHub.

---

## 7. Consolidated Checklist: Information Requiring Researcher Confirmation

Before drafting the final manuscript, the authors must confirm or supply:
1. **Behaviour Dataset Origin:** Exact public dataset names/citations and any custom videos used to generate `final_X_rich.npy` (`11,976` sequences) and `final_y.npy`, plus the preprocessing script (window length, stride, pose-extraction settings, train/test video split policy).
2. **Behaviour Leakage & Checkpoint Resolution:** Confirmation to re-train/re-evaluate BiLSTM cleanly (splitting raw videos *before* `Fall` oversampling) and clarify the Epoch 35 (`v2_best`) vs. Epoch 24 (`v2_final`) discrepancy.
3. **`RiskAggregator` Role:** Confirm whether `risk_aggregator.py` (`70:30` rule) is intentionally deprecated in favor of decoupled telemetry or intended to be integrated and evaluated in future work.
4. **Deployment Hardware & Operational Scope:** Target deployment hardware specs (CPU vs. GPU edge node), camera resolution/FPS, and whether any live classroom/webcam/RTSP pilot testing has occurred outside mocked unit tests.
5. **Media & Ethics Clearances:** Provenance/copyright/consent for `tests/assets/*` and `storage/uploads/*` clips prior to publishing annotated frame figures.

---

## 8. Recommended Experimental Protocol for Academic Publication

Because current BiLSTM metrics suffer from oversampling leakage (`Fall`) and lack an independent video test set, and webcam/CCTV streams only have mocked unit tests, the following safe experiments are recommended (performed in an isolated research workspace without altering production databases):

1. **Leakage-Free Behaviour Re-Training & Cross-Validation:**
   - Partition raw labelled behaviour videos strictly by **video/subject ID** (`70%` train / `15%` validation / `15%` test) **before** sliding-window segmentation (`30` frames) and **before** any oversampling (`Fall`) inside the training fold only.
   - Report Precision, Recall, F1, ROC-AUC/PR-AUC, and Confusion Matrix on the strictly untouched test fold for the exact deployed checkpoint.
2. **Ablation Experiments (Quantifying Architectural Contributions):**
   - `99` raw XYZ landmarks (`final_X.npy`) vs. `165` features (`final_X_rich.npy`) vs. anatomically paired limb distances (fixing the sequential `i` to `i+1` indexing).
   - Unidirectional LSTM vs. 3-layer BiLSTM vs. ST-GCN / Temporal ConvNet baseline.
   - Categorical Cross-Entropy vs. Focal Loss ($\gamma=2.0, \alpha=0.25$) and class weighting schemes.
   - Impact of `smooth_window=7` + `min_persistence_frames=2` + `cooldown_frames=45` on event-level False Alarm Rate (FAR) and detection delay (seconds from event onset to incident trigger).
3. **End-to-End Video & Live Stream Benchmarking:**
   - Benchmark full pipeline (including `WebVideoWriter` H.264 disk encoding and face-rich video clips where `EfficientNetB0` executes on 1–4 faces/frame) on both CPU (`i5-1135G7`) and GPU (`NVIDIA T4` / desktop RTX).
   - Conduct controlled end-to-end live webcam (`getUserMedia()`) and local LAN RTSP camera latency/packet-drop tests to replace mock-only coverage with empirical live-stream measurements.
4. **Face-to-Person Geometric Association Evaluation:**
   - Measure matching precision/recall and ambiguity-rejection rate of `FacePersonAssociationService` on multi-person overlapping clips (especially `Fight` sequences with rapid cross-over occlusions).
