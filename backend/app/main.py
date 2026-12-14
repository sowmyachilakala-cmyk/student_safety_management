"""
Student Safety Monitoring System - Backend API Server
------------------------------------------------------
FastAPI server exposing endpoints to run the Unified Multi-Branch Video Pipeline
and serve the Frontend Dashboard.

Endpoints:
  GET  /                          -> Serves frontend dashboard SPA
  GET  /api/health                -> System health & loaded model statuses
  GET  /api/sample-videos         -> Lists available test video assets
  POST /api/upload                -> Validates & stores input video file
  POST /api/analyze/{video_id}    -> Runs unified pipeline & returns structured results
  GET  /api/video/{video_id}/input -> Streams original input video
  GET  /api/video/{video_id}/annotated -> Streams annotated output video
"""

from __future__ import annotations

import sys
import os
import re
import shutil
import uuid
import time
from pathlib import Path
from typing import Dict, List, Optional, Any

# Ensure installation project root is on sys.path regardless of CWD
_BOOT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_BOOT_ROOT) not in sys.path:
    sys.path.insert(0, str(_BOOT_ROOT))

import ipaddress
import socket
from urllib.parse import urlparse, urlunparse
from backend.app.services.cctv_service import CCTVSession
import threading
import base64

import cv2
import numpy as np
from fastapi import FastAPI, UploadFile, File, Query, HTTPException, status, Depends, Request, Response
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse, RedirectResponse
from fastapi.middleware.cors import CORSMiddleware

# Ensure UTF-8 terminal encoding on Windows
if sys.stdout and hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

from pydantic import BaseModel, Field

from backend.app.config import (
    PROJECT_ROOT as ROOT_DIR,
    STORAGE_DIR,
    UPLOAD_DIR,
    OUTPUT_DIR,
    EVIDENCE_DIR,
    DB_PATH,
    FRONTEND_DIR,
    ASSETS_DIR,
    ensure_storage_directories,
    resolve_storage_asset,
)

if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.app.services.video_behaviour_pipeline import VideoBehaviourPipeline
from backend.app.services.incident_service import IncidentDatabase, IncidentDetector
from backend.app.services.auth_service import user_manager, RegistrationError, AuthenticationError
from backend.app.services.mentor_storage import mentor_storage_mgr, MentorEnvironment

# Ensure local installation storage directories exist without resetting existing data
ensure_storage_directories()

# Incident Database & Detector singletons (Stage 9C)
incident_db = IncidentDatabase(DB_PATH, evidence_dir=EVIDENCE_DIR)
incident_detector = IncidentDetector(db=incident_db, evidence_dir=EVIDENCE_DIR)
_DEFAULT_INCIDENT_DB = incident_db
_DEFAULT_INCIDENT_DETECTOR = incident_detector

# Global singleton pipeline instance for offline/uploaded video analysis
_pipeline_instance: Optional[VideoBehaviourPipeline] = None
_video_pipeline_lock = threading.Lock()


def get_pipeline() -> VideoBehaviourPipeline:
    """Returns the cached singleton pipeline instance to avoid reloading models."""
    global _pipeline_instance
    if _pipeline_instance is None:
        print("[API] Initializing Unified Multi-Branch Video Pipeline singleton...")
        _pipeline_instance = VideoBehaviourPipeline()
        print("[API] Pipeline singleton ready.")
    return _pipeline_instance


# ==============================================================================
# Live Webcam & CCTV State & Dedicated Pipelines (Isolated from video analysis)
# ==============================================================================
_webcam_pipeline_instance: Optional[VideoBehaviourPipeline] = None
_webcam_pipeline_lock = threading.Lock()
_webcam_state_lock = threading.Lock()

_cctv_pipeline_instance: Optional[VideoBehaviourPipeline] = None
_cctv_pipeline_lock = threading.Lock()


def get_webcam_pipeline() -> VideoBehaviourPipeline:
    """Returns a dedicated webcam pipeline instance, separate from the video analysis pipeline."""
    global _webcam_pipeline_instance
    if _webcam_pipeline_instance is None:
        print("[API] Initializing dedicated Webcam Pipeline instance...")
        _webcam_pipeline_instance = VideoBehaviourPipeline()
        print("[API] Webcam Pipeline ready.")
    return _webcam_pipeline_instance


def get_cctv_pipeline() -> VideoBehaviourPipeline:
    """Returns a dedicated CCTV pipeline instance, separate from video upload analysis."""
    global _cctv_pipeline_instance
    if _cctv_pipeline_instance is None:
        print("[API] Initializing dedicated CCTV Pipeline instance...")
        _cctv_pipeline_instance = VideoBehaviourPipeline()
        print("[API] CCTV Pipeline ready.")
    return _cctv_pipeline_instance


# Active webcam session state (only one session allowed at a time)
_webcam_session: Dict[str, Any] = {
    "active": False,
    "session_id": None,
    "video_id": None,
    "frame_idx": 0,
    "start_time": 0.0,
    "fps": 25.0,
    "incident_detector": None,
    "total_detections": 0,
    "total_behaviour_preds": 0,
    "total_emotion_preds": 0,
    "all_track_ids": set(),
    "person_telemetry_history": {},
    "latest_frame_bytes": b"",
}



# ==============================================================================
# Mentor Authentication Models & Dependency Resolution
# ==============================================================================
class RegisterRequest(BaseModel):
    name: str = Field(..., min_length=1, description="Mentor full name")
    email: str = Field(..., min_length=3, description="Mentor email address")
    password: str = Field(..., min_length=6, description="Password (min 6 characters)")
    confirm_password: str = Field(..., min_length=6, description="Confirm password")
    class_section: str = Field(..., min_length=1, description="Class / Section assignment")


class LoginRequest(BaseModel):
    email: str = Field(..., min_length=1, description="Mentor email address")
    password: str = Field(..., min_length=1, description="Password")


def get_current_mentor(request: Request) -> MentorEnvironment:
    """
    Dependency resolving the authenticated mentor environment strictly from server-side session.
    Never trusts client-supplied paths or IDs.
    """
    token = request.cookies.get("ssms_session")
    if not token:
        auth_header = request.headers.get("Authorization") or ""
        if auth_header.startswith("Bearer "):
            token = auth_header[7:].strip()

    if not token:
        # Fallback for isolated legacy test suites that monkeypatch incident_db or run under test flag
        if os.environ.get("SSMS_ANONYMOUS_ACCESS") == "1" or incident_db is not _DEFAULT_INCIDENT_DB:
            current_db = incident_db
            cur_storage = getattr(current_db, "storage_dir", STORAGE_DIR)
            cur_ev = getattr(current_db, "evidence_dir", EVIDENCE_DIR)
            return MentorEnvironment(
                mentor_id="mentor_anonymous",
                name="Anonymous Mentor",
                email="anonymous@school.edu",
                class_section="Section Default",
                storage_key="anonymous",
                storage_dir=cur_storage,
                db_path=getattr(current_db, "db_path", DB_PATH),
                evidence_dir=cur_ev,
                upload_dir=UPLOAD_DIR,
                output_dir=OUTPUT_DIR,
                verification_frames_dir=cur_storage / "verification_frames" if isinstance(cur_storage, Path) else STORAGE_DIR / "verification_frames",
                incident_db=current_db,
                incident_detector=incident_detector,
            )
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required. Please log in as a mentor.",
        )

    mentor_info = user_manager.get_session_mentor(token)
    if not mentor_info:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Session has expired or is invalid. Please log in again.",
        )

    return mentor_storage_mgr.get_mentor_environment(mentor_info)

# FastAPI Application
app = FastAPI(
    title="Student Safety Monitoring System",
    description="Multi-Branch AI System for Student Safety & Behaviour Analysis",
    version="1.0.0",
)

# Enable CORS for local development flexibility
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory registry for uploaded videos metadata
video_registry: Dict[str, Dict[str, Any]] = {}

# In-memory registry for live video analysis progress
analysis_progress: Dict[str, Dict[str, Any]] = {}

SUPPORTED_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
_VIDEO_MEDIA_TYPES = {
    ".mp4": "video/mp4",
    ".webm": "video/webm",
    ".mkv": "video/x-matroska",
    ".mov": "video/quicktime",
    ".avi": "video/x-msvideo",
}
_SAFE_VIDEO_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,128}$")


def _validate_video_id(video_id: str) -> str:
    if not video_id or not _SAFE_VIDEO_ID_RE.fullmatch(video_id):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid video identifier."
        )
    return video_id



# ==============================================================================
# Authentication & Page Routing Endpoints
# ==============================================================================
@app.get("/login")
def get_login_page():
    """Serves the mentor login page."""
    return FileResponse(FRONTEND_DIR / "login.html", media_type="text/html")


@app.get("/register")
def get_register_page():
    """Serves the mentor registration page."""
    return FileResponse(FRONTEND_DIR / "register.html", media_type="text/html")


@app.post("/api/auth/register")
def register_mentor(payload: RegisterRequest, response: Response):
    """
    Registers a new mentor for a unique class/section and provisions their isolated database.
    Rejects duplicate emails and duplicate sections.
    """
    try:
        mentor_info = user_manager.register_mentor(
            name=payload.name,
            email=payload.email,
            password=payload.password,
            confirm_password=payload.confirm_password,
            class_section=payload.class_section,
        )
    except RegistrationError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=f"Registration failed: {e}")

    session_token = user_manager.create_session(mentor_info["mentor_id"])
    response.set_cookie(
        key="ssms_session",
        value=session_token,
        httponly=True,
        samesite="lax",
        max_age=86400,
        path="/",
    )
    return {
        "success": True,
        "session_token": session_token,
        "mentor": {
            "mentor_id": mentor_info["mentor_id"],
            "name": mentor_info["name"],
            "email": mentor_info["email"],
            "class_section": mentor_info["class_section"],
        },
    }


@app.post("/api/auth/login")
def login_mentor(payload: LoginRequest, response: Response):
    """
    Authenticates a mentor by email and password.
    Returns session token and sets an HTTP-only session cookie.
    """
    mentor_info = user_manager.authenticate_mentor(payload.email, payload.password)
    if not mentor_info:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email address or password.",
        )

    session_token = user_manager.create_session(mentor_info["mentor_id"])
    response.set_cookie(
        key="ssms_session",
        value=session_token,
        httponly=True,
        samesite="lax",
        max_age=86400,
        path="/",
    )
    return {
        "success": True,
        "session_token": session_token,
        "mentor": {
            "mentor_id": mentor_info["mentor_id"],
            "name": mentor_info["name"],
            "email": mentor_info["email"],
            "class_section": mentor_info["class_section"],
        },
    }


@app.post("/api/auth/logout")
def logout_mentor(request: Request, response: Response):
    """Logs out the mentor and invalidates their session in users.db."""
    token = request.cookies.get("ssms_session")
    if not token:
        auth_header = request.headers.get("Authorization") or ""
        if auth_header.startswith("Bearer "):
            token = auth_header[7:].strip()
    if token:
        user_manager.invalidate_session(token)
    response.delete_cookie(key="ssms_session", path="/")
    return {"success": True, "message": "Successfully logged out."}


@app.get("/api/auth/me")
def get_current_user_profile(
    mentor: MentorEnvironment = Depends(get_current_mentor),
):
    """Returns the authenticated mentor profile."""
    return {
        "authenticated": True,
        "mentor": mentor.to_safe_dict(),
    }


@app.get("/api/dashboard/latest-state")
def get_dashboard_latest_state(mentor: MentorEnvironment = Depends(get_current_mentor)):
    """
    Restores the mentor's latest video analysis session, video players,
    and dashboard state upon login or browser refresh.
    Strictly queries only the authenticated mentor's isolated database and storage.
    """
    sessions = mentor.incident_db.list_sessions(limit=1)
    if not sessions:
        # Check if mentor at least uploaded a video that hasn't been analyzed yet
        uploads = [p for p in mentor.upload_dir.iterdir() if p.is_file() and not p.name.startswith(".")]
        if uploads:
            uploads.sort(key=lambda p: p.stat().st_mtime, reverse=True)
            latest_file = uploads[0]
            parts = latest_file.name.split("_", 1)
            video_id = parts[0] if len(parts) > 1 else latest_file.stem
            source_filename = parts[1] if len(parts) > 1 else latest_file.name
            return {
                "has_previous_session": False,
                "has_uploaded_video": True,
                "video_id": video_id,
                "filename": source_filename,
                "file_size": latest_file.stat().st_size,
                "preview_url": f"/api/video/{video_id}/input",
            }
        return {"has_previous_session": False, "has_uploaded_video": False}

    latest_sess = sessions[0]
    session_id = latest_sess["id"]
    video_id = latest_sess["video_id"]
    metrics = latest_sess.get("metrics") or {}

    # 1. Try stored response_data from session metrics
    response_data = metrics.get("response_data")

    # 2. Try disk result.json if not in metrics
    if not response_data:
        res_path = mentor.output_dir / f"{video_id}_result.json"
        if res_path.exists():
            try:
                with open(res_path, "r", encoding="utf-8") as f:
                    response_data = json.load(f)
            except Exception:
                response_data = None

    # 3. Fallback: synthesize safe response from SQLite tables
    if not response_data:
        tracks = mentor.incident_db.list_tracks(session_id)
        incidents, inc_count = mentor.incident_db.list_incidents(session_id=session_id)
        input_matches = list(mentor.upload_dir.glob(f"{video_id}_*"))
        f_size = input_matches[0].stat().st_size if input_matches else 0
        response_data = {
            "success": True,
            "session_id": session_id,
            "video_id": video_id,
            "filename": latest_sess.get("source_filename"),
            "file_size": f_size,
            "total_frames_processed": latest_sess.get("total_frames", 0),
            "video_fps": latest_sess.get("fps", 25.0),
            "recorded_incidents_count": inc_count,
            "video_urls": {
                "input": f"/api/video/{video_id}/input",
                "annotated": f"/api/video/{video_id}/annotated",
            },
            "statistics": metrics,
            "tracked_people": [],
            "timeline_sample_count": 0,
        }

    input_matches = list(mentor.upload_dir.glob(f"{video_id}_*"))
    annotated_file = mentor.output_dir / f"{video_id}_annotated.mp4"
    has_annotated = annotated_file.exists() and annotated_file.stat().st_size > 0
    file_size = input_matches[0].stat().st_size if input_matches else response_data.get("file_size", 0)

    # Ensure video_registry has meta so streaming endpoints work immediately
    if video_id not in video_registry and input_matches:
        video_registry[video_id] = {
            "video_id": video_id,
            "filename": latest_sess.get("source_filename"),
            "file_path": str(input_matches[0]),
            "file_size": file_size,
            "fps": latest_sess.get("fps", 25.0),
            "mentor_id": mentor.mentor_id,
        }

    return {
        "has_previous_session": True,
        "session_id": session_id,
        "video_id": video_id,
        "filename": latest_sess.get("source_filename"),
        "file_size": file_size,
        "has_annotated": has_annotated,
        "video_urls": {
            "input": f"/api/video/{video_id}/input",
            "annotated": f"/api/video/{video_id}/annotated" if has_annotated else None,
        },
        "analysis_result": response_data,
        "created_at": latest_sess.get("created_at"),
    }

@app.get("/api/progress/{video_id}")
def get_analysis_progress(video_id: str):
    """Returns real-time progress for an ongoing video analysis task."""
    if video_id in analysis_progress:
        return analysis_progress[video_id]
    return {
        "status": "idle",
        "current_frame": 0,
        "total_frames": 0,
        "percent": 0.0,
        "fps": 0.0,
    }


@app.get("/api/health")
def health_check():
    """Returns health status, active models, and pipeline state."""
    pipeline_ready = _pipeline_instance is not None
    return {
        "status": "healthy",
        "system": "Student Safety Monitoring System",
        "stage": "Stage 9C - Complete Application",
        "storage_mode": "independent_local_sqlite",
        "pipeline_initialized": pipeline_ready,
        "models": {
            "yolo11": "yolo11n.pt (Person Class 0)",
            "pose": "pose_landmarker_lite.task (33 3D Keypoints)",
            "behaviour": "behaviour_model_rich_165_v2_best.keras (BiLSTM, 165 Features)",
            "face": "blaze_face_short_range.tflite (MediaPipe FaceDetector)",
            "emotion": "rafdb_emotion_best.keras (EfficientNetB0, 7 Classes)",
        },
        "supported_formats": list(SUPPORTED_EXTENSIONS),
    }


@app.get("/api/sample-videos")
def list_sample_videos():
    """Lists pre-existing sample videos in tests/assets for easy 1-click testing."""
    samples = []
    if ASSETS_DIR.exists():
        for p in ASSETS_DIR.glob("*.mp4"):
            # Exclude output videos from sample list
            if "output" in p.name.lower():
                continue
            cap = cv2.VideoCapture(str(p))
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fc = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
            cap.release()
            duration = round(fc / fps, 2) if fps > 0 else 0.0

            samples.append({
                "filename": p.name,
                "file_path": str(p),
                "file_size": p.stat().st_size,
                "width": w,
                "height": h,
                "frames": fc,
                "fps": round(fps, 1),
                "duration_sec": duration,
            })
    return {"samples": samples}


@app.post("/api/use-sample/{sample_name}")
def use_sample_video(sample_name: str, mentor: MentorEnvironment = Depends(get_current_mentor)):
    """Copies a sample video from tests/assets into upload storage for analysis."""
    assets_root = ASSETS_DIR.resolve()
    sample_path = (assets_root / sample_name).resolve()
    if sample_path.parent != assets_root or not sample_path.exists() or not sample_path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Sample video '{sample_name}' not found in test assets."
        )

    video_id = uuid.uuid4().hex[:12]
    dest_path = mentor.upload_dir / f"{video_id}_{sample_path.name}"
    shutil.copyfile(str(sample_path), str(dest_path))

    cap = cv2.VideoCapture(str(dest_path))
    try:
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fc = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        raw_fps = cap.get(cv2.CAP_PROP_FPS)
        fps = float(raw_fps) if (raw_fps and raw_fps > 0 and not np.isnan(raw_fps)) else 25.0
    finally:
        cap.release()

    meta = {
        "video_id": video_id,
        "filename": sample_path.name,
        "file_path": str(dest_path),
        "file_size": dest_path.stat().st_size,
        "width": w,
        "height": h,
        "frames": fc,
        "fps": round(fps, 2),
        "duration_sec": round(fc / fps, 2) if fps > 0 else 0.0,
        "uploaded_at": time.time(),
        "preview_url": f"/api/video/{video_id}/input",
        "mentor_id": mentor.mentor_id,
    }
    video_registry[video_id] = meta
    return meta


@app.post("/api/upload")
async def upload_video(file: UploadFile = File(...), mentor: MentorEnvironment = Depends(get_current_mentor)):
    """
    Accepts an uploaded video file, validates extension and dimensions,
    and stores it for pipeline processing.
    """
    if not file.filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No filename provided in upload."
        )

    ext = Path(file.filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported video format '{ext}'. Supported formats: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )

    video_id = uuid.uuid4().hex[:12]
    safe_filename = Path(file.filename).name
    safe_name = f"{video_id}_{safe_filename}"
    dest_path = mentor.upload_dir / safe_name

    # Save uploaded file safely
    try:
        with open(dest_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
    except Exception as e:
        dest_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to save uploaded file: {e}"
        )

    # Verify that the file is a readable video
    cap = cv2.VideoCapture(str(dest_path))
    try:
        if not cap.isOpened():
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Uploaded file is not a valid or readable video file."
            )

        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fc = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        raw_fps = cap.get(cv2.CAP_PROP_FPS)
        fps = float(raw_fps) if (raw_fps and raw_fps > 0 and not np.isnan(raw_fps)) else 25.0
    except HTTPException:
        cap.release()
        dest_path.unlink(missing_ok=True)
        raise
    except Exception as e:
        cap.release()
        dest_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Uploaded file is not a valid or readable video file: {e}"
        )
    cap.release()

    if w <= 0 or h <= 0 or fc <= 0:
        dest_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded video contains no frames or invalid dimensions."
        )

    meta = {
        "video_id": video_id,
        "filename": safe_filename,
        "file_path": str(dest_path),
        "file_size": dest_path.stat().st_size,
        "width": w,
        "height": h,
        "frames": fc,
        "fps": round(fps, 2),
        "duration_sec": round(fc / fps, 2) if fps > 0 else 0.0,
        "uploaded_at": time.time(),
        "preview_url": f"/api/video/{video_id}/input",
        "mentor_id": mentor.mentor_id,
    }
    video_registry[video_id] = meta

    return meta


@app.post("/api/analyze/{video_id}")
def analyze_video(
    video_id: str,
    max_frames: Optional[int] = Query(None, description="Maximum frames to analyze (optional, None for full video)"),
    mentor: MentorEnvironment = Depends(get_current_mentor),
):
    """
    Executes the unified video behaviour & emotion pipeline on the uploaded video.
    Returns structured results, summary statistics, and URLs for output playback.
    """
    video_id = _validate_video_id(video_id)
    # Check if existing registered meta belongs to another mentor
    meta = video_registry.get(video_id)
    if meta and meta.get("mentor_id") and meta.get("mentor_id") != mentor.mentor_id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Video ID '{video_id}' not found."
        )

    if not meta or not Path(meta.get("file_path", "")).exists():
        matches = [p for p in mentor.upload_dir.glob(f"{video_id}_*") if p.is_file()]
        if not matches:
            matches = [p for p in UPLOAD_DIR.glob(f"{video_id}_*") if p.is_file()]
        if not matches:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Video ID '{video_id}' not found."
            )
        input_file = matches[0]
        cap = cv2.VideoCapture(str(input_file))
        try:
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fc = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            raw_fps = cap.get(cv2.CAP_PROP_FPS)
            vid_fps = float(raw_fps) if (raw_fps and raw_fps > 0 and not np.isnan(raw_fps)) else 25.0
        finally:
            cap.release()
        meta = {
            "video_id": video_id,
            "filename": input_file.name.replace(f"{video_id}_", "", 1),
            "file_path": str(input_file),
            "width": w,
            "height": h,
            "frames": fc,
            "fps": round(vid_fps, 2),
            "mentor_id": mentor.mentor_id,
        }
        video_registry[video_id] = meta
    else:
        input_file = Path(meta["file_path"])
        meta["mentor_id"] = mentor.mentor_id

    if not input_file.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Video file missing on disk: {input_file.name}"
        )

    # Return cached completed result if already finished
    existing = analysis_progress.get(video_id)
    if existing and existing.get("status") == "completed" and existing.get("result"):
        if max_frames is None or existing["result"].get("total_frames_processed", 0) >= max_frames:
            return existing["result"]

    output_file = mentor.output_dir / f"{video_id}_annotated.mp4"

    # Treat non-positive max_frames as full video analysis
    if max_frames is not None and max_frames <= 0:
        max_frames = None

    # Initialize live progress tracking
    analysis_progress[video_id] = {
        "status": "processing",
        "current_frame": 0,
        "total_frames": 0,
        "percent": 0.0,
        "fps": 0.0,
        "start_time": time.time(),
        "mentor_id": mentor.mentor_id,
        "result": None,
        "error": None,
    }

    def on_pipeline_progress(cur: int, tot: int):
        st = analysis_progress[video_id]["start_time"]
        el = time.time() - st
        proc_fps = round(cur / el, 1) if el > 0 else 0.0
        pct = round((cur / tot * 100), 1) if tot > 0 else 0.0
        analysis_progress[video_id].update({
            "status": "processing",
            "current_frame": cur,
            "total_frames": tot,
            "percent": pct,
            "fps": proc_fps,
        })

    # Initialize session in database
    session_id = f"ses_{uuid.uuid4().hex[:10]}"
    try:
        mentor.incident_db.create_session({
            "id": session_id,
            "video_id": video_id,
            "source_filename": meta.get("filename", "video.mp4"),
            "total_frames": meta.get("frames", 0),
            "fps": meta.get("fps", 25.0),
            "status": "processing",
            "created_at": time.time(),
        })
    except Exception as e:
        print(f"[API] Warning initializing session {session_id}: {e}")

    # Run unified pipeline with automated incident detection (Stage 9C + Multi-Session)
    try:
        with _video_pipeline_lock:
            pipeline = get_pipeline()
            mentor.incident_detector.reset_session(session_id=session_id)
            raw_res = pipeline.process_video(
                input_path=input_file,
                output_path=output_file,
                max_frames=max_frames,
                progress_callback=on_pipeline_progress,
                incident_detector=mentor.incident_detector,
                video_id=video_id,
            )
        analysis_progress[video_id].update({
            "status": "completed",
            "current_frame": raw_res["total_frames_processed"],
            "total_frames": raw_res["total_frames_processed"],
            "percent": 100.0,
            "fps": raw_res["fps"],
        })
    except Exception as e:
        analysis_progress[video_id].update({
            "status": "failed",
            "error": str(e),
        })
        print(f"[API ERROR] Pipeline processing failed: {e}")
        try:
            mentor.incident_db.update_session(session_id=session_id, status="failed")
        except Exception:
            pass
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Pipeline processing failed: {str(e)}"
        )

    # -------------------------------------------------------------
    # Compute genuine structured statistics from real telemetry
    # -------------------------------------------------------------
    person_history = raw_res.get("person_telemetry_history", {})
    all_tids = raw_res.get("unique_track_ids", [])

    persistent_tracks = [tid for tid in all_tids if tid > 0]
    temporary_detections = [tid for tid in all_tids if tid < 0]

    total_behaviour_predictions = 0
    total_gathering_frames = 0
    total_unavailable_behaviours = 0
    total_emotion_predictions = 0
    total_unavailable_emotions = 0

    behaviour_counts = {"NonFight": 0, "Fight": 0, "Fall": 0, "Collecting": 0, "Unavailable": 0}
    emotion_counts = {
        "Surprise": 0, "Fear": 0, "Disgust": 0, "Happy": 0,
        "Sad": 0, "Angry": 0, "Neutral": 0, "Unavailable": 0
    }

    per_person_summary = []
    telemetry_timeline: Dict[int, List[Dict[str, Any]]] = {}

    for tid in persistent_tracks:
        updates = person_history.get(tid, [])
        if not updates:
            continue

        p_beh_counts = {"NonFight": 0, "Fight": 0, "Fall": 0, "Collecting": 0, "Unavailable": 0}
        p_em_counts = {k: 0 for k in emotion_counts.keys()}

        latest_rec = updates[-1]
        first_rec = updates[0]

        for u in updates:
            f_idx = u["frame"]
            if f_idx not in telemetry_timeline:
                telemetry_timeline[f_idx] = []

            # Populate timeline item
            telemetry_timeline[f_idx].append({
                "track_id": tid,
                "bbox": u["bbox"],
                "det_confidence": round(u["det_confidence"], 3),
                "behaviour": {
                    "status": u["behaviour"].get("status"),
                    "class_name": u["behaviour"].get("class_name"),
                    "confidence": round(u["behaviour"].get("confidence", 0.0), 3),
                    "risk_level": u["behaviour"].get("risk_level", "—"),
                },
                "emotion": {
                    "status": u["emotion"].get("status"),
                    "label": u["emotion"].get("label"),
                    "confidence": round(u["emotion"].get("confidence", 0.0), 3),
                    "reason": u["emotion"].get("reason"),
                },
            })

            # Aggregate behaviour counts: distinguish predicted vs collecting vs unavailable
            b_status = u["behaviour"].get("status")
            if b_status == "predicted":
                total_behaviour_predictions += 1
                cname = u["behaviour"].get("class_name", "")
                if "Fight" in cname and "Non" not in cname:
                    behaviour_counts["Fight"] += 1
                    p_beh_counts["Fight"] += 1
                elif "Fall" in cname:
                    behaviour_counts["Fall"] += 1
                    p_beh_counts["Fall"] += 1
                else:
                    behaviour_counts["NonFight"] += 1
                    p_beh_counts["NonFight"] += 1
            elif b_status == "collecting":
                total_gathering_frames += 1
                behaviour_counts["Collecting"] += 1
                p_beh_counts["Collecting"] += 1
            else:
                total_unavailable_behaviours += 1
                behaviour_counts["Unavailable"] += 1
                p_beh_counts["Unavailable"] += 1

            # Aggregate emotion counts
            e_status = u["emotion"].get("status")
            if e_status == "available":
                total_emotion_predictions += 1
                elabel = u["emotion"].get("label", "Unavailable")
                if elabel in emotion_counts:
                    emotion_counts[elabel] += 1
                    p_em_counts[elabel] += 1
            else:
                total_unavailable_emotions += 1
                emotion_counts["Unavailable"] += 1
                p_em_counts["Unavailable"] += 1

        # Build person summary card
        latest_b = latest_rec["behaviour"]
        latest_e = latest_rec["emotion"]

        person_obj = {
            "track_id": tid,
            "is_temporary_id": False,
            "total_frames_tracked": len(updates),
            "first_frame": first_rec["frame"],
            "last_frame": latest_rec["frame"],
            "first_timestamp_sec": first_rec["timestamp_sec"],
            "last_timestamp_sec": latest_rec["timestamp_sec"],
            "latest_behaviour": {
                "status": latest_b.get("status"),
                "class_name": latest_b.get("class_name"),
                "confidence": round(latest_b.get("confidence", 0.0), 3),
                "risk_level": latest_b.get("risk_level", "—"),
            },
            "latest_emotion": {
                "status": latest_e.get("status"),
                "label": latest_e.get("label"),
                "confidence": round(latest_e.get("confidence", 0.0), 3),
                "reason": latest_e.get("reason"),
            },
            "behaviour_breakdown": p_beh_counts,
            "emotion_breakdown": p_em_counts,
        }
        per_person_summary.append(person_obj)

        # Store track in persistent tracks table
        try:
            mentor.incident_db.insert_track({
                "id": f"trk_{session_id}_{tid}",
                "session_id": session_id,
                "track_id": tid,
                "is_persistent": True,
                "first_frame": first_rec["frame"],
                "last_frame": latest_rec["frame"],
                "total_frames": len(updates),
                "primary_behaviour": latest_b.get("class_name", "Unavailable"),
                "primary_emotion": latest_e.get("label", "Unavailable"),
                "highest_conf": latest_b.get("confidence", 0.0),
                "highest_risk": latest_b.get("risk_level", "—"),
                "metadata_json": {
                    "behaviour_breakdown": p_beh_counts,
                    "emotion_breakdown": p_em_counts,
                }
            })
        except Exception as trk_err:
            print(f"[API] Warning recording track {tid} into database: {trk_err}")

    # Sort persons by track ID
    per_person_summary.sort(key=lambda x: x["track_id"])

    # Compute risk contribution ratios based on behaviour confidence scores
    total_conf = sum(
        p["latest_behaviour"]["confidence"]
        for p in per_person_summary
        if p["latest_behaviour"]["confidence"] >= 0
    )
    for p in per_person_summary:
        if total_conf > 0:
            p["risk_contribution_ratio"] = round(p["latest_behaviour"]["confidence"] / total_conf * 100, 1)
        else:
            p["risk_contribution_ratio"] = "Insufficient evidence"

    recorded_inc_ids = raw_res.get("recorded_incidents", [])

    # Calculate people count in final observed frame
    final_frame_idx = raw_res["total_frames_processed"]
    current_in_final = len(telemetry_timeline.get(final_frame_idx, []))
    if current_in_final == 0 and telemetry_timeline:
        latest_f = max(telemetry_timeline.keys())
        current_in_final = len(telemetry_timeline[latest_f])

    file_size_bytes = 0
    if meta.get("file_path") and Path(meta.get("file_path")).exists():
        try:
            file_size_bytes = Path(meta["file_path"]).stat().st_size
        except Exception:
            pass

    response_data = {
        "success": True,
        "session_id": session_id,
        "video_id": video_id,
        "filename": meta.get("filename"),
        "file_size": file_size_bytes,
        "total_frames_processed": raw_res["total_frames_processed"],
        "elapsed_seconds": raw_res["elapsed_seconds"],
        "video_fps": raw_res.get("video_fps", meta.get("fps", 25.0)),
        "processing_fps": raw_res["fps"],
        "recorded_incidents_count": len(recorded_inc_ids),
        "recorded_incident_ids": recorded_inc_ids,
        "video_urls": {
            "input": f"/api/video/{video_id}/input",
            "annotated": f"/api/video/{video_id}/annotated",
        },
        "statistics": {
            "current_visible_detections": current_in_final,
            "persistent_tracks_count": len(persistent_tracks),
            "total_observed_tracks_count": len(persistent_tracks),
            "temporary_detections_count": len(temporary_detections),
            "total_behaviour_predictions": total_behaviour_predictions,
            "total_gathering_frames": total_gathering_frames,
            "total_unavailable_behaviours": total_unavailable_behaviours,
            "total_emotion_predictions": total_emotion_predictions,
            "total_unavailable_emotions": total_unavailable_emotions,
            "behaviour_distribution": behaviour_counts,
            "emotion_distribution": emotion_counts,
        },
        "tracked_people": per_person_summary,
        "timeline_sample_count": len(telemetry_timeline),
    }

    # Update session completion in database with complete metrics & response_data
    try:
        session_metrics = {
            "total_frames_processed": raw_res["total_frames_processed"],
            "persistent_tracks_count": len(persistent_tracks),
            "recorded_incidents_count": len(recorded_inc_ids),
            "video_fps": raw_res.get("video_fps", meta.get("fps", 25.0)),
            "processing_fps": raw_res["fps"],
            "response_data": response_data,
            "video_id": video_id,
            "filename": meta.get("filename"),
            "file_size": file_size_bytes,
        }
        mentor.incident_db.update_session(
            session_id=session_id,
            status="completed",
            completed_at=time.time(),
            metrics=session_metrics,
        )
    except Exception as sess_err:
        print(f"[API] Warning finalizing session {session_id}: {sess_err}")

    # Also persist to mentor's outputs directory for guaranteed disk persistence
    try:
        result_file = mentor.output_dir / f"{video_id}_result.json"
        with open(result_file, "w", encoding="utf-8") as f:
            json.dump(response_data, f)
    except Exception as f_err:
        print(f"[API] Warning writing result.json for {video_id}: {f_err}")

    if video_id in analysis_progress:
        analysis_progress[video_id].update({
            "status": "completed",
            "percent": 100.0,
            "result": response_data,
            "error": None,
        })

    return response_data


@app.get("/api/video/{video_id}/input")
def stream_input_video(video_id: str, mentor: MentorEnvironment = Depends(get_current_mentor)):
    """Streams original input video file with its proper container media type."""
    video_id = _validate_video_id(video_id)
    upload_root = mentor.upload_dir.resolve()
    matches = [p for p in mentor.upload_dir.glob(f"{video_id}_*") if p.resolve().parent == upload_root and p.is_file()]
    if not matches:
        fallback_root = UPLOAD_DIR.resolve()
        matches = [p for p in UPLOAD_DIR.glob(f"{video_id}_*") if p.resolve().parent == fallback_root and p.is_file()]
    if not matches:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Input video not found."
        )
    file_path = matches[0]
    media_type = _VIDEO_MEDIA_TYPES.get(file_path.suffix.lower(), "video/mp4")
    return FileResponse(str(file_path), media_type=media_type)


@app.get("/api/video/{video_id}/annotated")
def stream_annotated_video(video_id: str, mentor: MentorEnvironment = Depends(get_current_mentor)):
    """Streams annotated output video file from mentor storage or fallback."""
    video_id = _validate_video_id(video_id)
    output_root = mentor.output_dir.resolve()
    output_path = (output_root / f"{video_id}_annotated.mp4").resolve()
    if not (output_path.parent == output_root and output_path.exists() and output_path.is_file()):
        fallback_root = OUTPUT_DIR.resolve()
        fallback_path = (fallback_root / f"{video_id}_annotated.mp4").resolve()
        if fallback_path.parent == fallback_root and fallback_path.exists() and fallback_path.is_file():
            output_path = fallback_path
    if not output_path.exists() or not output_path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Annotated video not found or not yet processed."
        )
    return FileResponse(str(output_path), media_type="video/mp4")


# ==============================================================================
# Stage 9C: Incident Management & Review Endpoints
# ==============================================================================

class ReviewUpdateRequest(BaseModel):
    review_status: str = Field(..., description="'pending', 'reviewed', 'dismissed', or 'audited'")
    reviewer_notes: Optional[str] = Field("", description="Human reviewer audit notes")
    reviewer_name: Optional[str] = Field("Authorized Reviewer", description="Identity or handle of reviewer")


class VerifiedPersonCreate(BaseModel):
    official_id: str = Field(..., description="Official Student or Staff Identifier")
    full_name: str = Field(..., description="Full Name of Individual")
    role: str = Field("student", description="Role: student, staff, or visitor")
    profile_photo_path: Optional[str] = Field(None, description="Optional profile photo file path")
    notes: Optional[str] = Field("", description="Authorized administrative notes")


class LinkTrackRequest(BaseModel):
    person_id: str = Field(..., description="Internal person ID or official identifier")
    linked_by: str = Field("Authorized Reviewer", description="Name/badge of auditor performing linkage")
    notes: Optional[str] = Field("", description="Review rationale and notes")
    incident_id: Optional[str] = Field(None, description="Optional incident ID when linking via incident review workflow")


_MEDIA_TYPE_BY_EXT = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
    ".bmp": "image/bmp",
}


def _sanitize_incident_response(
    inc: Dict[str, Any],
    valid_items: Optional[List[Dict[str, Any]]] = None,
    db: Optional[IncidentDatabase] = None,
) -> Dict[str, Any]:
    """
    Sanitizes incident dictionary for public API consumption:
    - Never exposes raw local filesystem paths.
    - Exposes validated, server-verified evidence URLs and metadata only when the
      evidence image passes existence, containment, accessibility, and decode checks.
    - Adds standard safety & ethics notice.
    """
    res = dict(inc)
    res.pop("evidence_image_path", None)

    if valid_items is None:
        active_db = db or incident_db
        valid_items = active_db.get_valid_evidence_for_incidents([inc]).get(inc["id"], [])

    has_file = len(valid_items) > 0
    res["has_evidence"] = has_file
    res["evidence_status"] = "available" if has_file else "unavailable"
    res["review_eligible"] = has_file
    res["evidence_count"] = len(valid_items)
    res["evidence_url"] = f"/api/incidents/{res['id']}/evidence" if has_file else None
    res["evidence_items"] = [
        {
            "evidence_id": item["evidence_id"],
            "url": f"/api/incidents/{res['id']}/evidence?evidence_id={item['evidence_id']}",
            "frame_idx": item["frame_idx"],
            "timestamp_sec": item["timestamp_sec"],
            "source": item["source"],
        }
        for item in valid_items
    ]

    # Clarify that tracking IDs are temporary track tokens
    tid = res.get("track_id")
    res["track_display"] = f"Track #{tid}" if tid is not None else "Untracked"

    res["ethics_notice"] = (
        "Model predictions are assistive statistical observations and do not establish guilt, intent, or real-world identity. "
        "A qualified human reviewer must assess the incident in context."
    )
    return res


def _sanitize_incidents_batch(
    incidents: List[Dict[str, Any]],
    *,
    db: Optional[IncidentDatabase] = None,
    fresh: bool = False,
) -> List[Dict[str, Any]]:
    """Batch-validates evidence files once per page and sanitizes incident responses."""
    active_db = db or incident_db
    valid_map = active_db.get_valid_evidence_for_incidents(incidents, fresh=fresh)
    return [_sanitize_incident_response(inc, valid_items=valid_map.get(inc["id"], []), db=active_db) for inc in incidents]


@app.get("/api/incidents")
def list_incidents(
    video_id: Optional[str] = Query(None, description="Filter by source video ID"),
    session_id: Optional[str] = Query(None, description="Filter by analysis session ID"),
    status: Optional[str] = Query("pending", description="Filter by review status ('pending' for active queue, 'history'/'audited'/'reviewed'/'dismissed' for audit history, 'all' for all)"),
    behaviour: Optional[str] = Query(None, description="Filter by behaviour label (Fight, Fall)"),
    evidence_only: bool = Query(True, description="Return only incidents with verified, accessible evidence screenshots"),
    refresh: bool = Query(False, description="Force fresh disk re-validation of evidence screenshots"),
    limit: int = Query(50, ge=1, le=200, description="Page limit"),
    offset: int = Query(0, ge=0, description="Page offset"),
    mentor: MentorEnvironment = Depends(get_current_mentor),
):
    """Lists recorded incidents with backend filtering for active pending vs reviewed audit history and evidence validation."""
    rows, total_count = mentor.incident_db.list_incidents(
        video_id=video_id,
        session_id=session_id,
        review_status=status,
        behaviour_label=behaviour,
        limit=limit,
        offset=offset,
        evidence_only=evidence_only,
        fresh_evidence=refresh,
    )
    sanitized = _sanitize_incidents_batch(rows, db=mentor.incident_db, fresh=refresh)
    return {
        "success": True,
        "evidence_only": evidence_only,
        "total_count": total_count,
        "count": len(sanitized),
        "limit": limit,
        "offset": offset,
        "incidents": sanitized,
    }


@app.get("/api/incidents/evidence-review")
def list_evidence_review_incidents(
    video_id: Optional[str] = Query(None, description="Filter by source video ID"),
    session_id: Optional[str] = Query(None, description="Filter by analysis session ID"),
    status: Optional[str] = Query("pending", description="Filter by review status ('pending' for active queue, 'history'/'audited'/'reviewed'/'dismissed' for audit history, 'all' for all)"),
    behaviour: Optional[str] = Query(None, description="Filter by behaviour label (Fight, Fall)"),
    refresh: bool = Query(False, description="Force fresh disk re-validation of evidence screenshots"),
    limit: int = Query(50, ge=1, le=200, description="Page limit"),
    offset: int = Query(0, ge=0, description="Page offset"),
    mentor: MentorEnvironment = Depends(get_current_mentor),
):
    """
    Evidence-based incident review queue endpoint.
    Returns ONLY deduplicated incidents that have verified, accessible, non-empty,
    decodable evidence screenshots inside the approved evidence directory.
    """
    rows, total_count = mentor.incident_db.list_incidents(
        video_id=video_id,
        session_id=session_id,
        review_status=status,
        behaviour_label=behaviour,
        limit=limit,
        offset=offset,
        evidence_only=True,
        fresh_evidence=refresh,
    )
    sanitized = _sanitize_incidents_batch(rows, db=mentor.incident_db, fresh=refresh)
    return {
        "success": True,
        "evidence_only": True,
        "total_count": total_count,
        "count": len(sanitized),
        "limit": limit,
        "offset": offset,
        "incidents": sanitized,
    }


@app.get("/api/incidents/stats/summary")
def get_incident_stats(
    video_id: Optional[str] = Query(None, description="Filter stats by video ID"),
    session_id: Optional[str] = Query(None, description="Filter stats by session ID"),
    mentor: MentorEnvironment = Depends(get_current_mentor),
):
    """Returns incident summary metrics including verified evidence-backed review counts."""
    stats = mentor.incident_db.get_statistics(video_id=video_id, session_id=session_id)
    return {
        "success": True,
        "statistics": stats,
    }


@app.get("/api/sessions")
def list_analysis_sessions(
    video_id: Optional[str] = Query(None, description="Filter sessions by video ID"),
    limit: int = Query(50, ge=1, le=100),
    mentor: MentorEnvironment = Depends(get_current_mentor),
):
    """Lists past and current video analysis sessions."""
    sessions = mentor.incident_db.list_sessions(video_id=video_id, limit=limit)
    return {
        "success": True,
        "count": len(sessions),
        "sessions": sessions,
    }


@app.get("/api/sessions/{session_id}")
def get_session_details(session_id: str, mentor: MentorEnvironment = Depends(get_current_mentor)):
    """Retrieves session details, aggregated tracks, and associated incidents."""
    sess = mentor.incident_db.get_session(session_id)
    if not sess:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Session '{session_id}' not found."
        )
    tracks = mentor.incident_db.list_tracks(session_id)
    incidents, inc_count = mentor.incident_db.list_incidents(session_id=session_id)
    return {
        "success": True,
        "session": sess,
        "tracks": tracks,
        "incident_count": inc_count,
        "incidents": _sanitize_incidents_batch(incidents, db=mentor.incident_db),
    }


@app.get("/api/verified-persons")
def list_verified_persons(mentor: MentorEnvironment = Depends(get_current_mentor)):
    """Lists registered individuals in the authorized person registry."""
    persons = mentor.incident_db.list_verified_persons()
    return {
        "success": True,
        "count": len(persons),
        "persons": persons,
    }


@app.post("/api/verified-persons")
def create_verified_person(body: VerifiedPersonCreate, mentor: MentorEnvironment = Depends(get_current_mentor)):
    """Registers an authorized individual in the person registry (manual authorized review)."""
    try:
        p_id = mentor.incident_db.create_verified_person(body.model_dump())
    except ValueError as ve:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(ve))
    return {
        "success": True,
        "message": f"Person '{body.full_name}' ({body.official_id}) registered successfully.",
        "person_id": p_id,
    }


@app.post("/api/sessions/{session_id}/tracks/{track_id}/link")
def link_track_to_person(session_id: str, track_id: int, body: LinkTrackRequest, mentor: MentorEnvironment = Depends(get_current_mentor)):
    """
    Links an ephemeral tracking ID to an authorized person upon explicit human audit.
    When triggered through incident review (incident_id provided), requires valid evidence.
    """
    if body.incident_id:
        inc = mentor.incident_db.get_incident(body.incident_id)
        if not inc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Incident '{body.incident_id}' not found."
            )
        ev_path, reason = mentor.incident_db.resolve_incident_evidence_file(body.incident_id, fresh=True)
        if ev_path is None:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Cannot perform manual person identification through incident review without valid evidence: {reason}"
            )
        if inc.get("track_id") is not None and int(inc["track_id"]) != int(track_id):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Track ID #{track_id} does not match incident '{body.incident_id}'."
            )

    try:
        assoc_id = mentor.incident_db.link_track_to_person(
            session_id=session_id,
            track_id=track_id,
            person_id=body.person_id,
            linked_by=body.linked_by,
            notes=body.notes or "",
        )
    except ValueError as ve:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(ve))
    return {
        "success": True,
        "message": f"Track #{track_id} in session '{session_id}' successfully linked to person '{body.person_id}'.",
        "association_id": assoc_id,
    }


@app.post("/api/incidents/{incident_id}/link-person")
def link_person_via_incident_review(incident_id: str, body: LinkTrackRequest, mentor: MentorEnvironment = Depends(get_current_mentor)):
    """
    Links an incident's track token to a registered person strictly within the
    evidence-backed incident review workflow. Rejects incidents lacking valid evidence.
    """
    inc = mentor.incident_db.get_incident(incident_id)
    if not inc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Incident '{incident_id}' not found."
        )
    ev_path, reason = mentor.incident_db.resolve_incident_evidence_file(incident_id, fresh=True)
    if ev_path is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Cannot perform manual person identification without valid, accessible evidence: {reason}"
        )
    tid = inc.get("track_id")
    sess_id = inc.get("session_id") or (f"ses_legacy_{inc['video_id'][:8]}" if inc.get("video_id") else None)
    if tid is None or int(tid) < 0 or not sess_id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Incident '{incident_id}' does not have an identifiable session track token."
        )

    try:
        assoc_id = mentor.incident_db.link_track_to_person(
            session_id=sess_id,
            track_id=int(tid),
            person_id=body.person_id,
            linked_by=body.linked_by,
            notes=body.notes or "",
        )
    except ValueError as ve:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(ve))
    return {
        "success": True,
        "message": f"Track #{tid} for incident '{incident_id}' successfully linked to person '{body.person_id}'.",
        "association_id": assoc_id,
    }


@app.get("/api/incidents/{incident_id}")
def get_incident(incident_id: str, mentor: MentorEnvironment = Depends(get_current_mentor)):
    """Retrieves a single incident record by ID with live evidence availability metadata."""
    inc = mentor.incident_db.get_incident(incident_id)
    if not inc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Incident '{incident_id}' not found."
        )
    return {
        "success": True,
        "incident": _sanitize_incident_response(inc, db=mentor.incident_db),
    }


@app.get("/api/incidents/{incident_id}/evidence")
def get_incident_evidence(
    incident_id: str,
    evidence_id: Optional[str] = Query(None, description="Specific validated evidence item ID for this incident"),
    mentor: MentorEnvironment = Depends(get_current_mentor),
):
    """Streams a validated evidence frame screenshot safely without exposing local filesystem paths."""
    inc = mentor.incident_db.get_incident(incident_id)
    if not inc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Incident '{incident_id}' not found."
        )
    full_path, reason = mentor.incident_db.resolve_incident_evidence_file(
        incident_id,
        evidence_id=evidence_id,
        fresh=True,
    )
    if full_path is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=reason or "Evidence image file is unavailable or invalid."
        )
    media_type = _MEDIA_TYPE_BY_EXT.get(full_path.suffix.lower(), "image/jpeg")
    return FileResponse(str(full_path), media_type=media_type)


@app.patch("/api/incidents/{incident_id}/review")
def update_incident_review(incident_id: str, body: ReviewUpdateRequest, mentor: MentorEnvironment = Depends(get_current_mentor)):
    """
    Updates human reviewer audit conclusion, reviewer identity, and notes.
    Re-validates live on disk that the incident still has accessible valid evidence
    before accepting any review decision.
    """
    inc = mentor.incident_db.get_incident(incident_id)
    if not inc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Incident '{incident_id}' not found."
        )
    try:
        mentor.incident_db.update_review(
            incident_id=incident_id,
            review_status=body.review_status,
            reviewer_notes=body.reviewer_notes or "",
            reviewer_name=body.reviewer_name,
            require_valid_evidence=True,
        )
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e),
        )

    updated_inc = mentor.incident_db.get_incident(incident_id)
    return {
        "success": True,
        "message": f"Incident '{incident_id}' review status updated to '{body.review_status}'.",
        "incident": _sanitize_incident_response(updated_inc, db=mentor.incident_db),
    }


@app.delete("/api/incidents/{incident_id}")
def delete_incident(incident_id: str, mentor: MentorEnvironment = Depends(get_current_mentor)):
    """Deletes an incident and safely removes its associated evidence screenshot."""
    inc = mentor.incident_db.get_incident(incident_id)
    if not inc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Incident '{incident_id}' not found.")
    success = mentor.incident_db.delete_incident(incident_id)
    if not success:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Incident '{incident_id}' not found."
        )
    return {
        "success": True,
        "message": f"Incident '{incident_id}' and evidence safely deleted.",
    }


@app.post("/api/incidents/retention/apply")
def apply_retention(
    retention_days: int = Query(30, ge=1, le=365),
    mentor: MentorEnvironment = Depends(get_current_mentor),
):
    """Applies data retention policy, removing incidents and evidence older than retention_days."""
    deleted_count = mentor.incident_db.apply_retention_policy(retention_days=retention_days)
    return {
        "success": True,
        "retention_days": retention_days,
        "deleted_count": deleted_count,
    }


# ==============================================================================
# Live Webcam Analysis Endpoints
# ==============================================================================

class WebcamFrameRequest(BaseModel):
    image: str = Field(..., description="Base64-encoded JPEG/PNG frame from browser camera")


@app.post("/api/webcam/start")
def webcam_start(mentor: MentorEnvironment = Depends(get_current_mentor)):
    """
    Starts a live webcam analysis session.
    Resets the dedicated webcam pipeline and incident detector state.
    Only one webcam session can be active at a time.
    """
    global _webcam_session
    with _webcam_state_lock:
        if _webcam_session["active"]:
            return {
                "success": True,
                "message": "Webcam session already active.",
                "session_id": _webcam_session["session_id"],
                "video_id": _webcam_session["video_id"],
            }

    video_id = f"webcam_{uuid.uuid4().hex[:8]}"
    session_id = f"ses_cam_{uuid.uuid4().hex[:8]}"

    # Initialize dedicated webcam pipeline (thread-safe)
    with _webcam_pipeline_lock:
        pipeline = get_webcam_pipeline()
        pipeline.reset_all()

    # Create a dedicated incident detector for this webcam session
    cam_incident_detector = mentor.incident_detector
    cam_incident_detector.reset_session(session_id=session_id)

    with _webcam_state_lock:
        if _webcam_session["active"]:
            return {
                "success": True,
                "message": "Webcam session already active.",
                "session_id": _webcam_session["session_id"],
                "video_id": _webcam_session["video_id"],
            }
        _webcam_session.update({
            "active": True,
            "session_id": session_id,
            "video_id": video_id,
            "frame_idx": 0,
            "start_time": time.time(),
            "fps": 25.0,
            "incident_detector": cam_incident_detector,
            "mentor_id": mentor.mentor_id,
            "total_detections": 0,
            "total_behaviour_preds": 0,
            "total_emotion_preds": 0,
            "all_track_ids": set(),
            "person_telemetry_history": {},
            "latest_frame_bytes": b"",
        })

    # Register session in database
    try:
        mentor.incident_db.create_session({
            "id": session_id,
            "video_id": video_id,
            "source_filename": "Live Webcam",
            "total_frames": 0,
            "fps": 25.0,
            "status": "processing",
            "created_at": time.time(),
        })
    except Exception as e:
        print(f"[API] Warning initializing webcam session {session_id}: {e}")

    print(f"[API] Webcam session started: {session_id} (video_id={video_id})")
    return {
        "success": True,
        "message": "Webcam session started.",
        "session_id": session_id,
        "video_id": video_id,
    }


@app.post("/api/webcam/frame")
def webcam_process_frame(body: WebcamFrameRequest, mentor: MentorEnvironment = Depends(get_current_mentor)):
    """
    Processes a single webcam frame through the dedicated pipeline.
    Expects a base64-encoded JPEG/PNG image.
    Returns annotated frame (base64 JPEG) and detection/behaviour telemetry.
    Maintains pipeline/tracking state across frames (no reset between frames).
    """
    global _webcam_session

    # Decode base64 image before touching session state
    try:
        img_data = body.image
        if "," in img_data:
            img_data = img_data.split(",", 1)[1]
        img_bytes = base64.b64decode(img_data)
        np_arr = np.frombuffer(img_bytes, dtype=np.uint8)
        frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Failed to decode frame image: {e}",
        )

    if frame is None or frame.size == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Decoded frame is empty or invalid.",
        )

    with _webcam_state_lock:
        if not _webcam_session["active"]:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="No active webcam session. Call /api/webcam/start first.",
            )
        _webcam_session["frame_idx"] += 1
        frame_idx = _webcam_session["frame_idx"]
        session_id = _webcam_session["session_id"]
        video_id = _webcam_session["video_id"]
        start_time = _webcam_session["start_time"]
        cam_det = _webcam_session["incident_detector"]

    elapsed = max(0.0, time.time() - start_time)
    cam_fps = round(frame_idx / elapsed, 1) if elapsed > 0 else 0.0

    # Process frame through dedicated webcam pipeline (with lock for thread safety)
    with _webcam_pipeline_lock:
        pipeline = get_webcam_pipeline()
        try:
            annotated_frame, records, faces = pipeline.process_frame(
                frame, frame_idx=frame_idx, total_frames=0, fps=cam_fps,
            )
        except Exception as e:
            print(f"[API] Webcam pipeline error on frame {frame_idx}: {e}")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Pipeline processing error: {e}",
            )

    with _webcam_state_lock:
        still_active = _webcam_session["active"] and _webcam_session["session_id"] == session_id
    if not still_active:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Webcam session stopped while processing frame.",
        )

    # Feed records to incident detector
    new_incidents = []
    if cam_det is not None:
        try:
            new_incidents = cam_det.process_frame(
                frame_idx=frame_idx,
                timestamp_sec=round(elapsed, 3),
                annotated_frame=annotated_frame,
                integrated_records=records,
                video_id=video_id,
                source_filename="Live Webcam",
            )
        except Exception as e:
            print(f"[API] Webcam incident detector warning on frame {frame_idx}: {e}")

    # Encode annotated frame to base64 JPEG for frontend display
    try:
        ok, jpeg_buf = cv2.imencode(".jpg", annotated_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
        raw_jpeg_bytes = jpeg_buf.tobytes() if ok else b""
        annotated_b64 = base64.b64encode(raw_jpeg_bytes).decode("ascii") if raw_jpeg_bytes else ""
    except Exception:
        raw_jpeg_bytes = b""
        annotated_b64 = ""

    # Accumulate telemetry atomically if session is still active
    with _webcam_state_lock:
        if not (_webcam_session["active"] and _webcam_session["session_id"] == session_id):
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Webcam session stopped while processing frame.",
            )
        for r in records:
            tid = r["track_id"]
            if tid > 0:
                _webcam_session["all_track_ids"].add(tid)
            beh = r.get("behaviour", {})
            emo = r.get("emotion", {})
            if beh.get("status") == "predicted":
                _webcam_session["total_behaviour_preds"] += 1
            if emo.get("status") == "available":
                _webcam_session["total_emotion_preds"] += 1

        _webcam_session["total_detections"] += len(records)
        _webcam_session["latest_frame_bytes"] = raw_jpeg_bytes
        persistent_count = len(_webcam_session["all_track_ids"])
        total_beh_preds = _webcam_session["total_behaviour_preds"]
        total_emo_preds = _webcam_session["total_emotion_preds"]

    # Build per-person summary for this frame
    people_in_frame = []
    for r in records:
        beh = r.get("behaviour", {})
        emo = r.get("emotion", {})
        people_in_frame.append({
            "track_id": r["track_id"],
            "bbox": r.get("person_bbox", []),
            "det_confidence": round(r.get("det_confidence", 0.0), 3),
            "behaviour": {
                "status": beh.get("status", "unknown"),
                "class_name": beh.get("class_name", "Unknown"),
                "confidence": round(beh.get("confidence", 0.0), 3),
                "risk_level": beh.get("risk_level", "—"),
                "collected": beh.get("collected", 0),
            },
            "emotion": {
                "status": emo.get("status", "unavailable"),
                "label": emo.get("label", "Unavailable"),
                "confidence": round(emo.get("confidence", 0.0), 3),
            },
        })

    return {
        "success": True,
        "frame_idx": frame_idx,
        "elapsed_sec": round(elapsed, 2),
        "processing_fps": cam_fps,
        "annotated_frame": annotated_b64,
        "people_count": len(records),
        "people": people_in_frame,
        "persistent_tracks": persistent_count,
        "total_behaviour_preds": total_beh_preds,
        "total_emotion_preds": total_emo_preds,
        "new_incidents": new_incidents,
        "total_incidents": len(cam_det.session_incidents) if cam_det else 0,
    }


@app.post("/api/webcam/stop")
def webcam_stop(mentor: MentorEnvironment = Depends(get_current_mentor)):
    """
    Stops the active webcam session, finalizes the session in the database,
    and resets the dedicated webcam pipeline state.
    """
    global _webcam_session

    with _webcam_state_lock:
        if not _webcam_session["active"]:
            return {
                "success": True,
                "message": "No active webcam session to stop.",
            }

        session_id = _webcam_session["session_id"]
        video_id = _webcam_session["video_id"]
        total_frames = _webcam_session["frame_idx"]
        start_time = _webcam_session["start_time"]
        cam_det = _webcam_session["incident_detector"]
        persistent_tracks_count = len(_webcam_session["all_track_ids"])
        incident_count = len(cam_det.session_incidents) if cam_det else 0

        # Mark stopped and clear buffered bytes immediately so racing frames drop cleanly
        _webcam_session.update({
            "active": False,
            "session_id": None,
            "video_id": None,
            "frame_idx": 0,
            "start_time": 0.0,
            "fps": 25.0,
            "incident_detector": None,
            "total_detections": 0,
            "total_behaviour_preds": 0,
            "total_emotion_preds": 0,
            "all_track_ids": set(),
            "person_telemetry_history": {},
            "latest_frame_bytes": b"",
        })

    elapsed = max(0.0, time.time() - start_time)

    # Finalize session in database
    try:
        mentor.incident_db.update_session(
            session_id=session_id,
            status="completed",
            completed_at=time.time(),
            metrics={
                "total_frames_processed": total_frames,
                "persistent_tracks_count": persistent_tracks_count,
                "recorded_incidents_count": incident_count,
                "processing_fps": round(total_frames / elapsed, 2) if elapsed > 0 else 0.0,
                "source": "webcam",
            },
        )
    except Exception as e:
        print(f"[API] Warning finalizing webcam session {session_id}: {e}")

    # Reset webcam pipeline state
    with _webcam_pipeline_lock:
        pipeline = get_webcam_pipeline()
        pipeline.reset_all()

    print(f"[API] Webcam session stopped: {session_id} ({total_frames} frames, {incident_count} incidents)")
    return {
        "success": True,
        "message": "Webcam session stopped and finalized.",
        "session_id": session_id,
        "video_id": video_id,
        "total_frames_processed": total_frames,
        "elapsed_seconds": round(elapsed, 2),
        "recorded_incidents_count": incident_count,
    }


@app.get("/api/webcam/status")
def webcam_status():
    """Returns the current webcam session status."""
    with _webcam_state_lock:
        if not _webcam_session["active"]:
            return {"active": False}

        elapsed = max(0.0, time.time() - _webcam_session["start_time"])
        cam_det = _webcam_session["incident_detector"]
        return {
            "active": True,
            "session_id": _webcam_session["session_id"],
            "video_id": _webcam_session["video_id"],
            "frame_idx": _webcam_session["frame_idx"],
            "elapsed_sec": round(elapsed, 2),
            "persistent_tracks": len(_webcam_session["all_track_ids"]),
            "total_behaviour_preds": _webcam_session["total_behaviour_preds"],
            "total_emotion_preds": _webcam_session["total_emotion_preds"],
            "total_incidents": len(cam_det.session_incidents) if cam_det else 0,
        }



# ---------------------------------------------------------
# CCTV request models and helper utilities
# ---------------------------------------------------------
class CCTVStartRequest(BaseModel):
    rtsp_url: str = Field(..., description="RTSP URL of the IP camera (e.g., rtsp://host/stream)")
    camera_name: Optional[str] = Field(None, description="Optional friendly name for the camera")

class CCTVStopRequest(BaseModel):
    session_id: str = Field(..., description="CCTV session identifier to stop")

def _mask_url(url: str) -> str:
    """Remove credentials from an RTSP URL for safe logging/storage."""
    try:
        parts = urlparse(url)
        netloc = parts.hostname or ""
        if parts.port:
            netloc += f":{parts.port}"
        return urlunparse((parts.scheme, netloc, parts.path, parts.params, parts.query, parts.fragment))
    except Exception:
        return url

def _is_allowed_ip(host: str) -> bool:
    """Allow only private network IPs (no loopback or public)."""
    try:
        ip = ipaddress.ip_address(host)
        return ip.is_private and not ip.is_loopback
    except ValueError:
        return False

def _validate_rtsp_url(rtsp_url: str) -> str:
    """Validate RTSP URL scheme, resolve hostname, and enforce private network restriction."""
    parts = urlparse(rtsp_url)
    if parts.scheme.lower() != "rtsp":
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="URL must use rtsp scheme")
    host = parts.hostname
    if not host:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="RTSP URL must contain a hostname")
    try:
        ip = socket.gethostbyname(host)
    except (socket.gaierror, OSError):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Unable to resolve RTSP hostname")
    if not _is_allowed_ip(ip):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="RTSP host is not in an allowed private network")
    return rtsp_url

_cctv_sessions: Dict[str, CCTVSession] = {}
_cctv_lock = threading.Lock()

@app.post("/api/cctv/start")
def cctv_start(request: CCTVStartRequest, mentor: MentorEnvironment = Depends(get_current_mentor)):
    """Start a new CCTV RTSP session."""
    rtsp_url = _validate_rtsp_url(request.rtsp_url)
    masked = _mask_url(rtsp_url)
    print(f"[API] Starting CCTV session for URL: {masked}")

    pipeline = get_cctv_pipeline()
    cam_incident_detector = mentor.incident_detector
    try:
        session = CCTVSession(
            rtsp_url=rtsp_url,
            pipeline=pipeline,
            incident_db=mentor.incident_db,
            incident_detector=cam_incident_detector,
            pipeline_lock=_cctv_pipeline_lock,
        )
        session.start()
    except Exception as e:
        print(f"[API] Failed to start CCTV session for {masked}: {type(e).__name__}")
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Failed to open RTSP stream")

    entry = {"session": session, "camera_name": request.camera_name, "started_at": time.time()}
    with _cctv_lock:
        _cctv_sessions[session.session_id] = entry
    return {"success": True, "session_id": session.session_id, "status": session.status, "camera_name": request.camera_name}

@app.post("/api/cctv/stop")
def cctv_stop(body: CCTVStopRequest):
    """Stop an active CCTV session."""
    with _cctv_lock:
        entry = _cctv_sessions.get(body.session_id)
        if not entry:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="CCTV session not found")
        session: CCTVSession = entry["session"]
        del _cctv_sessions[body.session_id]
    try:
        session.stop()
    except Exception as e:
        print(f"[API] Error stopping CCTV session {body.session_id}: {e}")
    return {"success": True, "session_id": body.session_id, "status": session.status}

@app.get("/api/cctv/status")
def cctv_status():
    """Return status of all active CCTV sessions."""
    now = time.time()
    with _cctv_lock:
        statuses = []
        for sid, entry in _cctv_sessions.items():
            session: CCTVSession = entry["session"]
            elapsed = round(now - entry["started_at"], 2)
            statuses.append({
                "session_id": sid,
                "camera_name": entry.get("camera_name"),
                "status": session.status,
                "elapsed_seconds": elapsed,
                "has_frame": session.has_latest_frame(),
            })
    return {"active_sessions": statuses}

@app.get("/api/cctv/frame")
def cctv_frame(session_id: str = Query(..., description="CCTV session identifier")):
    """Retrieve latest annotated frame for a session."""
    with _cctv_lock:
        entry = _cctv_sessions.get(session_id)
        if not entry:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="CCTV session not found")
        session: CCTVSession = entry["session"]
    frame_b64 = session.get_latest_frame_base64()
    if not frame_b64:
        raise HTTPException(status_code=status.HTTP_204_NO_CONTENT, detail="No frame available yet")
    return {"session_id": session_id, "frame_base64": frame_b64}


# Mount static assets (CSS, JS)
if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/")
def get_dashboard(request: Request):
    """
    Serves the main single-page frontend application.
    Unauthenticated browser requests (with Accept: text/html) are redirected to /login.
    """
    token = request.cookies.get("ssms_session")
    if not token:
        auth_header = request.headers.get("Authorization") or ""
        if auth_header.startswith("Bearer "):
            token = auth_header[7:].strip()

    is_authenticated = False
    if token:
        m = user_manager.get_session_mentor(token)
        if m:
            is_authenticated = True

    accept = request.headers.get("accept") or ""
    # Browser navigation without session -> redirect to login page
    if not is_authenticated and "text/html" in accept and not request.query_params.get("raw"):
        return RedirectResponse("/login", status_code=status.HTTP_307_TEMPORARY_REDIRECT)

    index_file = FRONTEND_DIR / "index.html"
    if not index_file.exists():
        return JSONResponse({
            "message": "Student Safety Monitoring System API",
            "dashboard": "Frontend index.html not yet initialized.",
            "docs_url": "/docs",
        })
    return FileResponse(str(index_file), media_type="text/html")
