'''cctv_service.py
Implements server‑side handling of IP CCTV (RTSP) streams.
Provides a `CCTVSession` class that manages a single active RTSP capture,
feeds frames into the existing `VideoBehaviourPipeline`, persists incidents
via `IncidentDatabase`, and makes the latest annotated frame available for
the frontend.
''' 

from contextlib import nullcontext
import threading
import time
import uuid
import base64
import cv2
import numpy as np
from typing import Optional, Dict, Any

from backend.app.services.video_behaviour_pipeline import VideoBehaviourPipeline
from backend.app.services.incident_service import IncidentDatabase, IncidentDetector, EVIDENCE_DIR

class CCTVSession:
    """Manages a live RTSP stream and analysis lifecycle.

    Attributes
    ----------
    session_id: str
        Unique identifier for the analysis session (stored in DB).
    rtsp_url: str
        The original RTSP URL (credentials stripped when logged).
    cap: cv2.VideoCapture
        OpenCV capture object for the stream.
    pipeline: VideoBehaviourPipeline
        Shared pipeline instance (singleton from get_pipeline()).
    incident_detector: IncidentDetector
        Detector instance that writes incidents/evidence.
    thread: threading.Thread
        Background thread reading frames and processing them.
    running: bool
        Flag controlling the read loop.
    latest_frame_bytes: bytes
        JPEG‑encoded annotated frame for quick polling.
    status: str
        One of "idle", "running", "error".
    """

    def __init__(
        self,
        rtsp_url: str,
        pipeline: VideoBehaviourPipeline,
        incident_db: IncidentDatabase,
        incident_detector: IncidentDetector,
        pipeline_lock: Optional[threading.Lock] = None,
    ):
        self.session_id = f"cctv_{uuid.uuid4().hex[:12]}"
        self.rtsp_url = rtsp_url
        self.pipeline = pipeline
        self.incident_db = incident_db
        self.incident_detector = incident_detector
        self._pipeline_lock = pipeline_lock
        self._frame_lock = threading.Lock()
        self.cap: Optional[cv2.VideoCapture] = None
        self.thread: Optional[threading.Thread] = None
        self.running = False
        self._stopped_by_user = False
        self.latest_frame_bytes = b""
        self.status = "idle"
        if self.incident_detector is not None:
            self.incident_detector.reset_session(session_id=self.session_id)
        self._create_db_session()

    # ---------------------------------------------------------------------
    # Database helpers
    # ---------------------------------------------------------------------
    def _create_db_session(self) -> None:
        """Create an entry in `analysis_sessions` for this CCTV stream.
        The source type is stored as ``ip_cctv`` and the original URL (masked).
        """
        masked_url = self._mask_url(self.rtsp_url)
        meta = {
            "source": "ip_cctv",
            "rtsp_url": masked_url,
            "started_at": time.time(),
        }
        self.incident_db.create_session(
            session_id=self.session_id,
            video_id=f"cctv_{self.session_id}",
            source_filename=masked_url,
            total_frames=0,
            fps=25.0,
            status="running",
            meta=meta,
        )

    @staticmethod
    def _mask_url(url: str) -> str:
        """Remove credentials from an RTSP URL for safe logging/DB storage.
        Example: ``rtsp://user:pass@host/stream`` -> ``rtsp://host/stream``
        """
        try:
            from urllib.parse import urlparse, urlunparse
            parts = urlparse(url)
            netloc = parts.hostname or ""
            if parts.port:
                netloc += f"{':' + str(parts.port)}"
            masked = parts._replace(netloc=netloc)
            return urlunparse(masked)
        except Exception:
            return url  # fallback – should rarely happen

    # ---------------------------------------------------------------------
    # Lifecycle management
    # ---------------------------------------------------------------------
    def start(self) -> None:
        """Open the RTSP stream and launch the processing thread.
        Raises ``RuntimeError`` on failure so the API can return a 400/500.
        """
        if self.running:
            raise RuntimeError("CCTV session already running")
        # Use FFMPEG backend for reliable RTSP handling.
        self.cap = cv2.VideoCapture(self.rtsp_url, cv2.CAP_FFMPEG)
        if not self.cap.isOpened():
            try:
                self.cap.release()
            except Exception:
                pass
            self.cap = None
            self.status = "error"
            try:
                self.incident_db.update_session(self.session_id, status="error", completed_at=time.time())
            except Exception:
                pass
            raise RuntimeError(f"Unable to open RTSP stream: {self._mask_url(self.rtsp_url)}")
        self._stopped_by_user = False
        self.running = True
        self.status = "running"
        self.thread = threading.Thread(target=self._read_loop, daemon=True, name=f"CCTV-{self.session_id}")
        self.thread.start()

    def _read_loop(self) -> None:
        """Continuously read frames, process them and store the latest JPEG.
        The loop terminates when ``self.running`` becomes ``False`` or on
        unrecoverable capture errors.
        """
        retry_count = 0
        max_retries = 3
        frame_idx = 0
        start_time = time.time()
        stream_error = False
        while self.running:
            if not self.cap:
                break
            ret, frame = self.cap.read()
            if not ret or frame is None or getattr(frame, "size", 0) == 0:
                retry_count += 1
                if retry_count > max_retries:
                    stream_error = True
                    self.status = "error"
                    self.running = False
                    break
                # brief back‑off before retrying
                time.sleep(0.5 * retry_count)
                continue
            retry_count = 0  # reset on success
            frame_idx += 1
            # Process the frame – the pipeline returns (annotated_frame, integrated_records, raw_faces).
            try:
                lock_ctx = self._pipeline_lock if self._pipeline_lock is not None else nullcontext()
                with lock_ctx:
                    pipeline_out = self.pipeline.process_frame(frame, frame_idx=frame_idx, fps=25.0)
                if isinstance(pipeline_out, tuple):
                    annotated = pipeline_out[0]
                    records = pipeline_out[1] if len(pipeline_out) > 1 else []
                else:
                    annotated = pipeline_out
                    records = []

                # Incident detection (behaviour & emotion rules)
                if self.incident_detector:
                    self.incident_detector.process_frame(
                        frame_idx=frame_idx,
                        timestamp_sec=round(time.time() - start_time, 3),
                        annotated_frame=annotated,
                        integrated_records=records,
                        video_id=f"cctv_{self.session_id}",
                        source_filename=self._mask_url(self.rtsp_url),
                    )
                # Encode to JPEG for frontend consumption.
                if annotated is not None and isinstance(annotated, np.ndarray):
                    success, jpeg = cv2.imencode('.jpg', annotated)
                    if success:
                        with self._frame_lock:
                            self.latest_frame_bytes = jpeg.tobytes()
            except Exception as exc:
                # Log and continue – a single frame failure should not kill the session.
                print(f"[CCTV {self.session_id}] frame processing error: {exc}")
                continue
        # Cleanup on exit, preserving error status when stream drops unexpectedly
        self._cleanup(preserve_error=stream_error and not self._stopped_by_user)
        if stream_error and not self._stopped_by_user:
            try:
                self.incident_db.update_session(self.session_id, status="error", completed_at=time.time())
            except Exception:
                pass

    def stop(self) -> None:
        """Signal the read loop to exit and wait for the thread to finish."""
        self._stopped_by_user = True
        self.running = False
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=5)
        self.status = "idle"
        # Update DB session with stop time and any metrics we gathered.
        self.incident_db.update_session(self.session_id, status="stopped", completed_at=time.time())

    def _cleanup(self, preserve_error: bool = False) -> None:
        if self.cap:
            try:
                self.cap.release()
            except Exception:
                pass
            self.cap = None
        with self._frame_lock:
            self.latest_frame_bytes = b""
        self.running = False
        if not preserve_error:
            self.status = "idle"

    # ---------------------------------------------------------------------
    # Helper API
    # ---------------------------------------------------------------------
    def has_latest_frame(self) -> bool:
        """Thread-safe check for whether an annotated frame is currently buffered."""
        with self._frame_lock:
            return bool(self.latest_frame_bytes)

    def get_latest_frame_base64(self) -> str:
        """Return the most recent annotated frame as a base64‑encoded JPEG.
        If no frame is available, returns an empty string.
        """
        with self._frame_lock:
            frame_bytes = self.latest_frame_bytes
        if not frame_bytes:
            return ""
        return base64.b64encode(frame_bytes).decode('utf-8')
