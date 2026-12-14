"""
Incident Management & Review Service (Stage 9C + Multi-Session Refactoring)
---------------------------------------------------------------------------
Provides SQLite-backed persistence, automated incident detection with per-track
persistence and cooldown deduplication, session management, evidence screenshot capture,
and reviewer audit logging.

Design Constraints & Ethics:
- Triggers ONLY from actual body behaviour predictions reporting HIGH risk (Fight / Fall).
- Never triggers from facial emotion alone.
- Facial emotion is kept strictly separate as contextual telemetry.
- Temporary tracking IDs are explicitly flagged as ephemeral tracker tokens,
  never associated with real-world identity.
- No automated facial recognition or face embedding matching. Person-track linking
  requires explicit authorized human audit review.
- No fake predictions, fabricated incidents, or placeholder screenshots.
- Zero external database dependencies (uses standard library sqlite3).
"""

from __future__ import annotations

import os
import sys
import time
import uuid
import json
import sqlite3
import threading
from collections import OrderedDict
from contextlib import contextmanager
from pathlib import Path, PurePosixPath
from typing import Dict, List, Optional, Any, Tuple, Union
import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError

_SERVICE_ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(_SERVICE_ROOT) not in sys.path:
    sys.path.insert(0, str(_SERVICE_ROOT))

from backend.app.config import (
    PROJECT_ROOT as ROOT_DIR,
    STORAGE_DIR,
    EVIDENCE_DIR,
    DB_PATH,
    ensure_storage_directories,
    resolve_storage_asset,
)

# Ensure local installation storage directories exist
ensure_storage_directories()


def _resolve_db_path(db_path: Optional[Union[str, Path]]) -> Union[Path, str]:
    """Resolves database path anchored to installation root rather than CWD."""
    if db_path is None:
        return DB_PATH.resolve()
    if str(db_path) == ":memory:":
        return ":memory:"
    candidate = Path(db_path)
    if not candidate.is_absolute():
        candidate = ROOT_DIR / candidate
    return candidate.resolve()


ALLOWED_EVIDENCE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
_EVIDENCE_CACHE_MAX = 2048
_evidence_validation_cache: OrderedDict[Tuple[str, int, int], Tuple[bool, str]] = OrderedDict()
_evidence_cache_lock = threading.Lock()


def resolve_approved_evidence_path(
    raw_path: Optional[str],
    approved_evidence_dir: Optional[Path] = None,
) -> Tuple[Optional[Path], str]:
    """
    Safely resolves an evidence path strictly within the approved evidence storage
    directory, blocking null bytes, path traversal ('..'), symlinks escaping the root,
    and references to non-evidence directories.
    """
    if not raw_path or not isinstance(raw_path, str):
        return None, "Evidence path is missing."
    if "\x00" in raw_path:
        return None, "Evidence path contains invalid null bytes."

    normalized = raw_path.strip().replace("\\", "/")
    if not normalized:
        return None, "Evidence path is empty."
    if ".." in PurePosixPath(normalized).parts:
        return None, "Path traversal segments are not permitted in evidence paths."

    default_ev_dir = EVIDENCE_DIR.resolve()
    approved_root = approved_evidence_dir.resolve() if approved_evidence_dir is not None else default_ev_dir

    candidate_input = normalized.lstrip("./") if normalized.startswith("./") else normalized
    p = Path(candidate_input)

    try:
        if p.is_absolute():
            candidate = p.resolve()
        elif approved_root == default_ev_dir:
            candidate = resolve_storage_asset(candidate_input)
        else:
            if candidate_input.startswith("storage/evidence/"):
                subpath = candidate_input[len("storage/evidence/"):]
                candidate = (approved_root / subpath).resolve()
            elif candidate_input.startswith("storage/"):
                subpath = candidate_input[len("storage/"):]
                base = STORAGE_DIR.resolve() if approved_root.is_relative_to(STORAGE_DIR.resolve()) else approved_root.parent
                candidate = (base / subpath).resolve()
            else:
                candidate = (ROOT_DIR / candidate_input).resolve()
    except (OSError, ValueError):
        return None, "Evidence path could not be resolved."

    if candidate == approved_root or not candidate.is_relative_to(approved_root):
        return None, "Evidence path resolves outside the approved evidence storage directory."

    return candidate, ""


def validate_evidence_file(
    raw_path: Optional[str],
    approved_evidence_dir: Optional[Path] = None,
    *,
    fresh: bool = False,
) -> Tuple[bool, Optional[Path], str]:
    """
    Validates that an evidence reference points to a real, accessible, non-empty,
    decodable image strictly inside the approved evidence directory.
    Uses stat-keyed validation memoization (path, mtime_ns, size) without storing
    decoded image buffers in memory.
    """
    resolved, err = resolve_approved_evidence_path(raw_path, approved_evidence_dir=approved_evidence_dir)
    if resolved is None:
        return False, None, err

    if resolved.suffix.lower() not in ALLOWED_EVIDENCE_EXTENSIONS:
        return False, None, f"Unsupported evidence file extension '{resolved.suffix}'."

    try:
        if not resolved.exists() or not resolved.is_file():
            return False, None, "Evidence image file does not exist on disk."
        st = resolved.stat()
    except OSError:
        return False, None, "Evidence image file is inaccessible on disk."

    if st.st_size <= 0:
        return False, None, "Evidence image file is empty (0 bytes)."

    cache_key = (str(resolved), st.st_mtime_ns, st.st_size)
    if not fresh:
        with _evidence_cache_lock:
            cached = _evidence_validation_cache.get(cache_key)
            if cached is not None:
                _evidence_validation_cache.move_to_end(cache_key)
                is_ok, reason = cached
                if is_ok and not os.access(resolved, os.R_OK):
                    return False, None, "Evidence image file is not readable."
                return (True, resolved, "") if is_ok else (False, None, reason)

    reason = ""
    is_valid = False
    try:
        with open(resolved, "rb") as fh:
            with Image.open(fh) as img:
                img.verify()
        with open(resolved, "rb") as fh:
            with Image.open(fh) as img:
                w, h = img.size
                if w <= 0 or h <= 0:
                    raise ValueError("Image dimensions must be positive.")
                img.load()
        is_valid = True
    except PermissionError:
        reason = "Evidence image file is not readable due to file permissions."
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        reason = f"Evidence image file is corrupted or unreadable: {exc}"
    except Exception as exc:
        reason = f"Evidence image validation failed: {exc}"

    with _evidence_cache_lock:
        _evidence_validation_cache[cache_key] = (is_valid, reason)
        _evidence_validation_cache.move_to_end(cache_key)
        while len(_evidence_validation_cache) > _EVIDENCE_CACHE_MAX:
            _evidence_validation_cache.popitem(last=False)

    return (True, resolved, "") if is_valid else (False, None, reason)


class IncidentDatabase:
    """Manages SQLite storage for sessions, tracks, incidents, evidence, and audit logs."""

    def __init__(
        self,
        db_path: Optional[Union[str, Path]] = None,
        evidence_dir: Optional[Union[str, Path]] = None,
    ):
        self.db_path = _resolve_db_path(db_path)
        self.evidence_dir: Optional[Path] = Path(evidence_dir).resolve() if evidence_dir is not None else None
        self._init_db()

    def get_approved_evidence_dir(self) -> Path:
        """Returns the approved evidence directory for path containment checks."""
        if self.evidence_dir is not None:
            return self.evidence_dir
        if self.db_path != DB_PATH.resolve() and (self.db_path.parent / "test_evidence").is_dir():
            return (self.db_path.parent / "test_evidence").resolve()
        return EVIDENCE_DIR.resolve()

    @contextmanager
    def _get_connection(self):
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout = 30000;")
        try:
            conn.execute("PRAGMA journal_mode = WAL;")
            conn.execute("PRAGMA synchronous = NORMAL;")
        except Exception:
            pass
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_db(self) -> None:
        """Initializes database schema with safe migrations for existing tables."""
        is_memory = self.db_path == ":memory:"
        db_existed = (
            not is_memory
            and Path(self.db_path).exists()
            and Path(self.db_path).stat().st_size > 0
        )
        if not is_memory:
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        with self._get_connection() as conn:
            cursor = conn.cursor()

            # 1. Analysis Sessions Table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS analysis_sessions (
                    id TEXT PRIMARY KEY,
                    video_id TEXT NOT NULL,
                    source_filename TEXT NOT NULL,
                    total_frames INTEGER NOT NULL,
                    fps REAL NOT NULL,
                    status TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    completed_at REAL,
                    metrics_json TEXT
                );
            """)
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_sessions_video_id ON analysis_sessions(video_id);")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_sessions_created_at ON analysis_sessions(created_at);")

            # 2. Tracks Table (Aggregated track metrics per session)
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS tracks (
                    id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    track_id INTEGER NOT NULL,
                    is_persistent INTEGER NOT NULL DEFAULT 1,
                    first_frame INTEGER NOT NULL,
                    last_frame INTEGER NOT NULL,
                    total_frames INTEGER NOT NULL,
                    primary_behaviour TEXT,
                    primary_emotion TEXT,
                    highest_conf REAL,
                    highest_risk TEXT,
                    metadata_json TEXT,
                    FOREIGN KEY(session_id) REFERENCES analysis_sessions(id)
                );
            """)
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_tracks_session_id ON tracks(session_id);")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_tracks_track_id ON tracks(track_id);")

            # 3. Incidents Table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS incidents (
                    id TEXT PRIMARY KEY,
                    video_id TEXT NOT NULL,
                    source_filename TEXT NOT NULL,
                    track_id INTEGER,
                    behaviour_label TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    risk_level TEXT NOT NULL,
                    start_frame INTEGER NOT NULL,
                    end_frame INTEGER NOT NULL,
                    event_time_sec REAL NOT NULL,
                    evidence_image_path TEXT,
                    associated_emotion TEXT,
                    emotion_confidence REAL,
                    review_status TEXT NOT NULL DEFAULT 'pending',
                    reviewer_notes TEXT DEFAULT '',
                    reviewed_at REAL,
                    reviewed_by TEXT,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    dedup_signature TEXT,
                    session_id TEXT
                );
            """)

            # Safe Schema Migration: Ensure session_id column exists on existing incidents table
            cursor.execute("PRAGMA table_info(incidents);")
            columns = [row["name"] for row in cursor.fetchall()]
            if "session_id" not in columns:
                cursor.execute("ALTER TABLE incidents ADD COLUMN session_id TEXT;")

            cursor.execute("CREATE INDEX IF NOT EXISTS idx_incidents_video_id ON incidents(video_id);")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_incidents_session_id ON incidents(session_id);")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_incidents_review_status ON incidents(review_status);")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_incidents_behaviour ON incidents(behaviour_label);")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_incidents_created_at ON incidents(created_at);")

            # 4. Evidence Table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS evidence (
                    id TEXT PRIMARY KEY,
                    incident_id TEXT NOT NULL,
                    session_id TEXT,
                    frame_idx INTEGER NOT NULL,
                    timestamp_sec REAL NOT NULL,
                    file_path TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    FOREIGN KEY(incident_id) REFERENCES incidents(id)
                );
            """)
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_evidence_incident_id ON evidence(incident_id);")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_evidence_session_id ON evidence(session_id);")

            # 5. Verified Person Registry Table (Manual authorized records; NO automated facial recognition)
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS verified_persons (
                    id TEXT PRIMARY KEY,
                    official_id TEXT UNIQUE NOT NULL,
                    full_name TEXT NOT NULL,
                    role TEXT NOT NULL DEFAULT 'student',
                    profile_photo_path TEXT,
                    notes TEXT DEFAULT '',
                    created_at REAL NOT NULL
                );
            """)
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_verified_persons_official_id ON verified_persons(official_id);")

            # 6. Person Track Associations Table (Explicit manual linkage by authorized staff)
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS person_track_associations (
                    id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    track_id INTEGER NOT NULL,
                    person_id TEXT NOT NULL,
                    linked_by TEXT NOT NULL,
                    linked_at REAL NOT NULL,
                    notes TEXT DEFAULT '',
                    FOREIGN KEY(person_id) REFERENCES verified_persons(id)
                );
            """)
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_associations_session_track ON person_track_associations(session_id, track_id);")

            # 7. Safe Migration of Legacy Incidents: Link rows with NULL session_id to synthetic legacy sessions
            cursor.execute("SELECT DISTINCT video_id, source_filename FROM incidents WHERE session_id IS NULL OR session_id = '';")
            legacy_videos = cursor.fetchall()
            for leg in legacy_videos:
                vid = leg["video_id"]
                s_name = leg["source_filename"]
                leg_session_id = f"ses_legacy_{vid[:8]}"

                cursor.execute("SELECT MIN(created_at), MAX(created_at) FROM incidents WHERE video_id = ?;", (vid,))
                times = cursor.fetchone()
                t_created = times[0] if times and times[0] else time.time()
                t_completed = times[1] if times and times[1] else t_created

                cursor.execute("""
                    INSERT OR IGNORE INTO analysis_sessions (
                        id, video_id, source_filename, total_frames, fps, status, created_at, completed_at, metrics_json
                    ) VALUES (?, ?, ?, ?, ?, 'completed', ?, ?, '{}');
                """, (leg_session_id, vid, s_name, 0, 25.0, t_created, t_completed))

                cursor.execute("""
                    UPDATE incidents SET session_id = ? WHERE video_id = ? AND (session_id IS NULL OR session_id = '');
                """, (leg_session_id, vid))

            # 8. Safe Migration of Legacy Evidence: Populate evidence table for existing incidents with images
            cursor.execute("""
                SELECT id, session_id, start_frame, event_time_sec, evidence_image_path, created_at
                FROM incidents
                WHERE evidence_image_path IS NOT NULL AND evidence_image_path != '';
            """)
            for row in cursor.fetchall():
                ev_id = f"ev_{row['id']}"
                cursor.execute("""
                    INSERT OR IGNORE INTO evidence (
                        id, incident_id, session_id, frame_idx, timestamp_sec, file_path, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?);
                """, (
                    ev_id,
                    row["id"],
                    row["session_id"] or "",
                    row["start_frame"],
                    row["event_time_sec"],
                    row["evidence_image_path"],
                    row["created_at"],
                ))

            conn.commit()

            cursor.execute("SELECT COUNT(*) FROM incidents;")
            inc_count = cursor.fetchone()[0]
            cursor.execute("SELECT COUNT(*) FROM analysis_sessions;")
            sess_count = cursor.fetchone()[0]
            if not db_existed:
                print(f"[IncidentDB] Initialized fresh empty local database at: {self.db_path}")
            else:
                print(
                    f"[IncidentDB] Opened existing local database at: {self.db_path} "
                    f"({inc_count} incidents, {sess_count} sessions)"
                )

    # -------------------------------------------------------------------------
    # Analysis Sessions
    # -------------------------------------------------------------------------

    def create_session(self, session_data: Optional[Dict[str, Any]] = None, **kwargs) -> str:
        """Creates a new analysis session record."""
        data = dict(session_data) if isinstance(session_data, dict) else {}
        data.update(kwargs)

        session_id = data.get("session_id") or data.get("id") or f"ses_{uuid.uuid4().hex[:10]}"
        now = time.time()
        meta = data.get("meta") or {}
        metrics = data.get("metrics_json") or meta
        if isinstance(metrics, dict):
            metrics_str = json.dumps(metrics)
        else:
            metrics_str = metrics or "{}"

        video_id = data.get("video_id") or meta.get("rtsp_url") or f"cctv_{session_id}"
        source_filename = data.get("source_filename") or meta.get("rtsp_url") or "IP CCTV Stream"

        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT OR REPLACE INTO analysis_sessions (
                    id, video_id, source_filename, total_frames, fps, status, created_at, completed_at, metrics_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
            """, (
                session_id,
                video_id,
                source_filename,
                int(data.get("total_frames", 0)),
                float(data.get("fps", 25.0)),
                data.get("status", "processing"),
                float(data.get("created_at", now)),
                data.get("completed_at"),
                metrics_str,
            ))
            conn.commit()
        return session_id

    def update_session(
        self,
        session_id: str,
        status: Any = "completed",
        completed_at: Optional[float] = None,
        metrics: Optional[Dict[str, Any]] = None,
        **kwargs,
    ) -> bool:
        """Updates session status, completion timestamp, and summary metrics."""
        # Gracefully handle dict passed as second positional argument
        if isinstance(status, dict):
            update_dict = status
            status = update_dict.get("status", "stopped")
            completed_at = update_dict.get("completed_at") or update_dict.get("stopped_at") or time.time()
            metrics = update_dict.get("metrics") or update_dict.get("metrics_json") or metrics

        metrics_str = json.dumps(metrics) if isinstance(metrics, dict) else metrics
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                UPDATE analysis_sessions
                SET status = COALESCE(?, status),
                    completed_at = COALESCE(?, completed_at),
                    metrics_json = COALESCE(?, metrics_json)
                WHERE id = ?;
            """, (status, completed_at, metrics_str, session_id))
            conn.commit()
            return cursor.rowcount > 0

    def get_session(self, session_id: str) -> Optional[Dict[str, Any]]:
        """Retrieves a single session with parsed metrics."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM analysis_sessions WHERE id = ?;", (session_id,))
            row = cursor.fetchone()
            if not row:
                return None
            res = dict(row)
            try:
                res["metrics"] = json.loads(res.get("metrics_json") or "{}")
            except Exception:
                res["metrics"] = {}
            return res

    def get_session_meta(self, session_id: str) -> Optional[Dict[str, Any]]:
        """Retrieves parsed session metrics/meta dict for a session."""
        sess = self.get_session(session_id)
        return sess.get("metrics") if sess else None

    def list_sessions(self, video_id: Optional[str] = None, limit: int = 50) -> List[Dict[str, Any]]:
        """Lists analysis sessions, optionally filtered by video_id."""
        query = "SELECT * FROM analysis_sessions"
        params: List[Any] = []
        if video_id:
            query += " WHERE video_id = ?"
            params.append(video_id)
        query += " ORDER BY created_at DESC LIMIT ?;"
        params.append(limit)

        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(query, params)
            rows = []
            for r in cursor.fetchall():
                d = dict(r)
                try:
                    d["metrics"] = json.loads(d.get("metrics_json") or "{}")
                except Exception:
                    d["metrics"] = {}
                rows.append(d)
            return rows

    # -------------------------------------------------------------------------
    # Tracks (Session-Scoped Telemetry Aggregation)
    # -------------------------------------------------------------------------

    def insert_track(self, track_data: Dict[str, Any]) -> str:
        """Inserts or replaces an aggregated track summary for a session."""
        track_pk = track_data.get("id") or f"trk_{track_data['session_id']}_{track_data['track_id']}"
        meta = track_data.get("metadata_json")
        if isinstance(meta, dict):
            meta_str = json.dumps(meta)
        else:
            meta_str = meta or "{}"

        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT OR REPLACE INTO tracks (
                    id, session_id, track_id, is_persistent, first_frame, last_frame,
                    total_frames, primary_behaviour, primary_emotion, highest_conf,
                    highest_risk, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
            """, (
                track_pk,
                track_data["session_id"],
                int(track_data["track_id"]),
                1 if track_data.get("is_persistent", True) else 0,
                int(track_data["first_frame"]),
                int(track_data["last_frame"]),
                int(track_data["total_frames"]),
                track_data.get("primary_behaviour", "Unavailable"),
                track_data.get("primary_emotion", "Unavailable"),
                float(track_data.get("highest_conf", 0.0)),
                track_data.get("highest_risk", "—"),
                meta_str,
            ))
            conn.commit()
        return track_pk

    def list_tracks(self, session_id: str) -> List[Dict[str, Any]]:
        """Lists aggregated tracks belonging to an analysis session."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM tracks WHERE session_id = ? ORDER BY track_id ASC;", (session_id,))
            rows = []
            for r in cursor.fetchall():
                d = dict(r)
                try:
                    d["metadata"] = json.loads(d.get("metadata_json") or "{}")
                except Exception:
                    d["metadata"] = {}
                rows.append(d)
            return rows

    # -------------------------------------------------------------------------
    # Evidence
    # -------------------------------------------------------------------------

    def insert_evidence(self, ev_data: Dict[str, Any]) -> str:
        """Inserts a screenshot evidence record linked to an incident."""
        ev_id = ev_data.get("id") or f"ev_{uuid.uuid4().hex[:10]}"
        now = time.time()
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT OR REPLACE INTO evidence (
                    id, incident_id, session_id, frame_idx, timestamp_sec, file_path, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?);
            """, (
                ev_id,
                ev_data["incident_id"],
                ev_data.get("session_id"),
                int(ev_data["frame_idx"]),
                float(ev_data["timestamp_sec"]),
                ev_data["file_path"],
                float(ev_data.get("created_at", now)),
            ))
            conn.commit()
        return ev_id

    def list_evidence(
        self,
        incident_id: Optional[str] = None,
        session_id: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """Retrieves evidence files for a specific incident or session."""
        query = "SELECT * FROM evidence WHERE 1=1"
        params: List[Any] = []
        if incident_id:
            query += " AND incident_id = ?"
            params.append(incident_id)
        if session_id:
            query += " AND session_id = ?"
            params.append(session_id)
        query += " ORDER BY frame_idx ASC;"

        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(query, params)
            return [dict(r) for r in cursor.fetchall()]

    # -------------------------------------------------------------------------
    # Incidents
    # -------------------------------------------------------------------------

    def insert_incident(
        self,
        incident: Dict[str, Any],
        *,
        require_valid_evidence: bool = True,
    ) -> str:
        """
        Inserts or replaces an incident record and synchronizes evidence.
        When require_valid_evidence=True (default for all runtime flows), rejects any
        incident lacking a real, accessible, non-empty, decodable evidence image on disk.
        """
        now = time.time()
        inc_id = incident.get("id") or f"inc_{uuid.uuid4().hex[:10]}"
        sess_id = incident.get("session_id")
        img_path = incident.get("evidence_image_path")

        if require_valid_evidence:
            is_ok, _, reason = validate_evidence_file(
                img_path,
                approved_evidence_dir=self.get_approved_evidence_dir(),
                fresh=True,
            )
            if not is_ok:
                raise ValueError(
                    f"Incident '{inc_id}' cannot be stored without valid, accessible evidence ({reason})."
                )

        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT OR REPLACE INTO incidents (
                    id, video_id, source_filename, track_id, behaviour_label,
                    confidence, risk_level, start_frame, end_frame, event_time_sec,
                    evidence_image_path, associated_emotion, emotion_confidence,
                    review_status, reviewer_notes, reviewed_at, reviewed_by,
                    created_at, updated_at, dedup_signature, session_id
                ) VALUES (
                    ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?,
                    ?, ?, ?,
                    ?, ?, ?, ?,
                    ?, ?, ?, ?
                );
            """, (
                inc_id,
                incident["video_id"],
                incident["source_filename"],
                incident.get("track_id"),
                incident["behaviour_label"],
                float(incident["confidence"]),
                incident.get("risk_level", "High"),
                int(incident["start_frame"]),
                int(incident["end_frame"]),
                float(incident["event_time_sec"]),
                incident.get("evidence_image_path"),
                incident.get("associated_emotion"),
                float(incident.get("emotion_confidence", 0.0)) if incident.get("emotion_confidence") is not None else 0.0,
                incident.get("review_status", "pending"),
                incident.get("reviewer_notes", ""),
                incident.get("reviewed_at"),
                incident.get("reviewed_by"),
                now,
                now,
                incident.get("dedup_signature", ""),
                sess_id,
            ))

            # Auto-sync evidence entry if image path provided
            img_path = incident.get("evidence_image_path")
            if img_path:
                cursor.execute("""
                    INSERT OR REPLACE INTO evidence (
                        id, incident_id, session_id, frame_idx, timestamp_sec, file_path, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?);
                """, (
                    f"ev_{inc_id}",
                    inc_id,
                    sess_id or "",
                    int(incident["start_frame"]),
                    float(incident["event_time_sec"]),
                    img_path,
                    now,
                ))

            conn.commit()
        return inc_id

    def update_incident_event_span(self, inc_id: str, end_frame: int, confidence: float) -> None:
        """Updates end frame and highest confidence for an ongoing event."""
        now = time.time()
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                UPDATE incidents
                SET end_frame = ?,
                    confidence = MAX(confidence, ?),
                    updated_at = ?
                WHERE id = ?;
            """, (int(end_frame), float(confidence), now, inc_id))
            conn.commit()

    def _fetch_evidence_rows_by_incident(
        self,
        incident_ids: List[str],
    ) -> Dict[str, List[Dict[str, Any]]]:
        """Batch-loads evidence table rows for a set of incident IDs using parameterized SQL."""
        grouped: Dict[str, List[Dict[str, Any]]] = {iid: [] for iid in incident_ids}
        if not incident_ids:
            return grouped

        unique_ids = list(dict.fromkeys(incident_ids))
        chunk_size = 400
        with self._get_connection() as conn:
            cursor = conn.cursor()
            for i in range(0, len(unique_ids), chunk_size):
                batch_ids = unique_ids[i : i + chunk_size]
                placeholders = ",".join("?" for _ in batch_ids)
                cursor.execute(
                    f"""
                    SELECT id, incident_id, session_id, frame_idx, timestamp_sec, file_path, created_at
                    FROM evidence
                    WHERE incident_id IN ({placeholders})
                    ORDER BY frame_idx ASC, created_at ASC;
                    """,
                    batch_ids,
                )
                for row in cursor.fetchall():
                    d = dict(row)
                    grouped.setdefault(d["incident_id"], []).append(d)
        return grouped

    def get_valid_evidence_for_incidents(
        self,
        incidents: List[Dict[str, Any]],
        *,
        fresh: bool = False,
    ) -> Dict[str, List[Dict[str, Any]]]:
        """
        Validates evidence references (evidence table rows + legacy evidence_image_path)
        for each incident without loading image pixels into memory.
        Returns a mapping {incident_id: [validated deduplicated evidence dicts]}.
        """
        if not incidents:
            return {}

        approved_dir = self.get_approved_evidence_dir()
        ev_map = self._fetch_evidence_rows_by_incident([inc["id"] for inc in incidents])
        validated_by_incident: Dict[str, List[Dict[str, Any]]] = {}

        for inc in incidents:
            inc_id = inc["id"]
            candidates: List[Dict[str, Any]] = []
            for row in ev_map.get(inc_id, []):
                candidates.append({
                    "evidence_id": row["id"],
                    "file_path": row.get("file_path"),
                    "frame_idx": row.get("frame_idx"),
                    "timestamp_sec": row.get("timestamp_sec"),
                    "source": "evidence_table",
                })

            legacy_path = inc.get("evidence_image_path")
            if legacy_path and isinstance(legacy_path, str) and legacy_path.strip():
                candidates.append({
                    "evidence_id": f"legacy_{inc_id}",
                    "file_path": legacy_path,
                    "frame_idx": inc.get("start_frame"),
                    "timestamp_sec": inc.get("event_time_sec"),
                    "source": "legacy_column",
                })

            valid_items: List[Dict[str, Any]] = []
            seen_resolved: set[str] = set()
            for cand in candidates:
                is_ok, resolved, _ = validate_evidence_file(
                    cand.get("file_path"),
                    approved_evidence_dir=approved_dir,
                    fresh=fresh,
                )
                if not is_ok or resolved is None:
                    continue
                norm_key = str(resolved).lower() if os.name == "nt" else str(resolved)
                if norm_key in seen_resolved:
                    continue
                seen_resolved.add(norm_key)
                valid_items.append({
                    "evidence_id": cand["evidence_id"],
                    "resolved_path": resolved,
                    "frame_idx": cand["frame_idx"],
                    "timestamp_sec": cand["timestamp_sec"],
                    "source": cand["source"],
                })

            validated_by_incident[inc_id] = valid_items

        return validated_by_incident

    def resolve_incident_evidence_file(
        self,
        incident_id: str,
        evidence_id: Optional[str] = None,
        *,
        fresh: bool = True,
    ) -> Tuple[Optional[Path], str]:
        """
        Resolves and validates an accessible evidence image on disk for an incident.
        Optionally targets a specific evidence record belonging to that incident.
        """
        inc = self.get_incident(incident_id)
        if not inc:
            return None, f"Incident '{incident_id}' not found."

        approved_dir = self.get_approved_evidence_dir()
        ev_rows = self._fetch_evidence_rows_by_incident([incident_id]).get(incident_id, [])

        if evidence_id:
            target_cand = None
            for row in ev_rows:
                if row["id"] == evidence_id:
                    target_cand = row.get("file_path")
                    break
            if target_cand is None and evidence_id == f"legacy_{incident_id}":
                target_cand = inc.get("evidence_image_path")
            if target_cand is None:
                return None, f"Evidence item '{evidence_id}' not found for incident '{incident_id}'."
            is_ok, resolved, reason = validate_evidence_file(
                target_cand,
                approved_evidence_dir=approved_dir,
                fresh=fresh,
            )
            return (resolved, "") if is_ok else (None, reason)

        valid_items = self.get_valid_evidence_for_incidents([inc], fresh=fresh).get(incident_id, [])
        if valid_items:
            return valid_items[0]["resolved_path"], ""

        # Compute specific rejection reason from available references
        raw_refs = [r.get("file_path") for r in ev_rows if r.get("file_path")]
        if inc.get("evidence_image_path"):
            raw_refs.append(inc.get("evidence_image_path"))
        if not raw_refs:
            return None, "No evidence record or screenshot exists for this incident."

        _, _, last_reason = validate_evidence_file(
            raw_refs[0],
            approved_evidence_dir=approved_dir,
            fresh=fresh,
        )
        return None, (last_reason or "Evidence screenshot is unavailable or invalid.")

    def update_review(
        self,
        incident_id: str,
        review_status: str,
        reviewer_notes: str,
        reviewer_name: Optional[str] = None,
        *,
        require_valid_evidence: bool = True,
    ) -> bool:
        """
        Updates reviewer status and auditor notes for an incident.
        Rejects review changes if require_valid_evidence=True and no accessible valid
        evidence screenshot exists on disk.
        """
        now = time.time()
        valid_statuses = {"pending", "reviewed", "dismissed", "audited"}
        if review_status.lower() not in valid_statuses:
            raise ValueError(f"Invalid review status '{review_status}'. Must be one of {valid_statuses}")

        if require_valid_evidence:
            existing = self.get_incident(incident_id)
            if not existing:
                return False
            ev_path, reason = self.resolve_incident_evidence_file(incident_id, fresh=True)
            if ev_path is None:
                raise ValueError(
                    f"Incident '{incident_id}' cannot be reviewed without valid, accessible evidence ({reason})."
                )

        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                UPDATE incidents
                SET review_status = ?,
                    reviewer_notes = ?,
                    reviewed_at = ?,
                    reviewed_by = ?,
                    updated_at = ?
                WHERE id = ?;
            """, (
                review_status.lower(),
                reviewer_notes.strip(),
                now,
                reviewer_name.strip() if reviewer_name else "Authorized Reviewer",
                now,
                incident_id
            ))
            conn.commit()
            return cursor.rowcount > 0

    def get_incident(self, incident_id: str) -> Optional[Dict[str, Any]]:
        """Retrieves a single incident by ID."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM incidents WHERE id = ?;", (incident_id,))
            row = cursor.fetchone()
            if not row:
                return None
            return dict(row)

    def _build_incident_filter_sql(
        self,
        video_id: Optional[str] = None,
        session_id: Optional[str] = None,
        review_status: Optional[str] = None,
        behaviour_label: Optional[str] = None,
        require_evidence_ref: bool = False,
    ) -> Tuple[str, List[Any]]:
        """Builds a parameterized WHERE suffix for incident queries."""
        where_clauses: List[str] = []
        params: List[Any] = []

        if video_id:
            where_clauses.append("video_id = ?")
            params.append(video_id)
        if session_id:
            where_clauses.append("session_id = ?")
            params.append(session_id)
        if review_status:
            norm_status = str(review_status).strip().lower()
            if norm_status in {"history", "closed", "completed", "audited"}:
                where_clauses.append("LOWER(review_status) IN ('reviewed', 'dismissed', 'audited')")
            elif norm_status == "reviewed":
                where_clauses.append("LOWER(review_status) IN ('reviewed', 'audited')")
            elif norm_status != "all":
                where_clauses.append("LOWER(review_status) = LOWER(?)")
                params.append(norm_status)
        if behaviour_label:
            where_clauses.append("LOWER(behaviour_label) = LOWER(?)")
            params.append(behaviour_label)
        if require_evidence_ref:
            where_clauses.append(
                "("
                "EXISTS (SELECT 1 FROM evidence e WHERE e.incident_id = incidents.id AND e.file_path IS NOT NULL AND TRIM(e.file_path) != '') "
                "OR (evidence_image_path IS NOT NULL AND TRIM(evidence_image_path) != '')"
                ")"
            )

        if not where_clauses:
            return "", params
        return " AND " + " AND ".join(where_clauses), params

    def list_incidents(
        self,
        video_id: Optional[str] = None,
        session_id: Optional[str] = None,
        review_status: Optional[str] = None,
        behaviour_label: Optional[str] = None,
        limit: int = 100,
        offset: int = 0,
        evidence_only: bool = False,
        fresh_evidence: bool = False,
    ) -> Tuple[List[Dict[str, Any]], int]:
        """
        Lists incidents with optional filtering by video, session, review status,
        behaviour, or verified disk evidence availability.
        """
        filter_sql, params = self._build_incident_filter_sql(
            video_id=video_id,
            session_id=session_id,
            review_status=review_status,
            behaviour_label=behaviour_label,
            require_evidence_ref=evidence_only,
        )

        if not evidence_only:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute(f"SELECT COUNT(*) FROM incidents WHERE 1=1{filter_sql};", params)
                total_count = cursor.fetchone()[0]

                query = f"SELECT * FROM incidents WHERE 1=1{filter_sql} ORDER BY created_at DESC LIMIT ? OFFSET ?;"
                cursor.execute(query, params + [limit, offset])
                rows = [dict(r) for r in cursor.fetchall()]
                return rows, total_count

        # When evidence_only=True, stream candidate rows in batches, validate disk
        # evidence safely, deduplicate to one row per incident, and paginate accurately.
        eligible_rows: List[Dict[str, Any]] = []
        batch_size = 200
        db_offset = 0
        base_sql = f"SELECT * FROM incidents WHERE 1=1{filter_sql} ORDER BY created_at DESC LIMIT ? OFFSET ?;"

        while True:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute(base_sql, params + [batch_size, db_offset])
                batch = [dict(r) for r in cursor.fetchall()]

            if not batch:
                break

            valid_map = self.get_valid_evidence_for_incidents(batch, fresh=fresh_evidence)
            for row in batch:
                if valid_map.get(row["id"]):
                    eligible_rows.append(row)

            if len(batch) < batch_size:
                break
            db_offset += batch_size

        total_eligible = len(eligible_rows)
        return eligible_rows[offset : offset + limit], total_eligible

    def get_statistics(
        self,
        video_id: Optional[str] = None,
        session_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """Returns overall or scoped incident statistics including valid evidence counts."""
        filter_sql, params = self._build_incident_filter_sql(
            video_id=video_id,
            session_id=session_id,
        )

        with self._get_connection() as conn:
            cursor = conn.cursor()

            cursor.execute(f"SELECT COUNT(*) FROM incidents WHERE 1=1{filter_sql};", params)
            total = cursor.fetchone()[0]

            cursor.execute(f"SELECT COUNT(*) FROM incidents WHERE LOWER(review_status) = 'pending'{filter_sql};", params)
            pending = cursor.fetchone()[0]

            cursor.execute(f"SELECT COUNT(*) FROM incidents WHERE LOWER(review_status) IN ('reviewed', 'audited'){filter_sql};", params)
            reviewed = cursor.fetchone()[0]

            cursor.execute(f"SELECT COUNT(*) FROM incidents WHERE LOWER(review_status) = 'dismissed'{filter_sql};", params)
            dismissed = cursor.fetchone()[0]

            cursor.execute(f"SELECT behaviour_label, COUNT(*) FROM incidents WHERE 1=1{filter_sql} GROUP BY behaviour_label;", params)
            by_behaviour = {row[0]: row[1] for row in cursor.fetchall()}

            ev_filter_sql, ev_params = self._build_incident_filter_sql(
                video_id=video_id,
                session_id=session_id,
                require_evidence_ref=True,
            )
            cursor.execute(
                f"SELECT id, review_status, evidence_image_path, start_frame, event_time_sec FROM incidents WHERE 1=1{ev_filter_sql};",
                ev_params,
            )
            candidate_rows = [dict(r) for r in cursor.fetchall()]

        valid_map = self.get_valid_evidence_for_incidents(candidate_rows, fresh=False)
        ev_backed_total = 0
        ev_backed_pending = 0
        ev_backed_reviewed = 0
        ev_backed_dismissed = 0
        for row in candidate_rows:
            if not valid_map.get(row["id"]):
                continue
            ev_backed_total += 1
            st = (row.get("review_status") or "pending").lower()
            if st == "pending":
                ev_backed_pending += 1
            elif st in ("reviewed", "audited"):
                ev_backed_reviewed += 1
            elif st == "dismissed":
                ev_backed_dismissed += 1

        return {
            "total_incidents": total,
            "pending_review": pending,
            "reviewed": reviewed,
            "dismissed": dismissed,
            "by_behaviour": by_behaviour,
            "evidence_backed_count": ev_backed_total,
            "evidence_backed_pending": ev_backed_pending,
            "evidence_backed_reviewed": ev_backed_reviewed,
            "evidence_backed_dismissed": ev_backed_dismissed,
            "evidence_backed_history": ev_backed_reviewed + ev_backed_dismissed,
            "without_evidence_count": max(0, total - ev_backed_total),
        }

    def delete_incident(self, incident_id: str) -> bool:
        """Deletes an incident and removes any associated evidence image file within approved storage."""
        incident = self.get_incident(incident_id)
        if not incident:
            return False

        ev_rows = self._fetch_evidence_rows_by_incident([incident_id]).get(incident_id, [])
        paths_to_check: List[str] = [r["file_path"] for r in ev_rows if r.get("file_path")]
        if incident.get("evidence_image_path"):
            paths_to_check.append(incident["evidence_image_path"])

        storage_root = STORAGE_DIR.resolve()
        approved_ev_root = self.get_approved_evidence_dir()
        for raw_p in paths_to_check:
            try:
                norm = str(raw_p).strip().replace("\\", "/")
                if not norm or "\x00" in norm or ".." in PurePosixPath(norm).parts:
                    continue
                full_path = resolve_storage_asset(norm)
                in_safe_root = full_path.is_relative_to(storage_root) or full_path.is_relative_to(approved_ev_root)
                if in_safe_root and full_path.exists() and full_path.is_file():
                    full_path.unlink()
            except Exception as e:
                print(f"[IncidentDB] Warning deleting evidence file {raw_p}: {e}")

        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM evidence WHERE incident_id = ?;", (incident_id,))
            cursor.execute("DELETE FROM incidents WHERE id = ?;", (incident_id,))
            conn.commit()
            return cursor.rowcount > 0

    def apply_retention_policy(self, retention_days: int = 30) -> int:
        """Deletes incidents and associated evidence files older than retention_days."""
        if retention_days <= 0:
            return 0

        cutoff = time.time() - (retention_days * 86400)
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT id FROM incidents WHERE created_at < ?;", (cutoff,))
            expired_ids = [row[0] for row in cursor.fetchall()]

        deleted_count = 0
        for inc_id in expired_ids:
            if self.delete_incident(inc_id):
                deleted_count += 1

        return deleted_count

    # -------------------------------------------------------------------------
    # Optional Verified Person Registry (Authorized Reviewer Identity Linking)
    # Strict Note: NO automated facial recognition or embeddings.
    # -------------------------------------------------------------------------

    def create_verified_person(self, person_data: Dict[str, Any]) -> str:
        """Registers or updates an authorized official person record while preserving PK IDs."""
        official_id = str(person_data.get("official_id") or "").strip()
        full_name = str(person_data.get("full_name") or "").strip()
        if not official_id or not full_name:
            raise ValueError("Both official_id and full_name are required.")

        role = str(person_data.get("role") or "student").strip() or "student"
        photo_path = person_data.get("profile_photo_path")
        notes = person_data.get("notes") or ""
        requested_id = person_data.get("id")
        now = time.time()

        with self._get_connection() as conn:
            cursor = conn.cursor()
            if requested_id:
                cursor.execute(
                    "SELECT id FROM verified_persons WHERE id = ? OR official_id = ?;",
                    (requested_id, official_id),
                )
            else:
                cursor.execute(
                    "SELECT id FROM verified_persons WHERE official_id = ?;",
                    (official_id,),
                )
            existing = cursor.fetchone()
            if existing is not None:
                p_id = existing["id"]
                cursor.execute("""
                    UPDATE verified_persons
                    SET official_id = ?, full_name = ?, role = ?, profile_photo_path = ?, notes = ?
                    WHERE id = ?;
                """, (official_id, full_name, role, photo_path, notes, p_id))
            else:
                p_id = requested_id or f"per_{uuid.uuid4().hex[:8]}"
                cursor.execute("""
                    INSERT INTO verified_persons (
                        id, official_id, full_name, role, profile_photo_path, notes, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?);
                """, (p_id, official_id, full_name, role, photo_path, notes, now))
            conn.commit()
        return p_id

    def get_verified_person(self, person_id: str) -> Optional[Dict[str, Any]]:
        """Retrieves a verified person by ID or official_id."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM verified_persons WHERE id = ? OR official_id = ?;", (person_id, person_id))
            row = cursor.fetchone()
            return dict(row) if row else None

    def list_verified_persons(self) -> List[Dict[str, Any]]:
        """Lists registered persons in the registry."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM verified_persons ORDER BY full_name ASC;")
            return [dict(r) for r in cursor.fetchall()]

    def link_track_to_person(
        self,
        session_id: str,
        track_id: int,
        person_id: str,
        linked_by: str,
        notes: str = ""
    ) -> str:
        """Links a temporary tracking ID to an authorized person record upon human review."""
        lookup_key = str(person_id or "").strip()
        if not lookup_key:
            raise ValueError("A valid person_id or official_id is required.")

        assoc_id = f"asc_{session_id}_{track_id}"
        now = time.time()
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT id FROM verified_persons WHERE id = ? OR official_id = ?;",
                (lookup_key, lookup_key),
            )
            person_row = cursor.fetchone()
            if person_row is None:
                raise ValueError(f"Verified person '{lookup_key}' not found in registry.")
            canonical_person_id = person_row["id"]

            cursor.execute("""
                INSERT OR REPLACE INTO person_track_associations (
                    id, session_id, track_id, person_id, linked_by, linked_at, notes
                ) VALUES (?, ?, ?, ?, ?, ?, ?);
            """, (assoc_id, session_id, int(track_id), canonical_person_id, linked_by, now, notes))
            conn.commit()
        return assoc_id

    def get_track_person_association(self, session_id: str, track_id: int) -> Optional[Dict[str, Any]]:
        """Gets authorized person linkage for a temporary track, if one exists."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT a.*, p.official_id, p.full_name, p.role
                FROM person_track_associations a
                JOIN verified_persons p ON a.person_id = p.id
                WHERE a.session_id = ? AND a.track_id = ?;
            """, (session_id, int(track_id)))
            row = cursor.fetchone()
            return dict(row) if row else None


class IncidentDetector:
    """
    Manages online and offline incident detection on video streams.
    Implements configurable persistence filtering and per-track cooldown deduplication.
    Strictly filters out negative ephemeral tracker IDs (tid < 0).
    """

    def __init__(
        self,
        db: Optional[IncidentDatabase] = None,
        min_persistence_frames: int = 2,
        cooldown_frames: int = 45,
        min_confidence: float = 0.50,
        evidence_dir: Optional[Union[str, Path]] = None,
        session_id: Optional[str] = None,
    ):
        self.db = db or IncidentDatabase()
        self.min_persistence_frames = max(1, min_persistence_frames)
        self.cooldown_frames = max(5, cooldown_frames)
        self.min_confidence = min_confidence
        if evidence_dir is None:
            self.evidence_dir = EVIDENCE_DIR.resolve()
        else:
            ev_p = Path(evidence_dir)
            self.evidence_dir = (ROOT_DIR / ev_p).resolve() if not ev_p.is_absolute() else ev_p.resolve()
        self.evidence_dir.mkdir(parents=True, exist_ok=True)
        if self.db.evidence_dir is None and evidence_dir is not None:
            self.db.evidence_dir = self.evidence_dir
        self.session_id: Optional[str] = session_id

        # Per-track event state machine
        # Maps track_id -> dict with tracking state
        self.track_states: Dict[int, Dict[str, Any]] = {}
        # Records created during current video session
        self.session_incidents: List[str] = []

    def reset_session(self, session_id: Optional[str] = None) -> None:
        """Resets per-track detection state for a new video analysis run."""
        self.track_states.clear()
        self.session_incidents.clear()
        self.session_id = session_id

    def process_frame(
        self,
        frame_idx: int = 0,
        timestamp_sec: float = 0.0,
        annotated_frame: Optional[np.ndarray] = None,
        integrated_records: Optional[List[Dict[str, Any]]] = None,
        video_id: str = "live_feed",
        source_filename: str = "Live Feed",
        **kwargs,
    ) -> List[str]:
        """
        Processes a single frame's integrated records, updating track states and recording
        incidents when body behaviour reports a verified High Risk prediction on a persistent track.
        """
        if "frame" in kwargs and annotated_frame is None:
            annotated_frame = kwargs["frame"]
        if "frame_index" in kwargs and frame_idx == 0:
            frame_idx = kwargs["frame_index"]
        if "session_id" in kwargs and (video_id == "live_feed" or not video_id):
            video_id = kwargs["session_id"]
        if integrated_records is None:
            integrated_records = kwargs.get("records") or []

        new_incidents_in_frame: List[str] = []
        active_tids_in_frame = set()

        for record in integrated_records:
            tid = record.get("track_id")

            # STRICT RULE: Ignore unassigned or temporary negative IDs.
            # Temporary tracking IDs (tid <= 0) must never trigger incidents!
            if tid is None or tid <= 0:
                continue

            active_tids_in_frame.add(tid)
            behaviour = record.get("behaviour") or {}
            emotion = record.get("emotion") or {}

            b_status = behaviour.get("status")
            risk_level = behaviour.get("risk_level", "—")
            cname = behaviour.get("class_name", "")
            cid = behaviour.get("class_id", -1)
            b_conf = float(behaviour.get("confidence", 0.0))

            # Strictly evaluate HIGH risk from body behaviour ONLY
            is_high_risk_body = (
                b_status == "predicted"
                and (
                    risk_level == "High"
                    or cid in [1, 2]
                    or ("fight" in cname.lower() and "non" not in cname.lower())
                    or ("fall" in cname.lower())
                )
                and b_conf >= self.min_confidence
            )

            # Standardize behaviour label
            if is_high_risk_body:
                if "fall" in cname.lower() or cid == 2:
                    beh_label = "Fall"
                else:
                    beh_label = "Fight"
            else:
                beh_label = "Normal"

            state = self.track_states.setdefault(tid, {
                "active_incident_id": None,
                "consecutive_high_frames": 0,
                "cooldown_counter": 0,
                "highest_conf": 0.0,
                "start_frame": frame_idx,
                "last_seen_frame": frame_idx,
                "beh_label": beh_label,
            })

            state["last_seen_frame"] = frame_idx

            if is_high_risk_body:
                state["highest_conf"] = max(state["highest_conf"], b_conf)
                state["beh_label"] = beh_label
                state["cooldown_counter"] = 0  # Reset cooldown since high-risk continues

                if state["active_incident_id"] is not None:
                    # Ongoing event continuation: update end frame and confidence in DB
                    self.db.update_incident_event_span(
                        inc_id=state["active_incident_id"],
                        end_frame=frame_idx,
                        confidence=state["highest_conf"]
                    )
                else:
                    # Increment persistence counter
                    state["consecutive_high_frames"] += 1
                    if state["consecutive_high_frames"] == 1:
                        state["event_start_frame"] = frame_idx
                        state["event_start_time"] = round(timestamp_sec, 2)

                    if state["consecutive_high_frames"] >= self.min_persistence_frames:
                        # Persistence threshold reached: capture and validate evidence before creating any record
                        inc_id = f"inc_{video_id[:8]}_{tid}_{frame_idx}"
                        evidence_rel_path = self._save_evidence_screenshot(inc_id, annotated_frame)
                        if not evidence_rel_path:
                            print(
                                f"[IncidentDetector] Skipped incident {inc_id} (Track {tid}): "
                                "valid accessible evidence screenshot is unavailable."
                            )
                            continue

                        # Decouple emotion telemetry cleanly
                        em_label = emotion.get("label", "Unavailable") if emotion.get("status") == "available" else "Unavailable"
                        em_conf = float(emotion.get("confidence", 0.0)) if emotion.get("status") == "available" else 0.0

                        event_start_f = state.get("event_start_frame", frame_idx)
                        event_start_t = state.get("event_start_time", round(timestamp_sec, 2))
                        sess_id = self.session_id or f"ses_{video_id[:8]}"

                        incident_record = {
                            "id": inc_id,
                            "video_id": video_id,
                            "session_id": sess_id,
                            "source_filename": source_filename,
                            "track_id": tid,
                            "behaviour_label": beh_label,
                            "confidence": state["highest_conf"],
                            "risk_level": "High",
                            "start_frame": event_start_f,
                            "end_frame": frame_idx,
                            "event_time_sec": event_start_t,
                            "evidence_image_path": evidence_rel_path,
                            "associated_emotion": em_label,
                            "emotion_confidence": em_conf,
                            "review_status": "pending",
                            "reviewer_notes": "",
                            "dedup_signature": f"{sess_id}_{tid}_{event_start_f}",
                        }

                        try:
                            self.db.insert_incident(incident_record, require_valid_evidence=True)
                            state["active_incident_id"] = inc_id
                            self.session_incidents.append(inc_id)
                            new_incidents_in_frame.append(inc_id)
                            print(f"[IncidentDetector] Recorded High Risk Incident: {inc_id} ({beh_label}, Conf: {b_conf:.2f}, Track: {tid})")
                        except Exception as e:
                            print(f"[IncidentDetector] Skipping unpersisted incident {inc_id}: {e}")
            else:
                # Normal or unavailable body behaviour for this track
                state["consecutive_high_frames"] = 0
                if state["active_incident_id"] is not None:
                    # Event is subsiding: increment cooldown
                    state["cooldown_counter"] += 1
                    if state["cooldown_counter"] >= self.cooldown_frames:
                        # Cooldown complete: finalize event so future events on this track can trigger a new incident
                        state["active_incident_id"] = None
                        state["highest_conf"] = 0.0
                        state["consecutive_high_frames"] = 0
                        state["cooldown_counter"] = 0
                        state["start_frame"] = frame_idx + 1

        # Check tracks that were missing this frame
        for tid, state in list(self.track_states.items()):
            if tid not in active_tids_in_frame and state["active_incident_id"] is not None:
                state["cooldown_counter"] += 1
                if state["cooldown_counter"] >= self.cooldown_frames:
                    state["active_incident_id"] = None
                    state["highest_conf"] = 0.0
                    state["consecutive_high_frames"] = 0
                    state["cooldown_counter"] = 0

        return new_incidents_in_frame

    def _save_evidence_screenshot(self, inc_id: str, frame: Optional[np.ndarray]) -> Optional[str]:
        """
        Safely saves an annotated frame screenshot as evidence and verifies the written
        file exists, is non-empty, accessible, and decodable before returning its path.
        """
        if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
            return None
        full_path = (self.evidence_dir / f"{inc_id}.jpg").resolve()
        try:
            self.evidence_dir.mkdir(parents=True, exist_ok=True)
            wrote = cv2.imwrite(str(full_path), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
            if not wrote:
                if full_path.exists():
                    full_path.unlink(missing_ok=True)
                return None

            try:
                rel_to_storage = str(full_path.relative_to(STORAGE_DIR.resolve())).replace("\\", "/")
                rel_path = f"storage/{rel_to_storage}"
            except ValueError:
                try:
                    rel_path = str(full_path.relative_to(ROOT_DIR)).replace("\\", "/")
                except ValueError:
                    rel_path = str(full_path).replace("\\", "/")

            is_ok, _, reason = validate_evidence_file(
                rel_path,
                approved_evidence_dir=self.evidence_dir,
                fresh=True,
            )
            if not is_ok:
                print(f"[IncidentDetector] Warning: invalid saved evidence for {inc_id} ({reason})")
                full_path.unlink(missing_ok=True)
                return None

            return rel_path
        except Exception as e:
            print(f"[IncidentDetector] Warning: failed to save evidence screenshot {inc_id}: {e}")
            try:
                if full_path.exists():
                    full_path.unlink(missing_ok=True)
            except OSError:
                pass
            return None
