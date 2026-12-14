"""
Mentor Storage Manager
----------------------
Manages strict data isolation for every registered mentor.
Each mentor receives a completely independent application environment:
  - Own SQLite database: `incidents.db` (initialized empty with existing schema)
  - Own evidence directory: `evidence/`
  - Own uploaded videos: `uploads/`
  - Own annotated videos: `outputs/`
  - Own verification frames: `verification_frames/`
  - Own incident detector instance
"""

from __future__ import annotations

import os
import sys
import threading
from pathlib import Path
from typing import Dict, Optional, Any

_SERVICE_ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(_SERVICE_ROOT) not in sys.path:
    sys.path.insert(0, str(_SERVICE_ROOT))

from backend.app.config import MENTORS_DIR, STORAGE_DIR
from backend.app.services.incident_service import IncidentDatabase, IncidentDetector


class MentorEnvironment:
    """Encapsulates the complete, isolated runtime environment of a single mentor."""

    def __init__(
        self,
        mentor_id: str,
        name: str,
        email: str,
        class_section: str,
        storage_key: str,
        storage_dir: Path,
        db_path: Path,
        evidence_dir: Path,
        upload_dir: Path,
        output_dir: Path,
        verification_frames_dir: Path,
        incident_db: IncidentDatabase,
        incident_detector: IncidentDetector,
    ):
        self.mentor_id = mentor_id
        self.name = name
        self.email = email
        self.class_section = class_section
        self.storage_key = storage_key
        self.storage_dir = storage_dir
        self.db_path = db_path
        self.evidence_dir = evidence_dir
        self.upload_dir = upload_dir
        self.output_dir = output_dir
        self.verification_frames_dir = verification_frames_dir
        self.incident_db = incident_db
        self.incident_detector = incident_detector

    def to_safe_dict(self) -> Dict[str, Any]:
        """Returns safe mentor profile information (never exposes private filesystem paths)."""
        return {
            "mentor_id": self.mentor_id,
            "name": self.name,
            "email": self.email,
            "class_section": self.class_section,
        }


class MentorStorageManager:
    """Thread-safe singleton managing isolated mentor storage directories and database instances."""

    _instance: Optional[MentorStorageManager] = None
    _lock = threading.Lock()

    def __init__(self, base_mentors_dir: Optional[Path] = None):
        self.base_mentors_dir = (base_mentors_dir or MENTORS_DIR).resolve()
        self.base_mentors_dir.mkdir(parents=True, exist_ok=True)
        self._cache: Dict[str, MentorEnvironment] = {}
        self._cache_lock = threading.Lock()

    @classmethod
    def get_instance(cls, base_mentors_dir: Optional[Path] = None) -> MentorStorageManager:
        with cls._lock:
            if cls._instance is None:
                cls._instance = cls(base_mentors_dir=base_mentors_dir)
            elif base_mentors_dir is not None and cls._instance.base_mentors_dir != base_mentors_dir.resolve():
                cls._instance = cls(base_mentors_dir=base_mentors_dir)
            return cls._instance

    def get_mentor_directory(self, storage_key: str) -> Path:
        """Returns the isolated base storage directory for the given mentor storage key."""
        safe_key = "".join(c for c in storage_key if c.isalnum() or c in ("-", "_"))
        if not safe_key:
            raise ValueError(f"Invalid mentor storage key: '{storage_key}'")
        mentor_dir = (self.base_mentors_dir / safe_key).resolve()
        # Prevent any path traversal escaping base_mentors_dir
        if not str(mentor_dir).startswith(str(self.base_mentors_dir)):
            raise ValueError("Path traversal attempt detected in storage key.")
        return mentor_dir

    def init_mentor_storage(self, mentor_info: Dict[str, Any]) -> MentorEnvironment:
        """
        Creates and initializes the isolated database and storage folders for a newly registered mentor.
        Guarantees that the new mentor starts with an empty, fresh local database.
        """
        storage_key = mentor_info["storage_key"]
        mentor_dir = self.get_mentor_directory(storage_key)

        evidence_dir = mentor_dir / "evidence"
        upload_dir = mentor_dir / "uploads"
        output_dir = mentor_dir / "outputs"
        verification_frames_dir = mentor_dir / "verification_frames"
        db_path = mentor_dir / "incidents.db"

        # Create isolated subdirectories
        mentor_dir.mkdir(parents=True, exist_ok=True)
        evidence_dir.mkdir(parents=True, exist_ok=True)
        upload_dir.mkdir(parents=True, exist_ok=True)
        output_dir.mkdir(parents=True, exist_ok=True)
        verification_frames_dir.mkdir(parents=True, exist_ok=True)

        # Initialize fresh independent database using existing application schema
        inc_db = IncidentDatabase(db_path=db_path, evidence_dir=evidence_dir)
        inc_det = IncidentDetector(db=inc_db, evidence_dir=evidence_dir)

        env = MentorEnvironment(
            mentor_id=mentor_info["mentor_id"],
            name=mentor_info["name"],
            email=mentor_info["email"],
            class_section=mentor_info["class_section"],
            storage_key=storage_key,
            storage_dir=mentor_dir,
            db_path=db_path,
            evidence_dir=evidence_dir,
            upload_dir=upload_dir,
            output_dir=output_dir,
            verification_frames_dir=verification_frames_dir,
            incident_db=inc_db,
            incident_detector=inc_det,
        )

        with self._cache_lock:
            self._cache[mentor_info["mentor_id"]] = env
            self._cache[storage_key] = env

        return env

    def get_mentor_environment(self, mentor_info: Dict[str, Any]) -> MentorEnvironment:
        """Retrieves or builds the isolated MentorEnvironment for an authenticated mentor."""
        mentor_id = mentor_info["mentor_id"]
        storage_key = mentor_info["storage_key"]

        with self._cache_lock:
            if mentor_id in self._cache:
                return self._cache[mentor_id]

        mentor_dir = self.get_mentor_directory(storage_key)
        evidence_dir = mentor_dir / "evidence"
        upload_dir = mentor_dir / "uploads"
        output_dir = mentor_dir / "outputs"
        verification_frames_dir = mentor_dir / "verification_frames"
        db_path = mentor_dir / "incidents.db"

        mentor_dir.mkdir(parents=True, exist_ok=True)
        evidence_dir.mkdir(parents=True, exist_ok=True)
        upload_dir.mkdir(parents=True, exist_ok=True)
        output_dir.mkdir(parents=True, exist_ok=True)
        verification_frames_dir.mkdir(parents=True, exist_ok=True)

        inc_db = IncidentDatabase(db_path=db_path, evidence_dir=evidence_dir)
        inc_det = IncidentDetector(db=inc_db, evidence_dir=evidence_dir)

        env = MentorEnvironment(
            mentor_id=mentor_id,
            name=mentor_info["name"],
            email=mentor_info["email"],
            class_section=mentor_info["class_section"],
            storage_key=storage_key,
            storage_dir=mentor_dir,
            db_path=db_path,
            evidence_dir=evidence_dir,
            upload_dir=upload_dir,
            output_dir=output_dir,
            verification_frames_dir=verification_frames_dir,
            incident_db=inc_db,
            incident_detector=inc_det,
        )

        with self._cache_lock:
            self._cache[mentor_id] = env
            self._cache[storage_key] = env

        return env

    def clear_cache(self) -> None:
        """Clears memory cache for clean testing."""
        with self._cache_lock:
            self._cache.clear()


# Default singleton instance
mentor_storage_mgr = MentorStorageManager.get_instance()
