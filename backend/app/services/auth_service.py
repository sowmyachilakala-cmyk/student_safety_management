"""
Central Authentication & Mentor Account Service
------------------------------------------------
Manages `users.db` — the single central SQLite database for mentor accounts.

Stores ONLY:
  - Mentor ID
  - Mentor Name
  - Email (unique)
  - Hashed Password (salt + PBKDF2)
  - Class / Section (unique: exactly one mentor per section)
  - Account creation date
  - Internal storage identifier (`storage_key`)
  - Active login sessions (for persistence across server restarts)

Strictly does NOT store incidents, evidence, videos, or review logs.
"""

from __future__ import annotations

import os
import sys
import re
import time
import uuid
import hmac
import hashlib
import secrets
import sqlite3
import threading
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple

_SERVICE_ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(_SERVICE_ROOT) not in sys.path:
    sys.path.insert(0, str(_SERVICE_ROOT))

from backend.app.config import USERS_DB_PATH
from backend.app.services.mentor_storage import mentor_storage_mgr, MentorEnvironment


class AuthenticationError(Exception):
    """Base exception for authentication and registration failures."""
    pass


class RegistrationError(AuthenticationError):
    """Raised when mentor registration violates constraints (e.g. duplicate section or email)."""
    pass


class UserManager:
    """Manages the central `users.db` SQLite database."""

    _instance: Optional[UserManager] = None
    _lock = threading.Lock()

    def __init__(self, db_path: Optional[Path] = None):
        self.db_path = (db_path or USERS_DB_PATH).resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._db_lock = threading.Lock()
        self._init_db()

    @classmethod
    def get_instance(cls, db_path: Optional[Path] = None) -> UserManager:
        with cls._lock:
            if cls._instance is None:
                cls._instance = cls(db_path=db_path)
            elif db_path is not None and cls._instance.db_path != db_path.resolve():
                cls._instance = cls(db_path=db_path)
            return cls._instance

    def _get_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False, timeout=20.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA journal_mode = WAL;")
        return conn

    def _init_db(self) -> None:
        """Initializes tables for mentor accounts and sessions only."""
        with self._db_lock, self._get_connection() as conn:
            cursor = conn.cursor()

            # 1. Mentors table (central registration & login credentials only)
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS mentors (
                    mentor_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    email TEXT NOT NULL COLLATE NOCASE,
                    password_hash TEXT NOT NULL,
                    password_salt TEXT NOT NULL,
                    class_section TEXT NOT NULL COLLATE NOCASE,
                    storage_key TEXT NOT NULL UNIQUE,
                    created_at REAL NOT NULL
                );
            """)
            cursor.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_mentors_email ON mentors(email COLLATE NOCASE);")
            cursor.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_mentors_section ON mentors(class_section COLLATE NOCASE);")

            # 2. Sessions table (for stateful session persistence across restarts)
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS sessions (
                    session_token TEXT PRIMARY KEY,
                    mentor_id TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    expires_at REAL NOT NULL,
                    FOREIGN KEY(mentor_id) REFERENCES mentors(mentor_id) ON DELETE CASCADE
                );
            """)
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_sessions_mentor ON sessions(mentor_id);")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_sessions_expires ON sessions(expires_at);")
            conn.commit()

    @staticmethod
    def _hash_password(password: str, salt: str) -> str:
        """NIST-recommended salted PBKDF2-HMAC-SHA256 password hashing (200,000 iterations)."""
        key = hashlib.pbkdf2_hmac(
            "sha256",
            password.encode("utf-8"),
            salt.encode("utf-8"),
            200_000,
        )
        return key.hex()

    @staticmethod
    def _normalize_email(email: str) -> str:
        return email.strip().lower()

    @staticmethod
    def _normalize_section(class_section: str) -> str:
        # Collapse multiple spaces, strip outer spaces
        cleaned = re.sub(r"\s+", " ", class_section.strip())
        return cleaned

    def register_mentor(
        self,
        name: str,
        email: str,
        password: str,
        confirm_password: str,
        class_section: str,
    ) -> Dict[str, Any]:
        """
        Registers a new mentor.
        Validates:
          - No empty fields
          - Passwords match and length >= 6
          - Email format is valid
          - Email is unique
          - Class / Section is unique (only ONE mentor allowed per section)
        Initializes a fresh, empty isolated database and storage directory for the mentor.
        """
        # Validate input fields
        name = (name or "").strip()
        email = self._normalize_email(email or "")
        class_section = self._normalize_section(class_section or "")

        if not name:
            raise RegistrationError("Mentor name is required.")
        if not email or "@" not in email or "." not in email.split("@")[-1]:
            raise RegistrationError("A valid email address is required.")
        if not class_section:
            raise RegistrationError("Class / Section is required.")
        if not password or len(password) < 6:
            raise RegistrationError("Password must be at least 6 characters long.")
        if password != confirm_password:
            raise RegistrationError("Password and Confirm Password do not match.")

        salt = secrets.token_hex(16)
        pw_hash = self._hash_password(password, salt)
        mentor_id = f"mentor_{secrets.token_hex(8)}"
        # Stable 1:1 permanent mapping to mentor_id for isolated storage and database
        storage_key = mentor_id
        now = time.time()

        with self._db_lock, self._get_connection() as conn:
            cursor = conn.cursor()

            # Pre-check for duplicate email
            cursor.execute("SELECT mentor_id FROM mentors WHERE email = ? COLLATE NOCASE;", (email,))
            if cursor.fetchone():
                raise RegistrationError(f"Email '{email}' is already registered.")

            # Pre-check for duplicate class/section
            cursor.execute("SELECT mentor_id, name FROM mentors WHERE class_section = ? COLLATE NOCASE;", (class_section,))
            existing_section = cursor.fetchone()
            if existing_section:
                raise RegistrationError(
                    f"Class / Section '{class_section}' already has a registered mentor. "
                    "Each class/section can have only one registered mentor."
                )

            # Insert with atomic constraint enforcement
            try:
                cursor.execute(
                    """
                    INSERT INTO mentors (
                        mentor_id, name, email, password_hash, password_salt,
                        class_section, storage_key, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    (mentor_id, name, email, pw_hash, salt, class_section, storage_key, now),
                )
                conn.commit()
            except sqlite3.IntegrityError as e:
                err_msg = str(e).lower()
                if "email" in err_msg:
                    raise RegistrationError(f"Email '{email}' is already registered.")
                elif "section" in err_msg:
                    raise RegistrationError(
                        f"Class / Section '{class_section}' already has a registered mentor."
                    )
                raise RegistrationError(f"Registration conflict: {e}")

        mentor_info = {
            "mentor_id": mentor_id,
            "name": name,
            "email": email,
            "class_section": class_section,
            "storage_key": storage_key,
            "created_at": now,
        }

        # Initialize the mentor's isolated empty database and directories
        mentor_storage_mgr.init_mentor_storage(mentor_info)

        return mentor_info

    def authenticate_mentor(self, email: str, password: str) -> Optional[Dict[str, Any]]:
        """
        Authenticates a mentor with email and password.
        Uses constant-time comparison to prevent timing attacks.
        Returns mentor profile dict on success, None on failure.
        """
        normalized_email = self._normalize_email(email or "")
        if not normalized_email or not password:
            return None

        with self._db_lock, self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                SELECT mentor_id, name, email, password_hash, password_salt,
                       class_section, storage_key, created_at
                FROM mentors
                WHERE email = ? COLLATE NOCASE;
                """,
                (normalized_email,),
            )
            row = cursor.fetchone()
            if not row:
                return None

            expected_hash = row["password_hash"]
            salt = row["password_salt"]
            computed_hash = self._hash_password(password, salt)

            if not hmac.compare_digest(expected_hash, computed_hash):
                return None

            return {
                "mentor_id": row["mentor_id"],
                "name": row["name"],
                "email": row["email"],
                "class_section": row["class_section"],
                "storage_key": row["storage_key"],
                "created_at": row["created_at"],
            }

    def create_session(self, mentor_id: str, duration_sec: int = 86400) -> str:
        """Generates a secure random session token and stores it in users.db."""
        token = secrets.token_urlsafe(32)
        now = time.time()
        expires_at = now + duration_sec

        with self._db_lock, self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                INSERT INTO sessions (session_token, mentor_id, created_at, expires_at)
                VALUES (?, ?, ?, ?);
                """,
                (token, mentor_id, now, expires_at),
            )
            conn.commit()

        return token

    def get_session_mentor(self, session_token: str) -> Optional[Dict[str, Any]]:
        """Validates a session token and returns the authenticated mentor's profile."""
        if not session_token or not isinstance(session_token, str):
            return None

        now = time.time()
        with self._db_lock, self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                SELECT s.session_token, s.expires_at,
                       m.mentor_id, m.name, m.email, m.class_section, m.storage_key, m.created_at
                FROM sessions s
                JOIN mentors m ON s.mentor_id = m.mentor_id
                WHERE s.session_token = ? AND s.expires_at > ?;
                """,
                (session_token, now),
            )
            row = cursor.fetchone()
            if not row:
                return None

            return {
                "mentor_id": row["mentor_id"],
                "name": row["name"],
                "email": row["email"],
                "class_section": row["class_section"],
                "storage_key": row["storage_key"],
                "created_at": row["created_at"],
            }

    def invalidate_session(self, session_token: str) -> bool:
        """Deletes a session token from users.db upon logout."""
        if not session_token:
            return False
        with self._db_lock, self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM sessions WHERE session_token = ?;", (session_token,))
            conn.commit()
            return cursor.rowcount > 0

    def purge_expired_sessions(self) -> int:
        """Cleans up expired sessions from users.db."""
        now = time.time()
        with self._db_lock, self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM sessions WHERE expires_at <= ?;", (now,))
            conn.commit()
            return cursor.rowcount

    def get_mentor_by_id(self, mentor_id: str) -> Optional[Dict[str, Any]]:
        """Retrieves mentor profile by ID."""
        with self._db_lock, self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                SELECT mentor_id, name, email, class_section, storage_key, created_at
                FROM mentors
                WHERE mentor_id = ?;
                """,
                (mentor_id,),
            )
            row = cursor.fetchone()
            if not row:
                return None
            return dict(row)

    def list_mentors(self) -> List[Dict[str, Any]]:
        """Returns safe list of all registered mentors."""
        with self._db_lock, self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                SELECT mentor_id, name, email, class_section, storage_key, created_at
                FROM mentors
                ORDER BY created_at ASC;
                """
            )
            return [dict(r) for r in cursor.fetchall()]


# Singleton instance
user_manager = UserManager.get_instance()
