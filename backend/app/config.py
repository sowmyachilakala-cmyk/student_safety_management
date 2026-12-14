"""
Application Storage & Path Configuration
--------------------------------------
Centralizes path resolution so each local installation uses its own
independent `storage/` directory and SQLite database (`storage/incidents.db`),
strictly anchored to the installation directory (`PROJECT_ROOT`) rather than
a volatile terminal current working directory.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Union

# Installation root directory: <install_root>/backend/app/config.py -> <install_root>
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent.parent

OptionalStrPath = Union[str, Path, None]


def _resolve_anchored_path(raw_path: OptionalStrPath, default_relative: str) -> Path:
    """Resolves a path anchored to PROJECT_ROOT if relative, never relying on CWD."""
    if raw_path:
        candidate = Path(raw_path)
        if not candidate.is_absolute():
            candidate = PROJECT_ROOT / candidate
        return candidate.resolve()
    return (PROJECT_ROOT / default_relative).resolve()

# Installation-local storage & runtime directories
STORAGE_DIR: Path = _resolve_anchored_path(os.environ.get("SSMS_STORAGE_DIR"), "storage")
UPLOAD_DIR: Path = (STORAGE_DIR / "uploads").resolve()
OUTPUT_DIR: Path = (STORAGE_DIR / "outputs").resolve()
EVIDENCE_DIR: Path = (STORAGE_DIR / "evidence").resolve()

# Installation-local SQLite database path (defaults to <STORAGE_DIR>/incidents.db)
_raw_db_env = os.environ.get("SSMS_DB_PATH")
if _raw_db_env:
    DB_PATH: Path = _resolve_anchored_path(_raw_db_env, "storage/incidents.db")
else:
    DB_PATH: Path = (STORAGE_DIR / "incidents.db").resolve()

# Central database for mentor accounts and authentication only (users.db)
USERS_DB_PATH: Path = (STORAGE_DIR / "users.db").resolve()

# Isolated per-mentor storage directory
MENTORS_DIR: Path = (STORAGE_DIR / "mentors").resolve()

# Static & asset directories anchored to PROJECT_ROOT
FRONTEND_DIR: Path = (PROJECT_ROOT / "frontend").resolve()
ASSETS_DIR: Path = (PROJECT_ROOT / "tests" / "assets").resolve()
WEIGHTS_DIR: Path = (PROJECT_ROOT / "weights").resolve()


def ensure_storage_directories() -> None:
    """Creates local runtime storage folders if missing without altering existing data."""
    STORAGE_DIR.mkdir(parents=True, exist_ok=True)
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
    MENTORS_DIR.mkdir(parents=True, exist_ok=True)


def resolve_storage_asset(path_value: Union[str, Path]) -> Path:
    """
    Resolves a stored asset path (typically 'storage/evidence/<file>.jpg')
    consistently to the active local installation's storage directory.
    """
    p = Path(path_value)
    if p.is_absolute():
        return p.resolve()

    rel_posix = str(path_value).replace("\\", "/").lstrip("./")
    if rel_posix.startswith("storage/"):
        subpath = rel_posix[len("storage/"):]
        return (STORAGE_DIR / subpath).resolve()

    return (PROJECT_ROOT / p).resolve()
