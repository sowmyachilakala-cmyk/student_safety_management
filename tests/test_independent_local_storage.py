"""
Independent Local Storage & Database Isolation Test Suite
---------------------------------------------------------
Verifies all installation isolation, persistence, CWD stability, migration safety,
and Git repository cleanliness guarantees:
  1. Fresh installation creates an empty local database with all tables/indexes.
  2. Existing database remains unchanged on application restart.
  3. Existing incidents remain visible after restarting.
  4. Existing evidence files remain accessible via API after restarting.
  5. Existing verified persons and manual track-person associations persist across restarts.
  6. Two separate installation directories create completely independent databases.
  7. Changes in Laptop A's installation never affect Laptop B's installation.
  8. Changing the terminal's working directory never spawns a second database.
  9. Git repository does not track personal DBs, evidence, uploads, outputs, or caches,
     while keeping essential source code and AI weights intact, and existing production
     data remains untouched.
"""

from __future__ import annotations

import json
import os
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent


def _copy_minimal_installation(dest_root: Path) -> None:
    """
    Simulates cloning the repository onto a fresh laptop:
    Copies essential backend and frontend code (NO storage/, NO incidents.db).
    """
    shutil.copytree(
        ROOT_DIR / "backend",
        dest_root / "backend",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.db"),
    )
    shutil.copytree(ROOT_DIR / "frontend", dest_root / "frontend")
    shutil.copy2(ROOT_DIR / "run.py", dest_root / "run.py")
    (dest_root / "tests" / "assets").mkdir(parents=True, exist_ok=True)


def _run_in_install(install_root: Path, script_code: str, cwd: Path | None = None) -> str:
    """Executes Python code in a fresh subprocess targeting a specific installation."""
    env = os.environ.copy()
    # Ensure no external env overrides leak into installation isolation tests
    env.pop("SSMS_STORAGE_DIR", None)
    env.pop("SSMS_DB_PATH", None)
    env["PYTHONPATH"] = str(install_root)

    proc = subprocess.run(
        [sys.executable, "-c", script_code],
        cwd=str(cwd or install_root),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise AssertionError(
            f"Subprocess failed (exit={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return proc.stdout.strip()


def test_fresh_install_creates_empty_local_db(tmp_path: Path):
    """1. Fresh installation creates an empty local database with schema and indexes."""
    laptop_a = tmp_path / "laptop_a"
    _copy_minimal_installation(laptop_a)

    assert not (laptop_a / "storage" / "incidents.db").exists()

    out = _run_in_install(
        laptop_a,
        """
import json
from fastapi.testclient import TestClient
from backend.app.main import app, incident_db

client = TestClient(app)
inc_res = client.get('/api/incidents').json()
sess_res = client.get('/api/sessions').json()
per_res = client.get('/api/verified-persons').json()

with incident_db._get_connection() as conn:
    tables = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'").fetchall()]
    indexes = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='index' AND name NOT LIKE 'sqlite_%'").fetchall()]

print(json.dumps({
    "db_path": str(incident_db.db_path),
    "incident_count": inc_res["total_count"],
    "session_count": sess_res["count"],
    "person_count": per_res["count"],
    "tables": sorted(tables),
    "index_count": len(indexes),
}))
""",
    )
    data = json.loads(out.splitlines()[-1])
    expected_db = (laptop_a / "storage" / "incidents.db").resolve()
    assert Path(data["db_path"]).resolve() == expected_db
    assert expected_db.exists()
    assert data["incident_count"] == 0
    assert data["session_count"] == 0
    assert data["person_count"] == 0
    assert data["tables"] == [
        "analysis_sessions",
        "evidence",
        "incidents",
        "person_track_associations",
        "tracks",
        "verified_persons",
    ]
    assert data["index_count"] >= 13


def test_existing_db_persistence_across_restarts(tmp_path: Path):
    """
    2, 3, 4, 5. Restarting an existing installation reuses storage/incidents.db and
    preserves incidents, reviewer notes, sessions, evidence images, verified persons,
    and manual track associations.
    """
    laptop_a = tmp_path / "laptop_a"
    _copy_minimal_installation(laptop_a)

    # First startup: create session, incident + evidence screenshot, review notes, verified person, linkage
    _run_in_install(
        laptop_a,
        """
import numpy as np
from fastapi.testclient import TestClient
from backend.app.main import app, incident_db, incident_detector

client = TestClient(app)

# 1. Create a video/webcam session
incident_db.create_session({
    "id": "ses_laptop_a_01",
    "video_id": "vid_a_01",
    "source_filename": "cam_hallway.mp4",
    "total_frames": 100,
    "fps": 25.0,
    "status": "completed",
})

# 2. Save real evidence image via IncidentDetector
fake_frame = np.full((120, 160, 3), 95, dtype=np.uint8)
ev_rel = incident_detector._save_evidence_screenshot("inc_laptop_a_1", fake_frame)
assert ev_rel == "storage/evidence/inc_laptop_a_1.jpg", f"Unexpected rel path: {ev_rel}"

# 3. Insert incident & review it
incident_db.insert_incident({
    "id": "inc_laptop_a_1",
    "video_id": "vid_a_01",
    "session_id": "ses_laptop_a_01",
    "source_filename": "cam_hallway.mp4",
    "track_id": 7,
    "behaviour_label": "Fight",
    "confidence": 0.91,
    "risk_level": "High",
    "start_frame": 10,
    "end_frame": 25,
    "event_time_sec": 0.4,
    "evidence_image_path": ev_rel,
    "associated_emotion": "Angry",
    "emotion_confidence": 0.77,
})
res_rev = client.patch("/api/incidents/inc_laptop_a_1/review", json={
    "review_status": "reviewed",
    "reviewer_notes": "Confirmed incident in north corridor.",
    "reviewer_name": "Officer Alice",
})
assert res_rev.status_code == 200

# 4. Create verified person & manual track association
res_per = client.post("/api/verified-persons", json={
    "official_id": "STU-1001",
    "full_name": "Alice Tester",
    "role": "student",
    "notes": "Senior year",
})
assert res_per.status_code == 200
person_id = res_per.json()["person_id"]

res_link = client.post("/api/sessions/ses_laptop_a_01/tracks/7/link", json={
    "person_id": person_id,
    "linked_by": "Officer Alice",
    "notes": "Verified via uniform ID badge",
})
assert res_link.status_code == 200
""",
    )

    # Simulated Restart (completely fresh Python process + new TestClient)
    out = _run_in_install(
        laptop_a,
        """
import json
from fastapi.testclient import TestClient
from backend.app.main import app, incident_db

client = TestClient(app)
active_incidents = client.get("/api/incidents").json()
history_incidents = client.get("/api/incidents?status=history").json()
inc_detail = client.get("/api/incidents/inc_laptop_a_1").json()["incident"]
ev_resp = client.get("/api/incidents/inc_laptop_a_1/evidence")
sessions = client.get("/api/sessions").json()
persons = client.get("/api/verified-persons").json()
assoc = incident_db.get_track_person_association("ses_laptop_a_01", 7)

print(json.dumps({
    "active_pending_count": active_incidents["total_count"],
    "incident_count": history_incidents["total_count"],
    "review_status": inc_detail["review_status"],
    "reviewer_notes": inc_detail["reviewer_notes"],
    "reviewed_by": inc_detail["reviewed_by"],
    "has_evidence": inc_detail["has_evidence"],
    "evidence_http_status": ev_resp.status_code,
    "evidence_bytes": len(ev_resp.content),
    "session_count": sessions["count"],
    "person_count": persons["count"],
    "person_name": persons["persons"][0]["full_name"],
    "assoc_official_id": assoc["official_id"] if assoc else None,
    "assoc_linked_by": assoc["linked_by"] if assoc else None,
}))
""",
    )
    res = json.loads(out.splitlines()[-1])
    assert res["active_pending_count"] == 0
    assert res["incident_count"] == 1
    assert res["review_status"] == "reviewed"
    assert res["reviewer_notes"] == "Confirmed incident in north corridor."
    assert res["reviewed_by"] == "Officer Alice"
    assert res["has_evidence"] is True
    assert res["evidence_http_status"] == 200
    assert res["evidence_bytes"] > 100
    assert res["session_count"] == 1
    assert res["person_count"] == 1
    assert res["person_name"] == "Alice Tester"
    assert res["assoc_official_id"] == "STU-1001"
    assert res["assoc_linked_by"] == "Officer Alice"


def test_two_installations_are_completely_independent(tmp_path: Path):
    """
    6 & 7. Two separate installation directories (Laptop A vs Laptop B) create
    independent databases; modifications in Laptop A never affect Laptop B.
    """
    laptop_a = tmp_path / "laptop_a"
    laptop_b = tmp_path / "laptop_b"
    _copy_minimal_installation(laptop_a)
    _copy_minimal_installation(laptop_b)

    # Populate Laptop A
    _run_in_install(
        laptop_a,
        """
import numpy as np
from backend.app.main import incident_db, incident_detector
incident_db.create_session({
    "id": "ses_a_1",
    "video_id": "vid_a",
    "source_filename": "laptop_a_cam.mp4",
    "total_frames": 30,
    "fps": 25.0,
    "status": "completed",
})
ev_rel = incident_detector._save_evidence_screenshot("inc_a_only", np.full((100, 140, 3), 85, dtype=np.uint8))
incident_db.insert_incident({
    "id": "inc_a_only",
    "video_id": "vid_a",
    "session_id": "ses_a_1",
    "source_filename": "laptop_a_cam.mp4",
    "track_id": 1,
    "behaviour_label": "Fight",
    "confidence": 0.90,
    "risk_level": "High",
    "start_frame": 1,
    "end_frame": 10,
    "event_time_sec": 0.2,
    "evidence_image_path": ev_rel,
})
incident_db.create_verified_person({
    "official_id": "A-001",
    "full_name": "Student Laptop A",
})
""",
    )

    # Laptop B starts clean and records its own data
    out_b_initial = _run_in_install(
        laptop_b,
        """
import json
import numpy as np
from fastapi.testclient import TestClient
from backend.app.main import app, incident_db, incident_detector

client = TestClient(app)
assert client.get("/api/incidents").json()["total_count"] == 0
assert client.get("/api/sessions").json()["count"] == 0
assert client.get("/api/verified-persons").json()["count"] == 0

incident_db.create_session({
    "id": "ses_b_1",
    "video_id": "vid_b",
    "source_filename": "laptop_b_cam.mp4",
    "total_frames": 45,
    "fps": 25.0,
    "status": "completed",
})
ev_rel = incident_detector._save_evidence_screenshot("inc_b_only", np.full((100, 140, 3), 115, dtype=np.uint8))
incident_db.insert_incident({
    "id": "inc_b_only",
    "video_id": "vid_b",
    "session_id": "ses_b_1",
    "source_filename": "laptop_b_cam.mp4",
    "track_id": 2,
    "behaviour_label": "Fall",
    "confidence": 0.88,
    "risk_level": "High",
    "start_frame": 5,
    "end_frame": 15,
    "event_time_sec": 0.5,
    "evidence_image_path": ev_rel,
})
incident_db.create_verified_person({
    "official_id": "B-002",
    "full_name": "Student Laptop B",
})

print(json.dumps({
    "b_db": str(incident_db.db_path),
    "b_incidents": [r["id"] for r in client.get("/api/incidents").json()["incidents"]],
}))
""",
    )
    b_res = json.loads(out_b_initial.splitlines()[-1])
    assert Path(b_res["b_db"]).resolve() == (laptop_b / "storage" / "incidents.db").resolve()
    assert b_res["b_incidents"] == ["inc_b_only"]

    # Mutate/delete Laptop A's incident and assert Laptop B is untouched
    _run_in_install(
        laptop_a,
        """
from backend.app.main import incident_db
deleted = incident_db.delete_incident("inc_a_only")
assert deleted is True
rows, total = incident_db.list_incidents()
assert total == 0
""",
    )

    out_b_after = _run_in_install(
        laptop_b,
        """
import json
from backend.app.main import incident_db
rows, total = incident_db.list_incidents()
persons = incident_db.list_verified_persons()
print(json.dumps({
    "b_total": total,
    "b_ids": [r["id"] for r in rows],
    "b_persons": [p["official_id"] for p in persons],
}))
""",
    )
    b_after = json.loads(out_b_after.splitlines()[-1])
    assert b_after["b_total"] == 1
    assert b_after["b_ids"] == ["inc_b_only"]
    assert b_after["b_persons"] == ["B-002"]


def test_cwd_change_does_not_create_duplicate_db(tmp_path: Path):
    """8. Changing terminal CWD never spawns stray storage/incidents.db files."""
    laptop_a = tmp_path / "laptop_a"
    other_cwd = tmp_path / "arbitrary_terminal_dir"
    other_cwd.mkdir(parents=True, exist_ok=True)
    _copy_minimal_installation(laptop_a)

    # First write from inside laptop_a
    _run_in_install(
        laptop_a,
        """
from backend.app.main import incident_db
incident_db.create_session({
    "id": "ses_cwd_test",
    "video_id": "vid_cwd",
    "source_filename": "cwd.mp4",
    "total_frames": 10,
    "fps": 25.0,
    "status": "completed",
})
""",
        cwd=laptop_a,
    )

    # Run from a completely different working directory AND even pass relative "storage/incidents.db"
    out = _run_in_install(
        laptop_a,
        """
import json
from backend.app.main import incident_db
from backend.app.services.incident_service import IncidentDatabase

db_default = IncidentDatabase()
db_rel = IncidentDatabase("storage/incidents.db")
sessions = incident_db.list_sessions()

print(json.dumps({
    "main_db": str(incident_db.db_path),
    "default_db": str(db_default.db_path),
    "rel_db": str(db_rel.db_path),
    "session_ids": [s["id"] for s in sessions],
}))
""",
        cwd=other_cwd,
    )
    res = json.loads(out.splitlines()[-1])
    expected_db = (laptop_a / "storage" / "incidents.db").resolve()
    assert Path(res["main_db"]).resolve() == expected_db
    assert Path(res["default_db"]).resolve() == expected_db
    assert Path(res["rel_db"]).resolve() == expected_db
    assert res["session_ids"] == ["ses_cwd_test"]
    assert not (other_cwd / "storage").exists()
    assert not (other_cwd / "incidents.db").exists()


def test_git_does_not_track_personal_db_or_runtime_files():
    """
    9. Verify Git index does not track personal incidents.db, generated uploads/outputs/evidence,
    or cache files, while preserving existing local production DB intact.
    """
    proc = subprocess.run(
        ["git", "-C", str(ROOT_DIR), "ls-files"],
        capture_output=True,
        text=True,
        check=True,
    )
    tracked_files = proc.stdout.splitlines()

    forbidden_tracked = [
        f for f in tracked_files
        if (
            f.endswith((".db", ".db-wal", ".db-shm", ".db-journal", ".sqlite", ".sqlite3", ".pyc"))
            or "__pycache__/" in f
            or (f.startswith("storage/") and not f.endswith("/.gitkeep"))
        )
    ]
    assert forbidden_tracked == [], f"Runtime/DB files still tracked by Git: {forbidden_tracked}"

    # Verify essential source code and AI weights remain tracked
    assert "backend/app/main.py" in tracked_files
    assert "backend/app/services/incident_service.py" in tracked_files
    assert "run.py" in tracked_files
    assert any(f.startswith("weights/") for f in tracked_files), "AI weights should remain tracked!"

    # Verify existing local production database on this developer laptop was NOT wiped
    prod_db = ROOT_DIR / "storage" / "incidents.db"
    assert prod_db.exists(), "Existing local database was deleted!"
    conn = sqlite3.connect(str(prod_db))
    try:
        inc_count = conn.execute("SELECT COUNT(*) FROM incidents").fetchone()[0]
        sess_count = conn.execute("SELECT COUNT(*) FROM analysis_sessions").fetchone()[0]
        assert inc_count >= 38, f"Existing incidents missing! Found {inc_count}"
        assert sess_count >= 56, f"Existing sessions missing! Found {sess_count}"
    finally:
        conn.close()

