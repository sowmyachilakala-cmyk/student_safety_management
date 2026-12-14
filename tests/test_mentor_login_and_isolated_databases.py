"""
Multi-Mentor Authentication & Isolated Database Verification Test Suite
------------------------------------------------------------------------
Implements end-to-end tests for all 10 required scenarios:
 1. Register Mentor A for Section A.
 2. Register Mentor B for Section B.
 3. Verify that both receive separate, empty databases.
 4. Verify that registering another mentor for Section A is rejected.
 5. Log in as Mentor A and generate an incident with evidence.
 6. Log out and log in as Mentor B. Verify that Mentor A's incident and evidence are not visible.
 7. Generate separate data as Mentor B.
 8. Log back in as Mentor A and verify that only Mentor A's data appears.
 9. Restart the application and verify that both mentors' data remains intact.
 10. Verify that unauthorized API requests cannot access another mentor's data.
"""

from __future__ import annotations

import sys
import os
import shutil
import tempfile
import time
import uuid
from pathlib import Path
import pytest
from fastapi.testclient import TestClient

# Ensure installation root on sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.app.config import STORAGE_DIR, ASSETS_DIR
from backend.app.services.auth_service import UserManager, user_manager
from backend.app.services.mentor_storage import MentorStorageManager, mentor_storage_mgr
from backend.app.main import app


@pytest.fixture(scope="module")
def isolated_test_env():
    """Provisions an isolated test sandbox for users.db and mentor storage."""
    os.environ.pop("SSMS_ANONYMOUS_ACCESS", None)
    temp_dir = tempfile.mkdtemp(prefix="ssms_test_mentors_")
    test_root = Path(temp_dir)
    test_users_db = test_root / "users.db"
    test_mentors_dir = test_root / "mentors"

    # Backup original managers
    orig_um = user_manager
    orig_sm = mentor_storage_mgr

    # Instantiate test managers
    test_sm = MentorStorageManager(base_mentors_dir=test_mentors_dir)
    test_um = UserManager(db_path=test_users_db)

    # Patch modules
    import backend.app.services.auth_service as auth_mod
    import backend.app.services.mentor_storage as storage_mod
    import backend.app.main as main_mod

    auth_mod.user_manager = test_um
    auth_mod.mentor_storage_mgr = test_sm
    storage_mod.mentor_storage_mgr = test_sm
    main_mod.user_manager = test_um
    main_mod.mentor_storage_mgr = test_sm

    client = TestClient(app)

    yield {
        "client": client,
        "test_root": test_root,
        "users_db": test_users_db,
        "mentors_dir": test_mentors_dir,
        "um": test_um,
        "sm": test_sm,
    }

    # Teardown
    auth_mod.user_manager = orig_um
    auth_mod.mentor_storage_mgr = orig_sm
    storage_mod.mentor_storage_mgr = orig_sm
    main_mod.user_manager = orig_um
    main_mod.mentor_storage_mgr = orig_sm

    shutil.rmtree(temp_dir, ignore_errors=True)


def test_1_and_2_register_mentor_a_and_b(isolated_test_env):
    """Test 1 & 2: Register Mentor A (Section A) and Mentor B (Section B)."""
    client: TestClient = isolated_test_env["client"]

    print("\n[Step 1] Registering Mentor A for Section A...")
    res_a = client.post("/api/auth/register", json={
        "name": "Dr. Alice Smith",
        "email": "alice.smith@school.edu",
        "password": "Password123",
        "confirm_password": "Password123",
        "class_section": "Section 10-A"
    })
    assert res_a.status_code == 200, f"Registration A failed: {res_a.text}"
    data_a = res_a.json()
    assert data_a["success"] is True
    assert data_a["mentor"]["name"] == "Dr. Alice Smith"
    assert data_a["mentor"]["class_section"] == "Section 10-A"
    assert "ssms_session" in res_a.cookies or "session_token" in data_a
    token_a = data_a["session_token"]
    print("  --> Mentor A registered successfully.")

    print("\n[Step 2] Registering Mentor B for Section B...")
    res_b = client.post("/api/auth/register", json={
        "name": "Prof. Bob Miller",
        "email": "bob.miller@school.edu",
        "password": "SecurePassword456",
        "confirm_password": "SecurePassword456",
        "class_section": "Section 10-B"
    })
    assert res_b.status_code == 200, f"Registration B failed: {res_b.text}"
    data_b = res_b.json()
    assert data_b["success"] is True
    assert data_b["mentor"]["name"] == "Prof. Bob Miller"
    assert data_b["mentor"]["class_section"] == "Section 10-B"
    token_b = data_b["session_token"]
    print("  --> Mentor B registered successfully.")


def test_3_verify_separate_empty_databases(isolated_test_env):
    """Test 3: Verify that Mentor A and Mentor B receive separate, empty databases."""
    um: UserManager = isolated_test_env["um"]
    sm: MentorStorageManager = isolated_test_env["sm"]

    mA = um.authenticate_mentor("alice.smith@school.edu", "Password123")
    mB = um.authenticate_mentor("bob.miller@school.edu", "SecurePassword456")

    envA = sm.get_mentor_environment(mA)
    envB = sm.get_mentor_environment(mB)

    # Completely different storage directories
    assert envA.storage_dir != envB.storage_dir
    assert envA.db_path != envB.db_path
    assert envA.evidence_dir != envB.evidence_dir

    # Both databases exist on disk
    assert envA.db_path.is_file()
    assert envB.db_path.is_file()

    # Both databases must start completely empty (0 incidents, 0 sessions)
    rows_a, count_a = envA.incident_db.list_incidents()
    rows_b, count_b = envB.incident_db.list_incidents()

    assert count_a == 0 and len(rows_a) == 0, f"Mentor A DB not empty: {count_a}"
    assert count_b == 0 and len(rows_b) == 0, f"Mentor B DB not empty: {count_b}"

    sess_a = envA.incident_db.list_sessions()
    sess_b = envB.incident_db.list_sessions()
    assert len(sess_a) == 0
    assert len(sess_b) == 0

    print("  --> [PASS] Verified separate, isolated, and completely empty databases for Mentor A & B.")


def test_4_reject_duplicate_class_section_and_email(isolated_test_env):
    """Test 4: Verify that registering another mentor for Section A or existing email is rejected."""
    client: TestClient = isolated_test_env["client"]

    print("\n[Step 4a] Attempting duplicate Section A registration (case-insensitive)...")
    res_dup_sec = client.post("/api/auth/register", json={
        "name": "Intruder Charles",
        "email": "charles@school.edu",
        "password": "Password789",
        "confirm_password": "Password789",
        "class_section": "section 10-a"  # lowercase of Section 10-A
    })
    assert res_dup_sec.status_code == 400
    assert "already has a registered mentor" in res_dup_sec.json()["detail"]
    print("  --> [PASS] Duplicate class/section registration correctly rejected.")

    print("\n[Step 4b] Attempting duplicate email registration...")
    res_dup_email = client.post("/api/auth/register", json={
        "name": "Different Name",
        "email": "ALICE.SMITH@SCHOOL.EDU",  # uppercase of existing email
        "password": "Password789",
        "confirm_password": "Password789",
        "class_section": "Section 10-C"
    })
    assert res_dup_email.status_code == 400
    assert "already registered" in res_dup_email.json()["detail"].lower()
    print("  --> [PASS] Duplicate email registration correctly rejected.")


def test_5_mentor_a_login_and_generate_incident(isolated_test_env):
    """Test 5: Log in as Mentor A and generate an incident with evidence."""
    client: TestClient = isolated_test_env["client"]
    sm: MentorStorageManager = isolated_test_env["sm"]
    um: UserManager = isolated_test_env["um"]

    # 1. Log in as Mentor A
    res_login = client.post("/api/auth/login", json={
        "email": "alice.smith@school.edu",
        "password": "Password123"
    })
    assert res_login.status_code == 200
    token_a = res_login.json()["session_token"]
    headers_a = {"Authorization": f"Bearer {token_a}"}

    # Verify /api/auth/me reflects Mentor A
    res_me = client.get("/api/auth/me", headers=headers_a)
    assert res_me.status_code == 200
    assert res_me.json()["mentor"]["name"] == "Dr. Alice Smith"
    assert res_me.json()["mentor"]["class_section"] == "Section 10-A"

    # 2. Ingest sample video into Mentor A's isolated storage
    res_sample = client.post("/api/use-sample/test_person_tracking_35f.mp4", headers=headers_a)
    assert res_sample.status_code == 200
    vid_meta = res_sample.json()
    video_id_a = vid_meta["video_id"]

    # 3. Insert a validated incident directly with an evidence screenshot in Mentor A's environment
    mA = um.authenticate_mentor("alice.smith@school.edu", "Password123")
    envA = sm.get_mentor_environment(mA)

    # Create session
    ses_id = envA.incident_db.create_session({
        "video_id": video_id_a,
        "source_filename": "test_person_tracking_35f.mp4",
        "total_frames": 35,
        "fps": 25.0,
    })

    # Create dummy decodable evidence image in Mentor A's evidence directory
    import cv2
    import numpy as np

    ev_filename = f"inc_alice_{video_id_a}_10.jpg"
    ev_path = envA.evidence_dir / ev_filename
    cv2.imwrite(str(ev_path), np.zeros((20, 20, 3), dtype=np.uint8))

    # Insert incident with evidence
    inc_id_a = f"inc_a_{uuid.uuid4().hex[:8]}"
    envA.incident_db.insert_incident({
        "id": inc_id_a,
        "video_id": video_id_a,
        "source_filename": "test_person_tracking_35f.mp4",
        "track_id": 1,
        "behaviour_label": "Fight",
        "confidence": 0.94,
        "risk_level": "high",
        "start_frame": 10,
        "end_frame": 20,
        "event_time_sec": 0.4,
        "session_id": ses_id,
        "evidence_image_path": str(ev_path),
    })

    # Verify incident is visible in Mentor A's queries
    res_inc_a = client.get("/api/incidents", headers=headers_a)
    assert res_inc_a.status_code == 200
    items_a = res_inc_a.json()["incidents"]
    assert len(items_a) == 1
    assert items_a[0]["id"] == inc_id_a

    isolated_test_env["inc_id_a"] = inc_id_a
    isolated_test_env["video_id_a"] = video_id_a
    print(f"  --> [PASS] Mentor A generated incident '{inc_id_a}' with evidence screenshot.")


def test_6_mentor_b_isolated_cannot_see_mentor_a_data(isolated_test_env):
    """Test 6: Log out and log in as Mentor B. Verify Mentor A's incident and evidence are NOT visible."""
    client: TestClient = isolated_test_env["client"]
    inc_id_a = isolated_test_env["inc_id_a"]
    video_id_a = isolated_test_env["video_id_a"]

    # Log in as Mentor B
    res_login_b = client.post("/api/auth/login", json={
        "email": "bob.miller@school.edu",
        "password": "SecurePassword456"
    })
    assert res_login_b.status_code == 200
    token_b = res_login_b.json()["session_token"]
    headers_b = {"Authorization": f"Bearer {token_b}"}

    # Verify Mentor B profile
    res_me_b = client.get("/api/auth/me", headers=headers_b)
    assert res_me_b.status_code == 200
    assert res_me_b.json()["mentor"]["name"] == "Prof. Bob Miller"

    # 1. Mentor B incident list must be EMPTY
    res_inc_b = client.get("/api/incidents", headers=headers_b)
    assert res_inc_b.status_code == 200
    items_b = res_inc_b.json()["incidents"]
    assert len(items_b) == 0, f"Mentor B saw incidents: {items_b}"
    print("  --> [PASS] Mentor B incidents list is completely empty.")

    # 2. Mentor B attempting to fetch Mentor A's incident by ID must return 404
    res_fetch_foreign = client.get(f"/api/incidents/{inc_id_a}", headers=headers_b)
    assert res_fetch_foreign.status_code == 404
    print("  --> [PASS] Mentor B blocked from accessing Mentor A's incident ID (404).")

    # 3. Mentor B attempting to stream Mentor A's evidence must return 404
    res_fetch_evidence = client.get(f"/api/incidents/{inc_id_a}/evidence", headers=headers_b)
    assert res_fetch_evidence.status_code == 404
    print("  --> [PASS] Mentor B blocked from streaming Mentor A's evidence (404).")

    # 4. Mentor B attempting to access Mentor A's uploaded video must return 404
    res_fetch_video = client.get(f"/api/video/{video_id_a}/input", headers=headers_b)
    assert res_fetch_video.status_code == 404
    print("  --> [PASS] Mentor B blocked from accessing Mentor A's uploaded video (404).")


def test_7_generate_separate_data_for_mentor_b(isolated_test_env):
    """Test 7: Generate separate data as Mentor B."""
    client: TestClient = isolated_test_env["client"]
    sm: MentorStorageManager = isolated_test_env["sm"]
    um: UserManager = isolated_test_env["um"]

    res_login_b = client.post("/api/auth/login", json={
        "email": "bob.miller@school.edu",
        "password": "SecurePassword456"
    })
    token_b = res_login_b.json()["session_token"]
    headers_b = {"Authorization": f"Bearer {token_b}"}

    # Ingest separate video for Mentor B
    res_sample = client.post("/api/use-sample/test_person_tracking_35f.mp4", headers=headers_b)
    assert res_sample.status_code == 200
    video_id_b = res_sample.json()["video_id"]

    mB = um.authenticate_mentor("bob.miller@school.edu", "SecurePassword456")
    envB = sm.get_mentor_environment(mB)

    ses_id_b = envB.incident_db.create_session({
        "video_id": video_id_b,
        "source_filename": "test_person_tracking_35f.mp4",
        "total_frames": 35,
        "fps": 25.0,
    })

    # Evidence for Mentor B
    import cv2
    import numpy as np

    ev_filename_b = f"inc_bob_{video_id_b}_15.jpg"
    ev_path_b = envB.evidence_dir / ev_filename_b
    cv2.imwrite(str(ev_path_b), np.zeros((20, 20, 3), dtype=np.uint8))

    inc_id_b = f"inc_b_{uuid.uuid4().hex[:8]}"
    envB.incident_db.insert_incident({
        "id": inc_id_b,
        "video_id": video_id_b,
        "source_filename": "test_person_tracking_35f.mp4",
        "track_id": 2,
        "behaviour_label": "Fall",
        "confidence": 0.88,
        "risk_level": "high",
        "start_frame": 15,
        "end_frame": 25,
        "event_time_sec": 0.6,
        "session_id": ses_id_b,
        "evidence_image_path": str(ev_path_b),
    })

    # Verify Mentor B sees ONLY their incident
    res_inc_b = client.get("/api/incidents", headers=headers_b)
    assert res_inc_b.status_code == 200
    items_b = res_inc_b.json()["incidents"]
    assert len(items_b) == 1
    assert items_b[0]["id"] == inc_id_b
    assert items_b[0]["behaviour_label"] == "Fall"

    isolated_test_env["inc_id_b"] = inc_id_b
    print(f"  --> [PASS] Mentor B generated isolated incident '{inc_id_b}'.")


def test_8_switch_back_to_mentor_a_and_verify_data(isolated_test_env):
    """Test 8: Log back in as Mentor A and verify that only Mentor A's data appears."""
    client: TestClient = isolated_test_env["client"]
    inc_id_a = isolated_test_env["inc_id_a"]
    inc_id_b = isolated_test_env["inc_id_b"]

    res_login_a = client.post("/api/auth/login", json={
        "email": "alice.smith@school.edu",
        "password": "Password123"
    })
    token_a = res_login_a.json()["session_token"]
    headers_a = {"Authorization": f"Bearer {token_a}"}

    # Mentor A queries incidents
    res_inc_a = client.get("/api/incidents", headers=headers_a)
    assert res_inc_a.status_code == 200
    items_a = res_inc_a.json()["incidents"]
    assert len(items_a) == 1
    assert items_a[0]["id"] == inc_id_a
    assert items_a[0]["behaviour_label"] == "Fight"

    # Mentor A attempting to access Mentor B's incident must return 404
    res_b_from_a = client.get(f"/api/incidents/{inc_id_b}", headers=headers_a)
    assert res_b_from_a.status_code == 404
    print("  --> [PASS] Logged back in as Mentor A: sees only Mentor A's data, Mentor B's data is inaccessible.")


def test_9_restart_application_persistence(isolated_test_env):
    """Test 9: Simulate restarting the application; verify both mentors' databases remain intact."""
    test_users_db = isolated_test_env["users_db"]
    test_mentors_dir = isolated_test_env["mentors_dir"]
    inc_id_a = isolated_test_env["inc_id_a"]
    inc_id_b = isolated_test_env["inc_id_b"]

    # Clear memory caches to simulate full process termination
    isolated_test_env["sm"].clear_cache()

    # Re-initialize new manager instances pointing to the persisted on-disk files
    restarted_sm = MentorStorageManager(base_mentors_dir=test_mentors_dir)
    restarted_um = UserManager(db_path=test_users_db)

    # Patch active singletons
    import backend.app.services.auth_service as auth_mod
    import backend.app.services.mentor_storage as storage_mod
    import backend.app.main as main_mod

    auth_mod.user_manager = restarted_um
    auth_mod.mentor_storage_mgr = restarted_sm
    storage_mod.mentor_storage_mgr = restarted_sm
    main_mod.user_manager = restarted_um
    main_mod.mentor_storage_mgr = restarted_sm

    client = TestClient(app)

    # 1. Verify Mentor A can still log in and view their data
    res_login_a = client.post("/api/auth/login", json={
        "email": "alice.smith@school.edu",
        "password": "Password123"
    })
    assert res_login_a.status_code == 200
    token_a = res_login_a.json()["session_token"]
    res_inc_a = client.get("/api/incidents", headers={"Authorization": f"Bearer {token_a}"})
    assert res_inc_a.status_code == 200
    assert len(res_inc_a.json()["incidents"]) == 1
    assert res_inc_a.json()["incidents"][0]["id"] == inc_id_a

    # 2. Verify Mentor B can still log in and view their data
    res_login_b = client.post("/api/auth/login", json={
        "email": "bob.miller@school.edu",
        "password": "SecurePassword456"
    })
    assert res_login_b.status_code == 200
    token_b = res_login_b.json()["session_token"]
    res_inc_b = client.get("/api/incidents", headers={"Authorization": f"Bearer {token_b}"})
    assert res_inc_b.status_code == 200
    assert len(res_inc_b.json()["incidents"]) == 1
    assert res_inc_b.json()["incidents"][0]["id"] == inc_id_b

    print("  --> [PASS] Application restart simulated: both mentors' databases and records 100% preserved.")


def test_10_unauthorized_api_requests_rejected(isolated_test_env):
    """Test 10: Verify that unauthorized API requests are strictly rejected with HTTP 401."""
    client: TestClient = isolated_test_env["client"]
    client.cookies.clear()  # Clear cookies from preceding authenticated tests
    inc_id_a = isolated_test_env["inc_id_a"]

    # 1. No credentials at all
    res_no_auth = client.get("/api/incidents")
    assert res_no_auth.status_code == 401
    assert "Authentication required" in res_no_auth.json()["detail"]

    # 2. Invalid session token
    res_bad_token = client.get(
        "/api/incidents",
        headers={"Authorization": "Bearer fake_token_abc_123"}
    )
    assert res_bad_token.status_code == 401

    # 3. Unauthorized access to specific incident
    res_unauth_inc = client.get(f"/api/incidents/{inc_id_a}")
    assert res_unauth_inc.status_code == 401

    # 4. Unauthorized upload attempt
    res_unauth_upload = client.post("/api/use-sample/test_person_tracking_35f.mp4")
    assert res_unauth_upload.status_code == 401

    # 5. Public endpoints remain accessible without auth
    res_health = client.get("/api/health")
    assert res_health.status_code == 200

    res_samples = client.get("/api/sample-videos")
    assert res_samples.status_code == 200

    print("  --> [PASS] Protected APIs strictly reject unauthenticated requests with HTTP 401.")
