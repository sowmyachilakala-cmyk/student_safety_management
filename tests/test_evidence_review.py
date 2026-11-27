"""
Evidence-Based Incident Review Verification Suite
-------------------------------------------------
Verifies all backend, security, database, API, and frontend requirements for
evidence-backed incident review:
  1. Incident with valid evidence appears.
  2. Incident without an evidence record does not appear.
  3. Incident with a missing screenshot does not appear.
  4. Incident with an empty or corrupted screenshot does not appear.
  5. Incident with an invalid or traversal path is rejected.
  6. Incident with multiple screenshots appears only once (with all valid items).
  7. Valid incident can be reviewed and linked successfully.
  8. No-evidence / invalid-evidence incident cannot be reviewed or linked via API.
  9. Historical incident records are never deleted or auto-dismissed.
 10. Frontend evidence-review section is collapsed/hidden until clicked.
 11. Refresh updates the displayed evidence-backed incidents.
 12. Existing video-upload and webcam endpoints remain intact.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import textwrap
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.app import config as app_config
from backend.app import main as app_main
from backend.app.services.incident_service import IncidentDatabase, IncidentDetector


def _write_valid_jpeg(path: Path, color=(40, 120, 220)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = np.full((64, 96, 3), color, dtype=np.uint8)
    ok = cv2.imwrite(str(path), img)
    assert ok and path.exists() and path.stat().st_size > 0


def _write_valid_png(path: Path, color=(20, 190, 90)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = np.full((64, 96, 3), color, dtype=np.uint8)
    ok = cv2.imwrite(str(path), img)
    assert ok and path.exists() and path.stat().st_size > 0


@pytest.fixture()
def isolated_app(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """
    Provides an isolated FastAPI TestClient + SQLite DB + storage folders under tmp_path
    so production storage/incidents.db and storage/evidence/* are never touched.
    """
    storage_dir = tmp_path / "storage"
    ev_dir = storage_dir / "evidence"
    up_dir = storage_dir / "uploads"
    out_dir = storage_dir / "outputs"
    for d in (storage_dir, ev_dir, up_dir, out_dir):
        d.mkdir(parents=True, exist_ok=True)

    db_path = storage_dir / "incidents.db"
    isolated_db = IncidentDatabase(db_path=db_path, evidence_dir=ev_dir)
    isolated_detector = IncidentDetector(db=isolated_db, evidence_dir=ev_dir)

    monkeypatch.setattr(app_config, "STORAGE_DIR", storage_dir)
    monkeypatch.setattr(app_config, "EVIDENCE_DIR", ev_dir)
    monkeypatch.setattr(app_config, "UPLOAD_DIR", up_dir)
    monkeypatch.setattr(app_config, "OUTPUT_DIR", out_dir)
    monkeypatch.setattr(app_config, "DB_PATH", db_path)

    monkeypatch.setattr(app_main, "STORAGE_DIR", storage_dir)
    monkeypatch.setattr(app_main, "EVIDENCE_DIR", ev_dir)
    monkeypatch.setattr(app_main, "UPLOAD_DIR", up_dir)
    monkeypatch.setattr(app_main, "OUTPUT_DIR", out_dir)
    monkeypatch.setattr(app_main, "DB_PATH", db_path)
    monkeypatch.setattr(app_main, "incident_db", isolated_db)
    monkeypatch.setattr(app_main, "incident_detector", isolated_detector)

    client = TestClient(app_main.app)
    return {
        "client": client,
        "db": isolated_db,
        "detector": isolated_detector,
        "storage_dir": storage_dir,
        "evidence_dir": ev_dir,
        "upload_dir": up_dir,
        "db_path": db_path,
    }


def _seed_diverse_incidents(env):
    db: IncidentDatabase = env["db"]
    ev_dir: Path = env["evidence_dir"]
    up_dir: Path = env["upload_dir"]

    db.create_session({
        "id": "ses_ev_test",
        "video_id": "vid_ev_01",
        "source_filename": "hallway_cam.mp4",
        "total_frames": 200,
        "fps": 25.0,
        "status": "completed",
    })

    # 1. Valid evidence via evidence table + matching column
    _write_valid_jpeg(ev_dir / "inc_valid.jpg")
    db.insert_incident({
        "id": "inc_valid",
        "video_id": "vid_ev_01",
        "session_id": "ses_ev_test",
        "source_filename": "hallway_cam.mp4",
        "track_id": 1,
        "behaviour_label": "Fight",
        "confidence": 0.94,
        "risk_level": "High",
        "start_frame": 10,
        "end_frame": 25,
        "event_time_sec": 0.4,
        "evidence_image_path": "storage/evidence/inc_valid.jpg",
        "associated_emotion": "Angry",
        "emotion_confidence": 0.81,
    })

    # 2. Valid legacy-column-only incident (NO row in evidence table)
    _write_valid_png(ev_dir / "inc_legacy.png")
    with db._get_connection() as conn:
        conn.execute(
            """
            INSERT INTO incidents (
                id, video_id, source_filename, track_id, behaviour_label,
                confidence, risk_level, start_frame, end_frame, event_time_sec,
                evidence_image_path, associated_emotion, emotion_confidence,
                review_status, reviewer_notes, created_at, updated_at, session_id
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            (
                "inc_legacy", "vid_ev_01", "legacy_cam.mp4", 2, "Fall",
                0.86, "High", 30, 42, 1.2,
                "storage/evidence/inc_legacy.png", "Neutral", 0.55,
                "pending", "", 1700000100.0, 1700000100.0, "ses_ev_test",
            ),
        )
        conn.commit()

    # 3. Multiple valid screenshots for ONE incident (must NOT duplicate incident)
    _write_valid_jpeg(ev_dir / "inc_multi_1.jpg", color=(10, 80, 200))
    _write_valid_jpeg(ev_dir / "inc_multi_2.jpg", color=(200, 80, 10))
    db.insert_incident({
        "id": "inc_multi",
        "video_id": "vid_ev_01",
        "session_id": "ses_ev_test",
        "source_filename": "hallway_cam.mp4",
        "track_id": 3,
        "behaviour_label": "Fight",
        "confidence": 0.91,
        "risk_level": "High",
        "start_frame": 50,
        "end_frame": 80,
        "event_time_sec": 2.0,
        "evidence_image_path": "storage/evidence/inc_multi_1.jpg",
    })
    db.insert_evidence({
        "id": "ev_inc_multi_2",
        "incident_id": "inc_multi",
        "session_id": "ses_ev_test",
        "frame_idx": 65,
        "timestamp_sec": 2.6,
        "file_path": "storage/evidence/inc_multi_2.jpg",
    })

    # 4. No evidence record at all (legacy pre-upgrade row must stay preserved, never reviewable)
    db.insert_incident({
        "id": "inc_no_ev",
        "video_id": "vid_ev_01",
        "session_id": "ses_ev_test",
        "source_filename": "hallway_cam.mp4",
        "track_id": 4,
        "behaviour_label": "Fall",
        "confidence": 0.83,
        "risk_level": "High",
        "start_frame": 90,
        "end_frame": 98,
        "event_time_sec": 3.6,
        "evidence_image_path": None,
        "review_status": "pending",
        "reviewer_notes": "Preserved historical note",
    }, require_valid_evidence=False)

    # 5. Missing screenshot file on disk (simulated legacy row)
    db.insert_incident({
        "id": "inc_missing",
        "video_id": "vid_ev_01",
        "session_id": "ses_ev_test",
        "source_filename": "hallway_cam.mp4",
        "track_id": 5,
        "behaviour_label": "Fight",
        "confidence": 0.88,
        "risk_level": "High",
        "start_frame": 100,
        "end_frame": 110,
        "event_time_sec": 4.0,
        "evidence_image_path": "storage/evidence/does_not_exist.jpg",
    }, require_valid_evidence=False)

    # 6. Empty 0-byte file (simulated legacy row)
    (ev_dir / "inc_empty.jpg").write_bytes(b"")
    db.insert_incident({
        "id": "inc_empty",
        "video_id": "vid_ev_01",
        "session_id": "ses_ev_test",
        "source_filename": "hallway_cam.mp4",
        "track_id": 6,
        "behaviour_label": "Fight",
        "confidence": 0.80,
        "risk_level": "High",
        "start_frame": 115,
        "end_frame": 120,
        "event_time_sec": 4.6,
        "evidence_image_path": "storage/evidence/inc_empty.jpg",
    }, require_valid_evidence=False)

    # 7. Corrupted text file pretending to be JPEG (simulated legacy row)
    (ev_dir / "inc_corrupt_text.jpg").write_text("NOT A JPEG FILE", encoding="utf-8")
    db.insert_incident({
        "id": "inc_corrupt_text",
        "video_id": "vid_ev_01",
        "session_id": "ses_ev_test",
        "source_filename": "hallway_cam.mp4",
        "track_id": 7,
        "behaviour_label": "Fall",
        "confidence": 0.82,
        "risk_level": "High",
        "start_frame": 125,
        "end_frame": 135,
        "event_time_sec": 5.0,
        "evidence_image_path": "storage/evidence/inc_corrupt_text.jpg",
    }, require_valid_evidence=False)

    # 8. Truncated/corrupted JPEG bytes (simulated legacy row)
    valid_bytes = (ev_dir / "inc_valid.jpg").read_bytes()
    (ev_dir / "inc_corrupt_trunc.jpg").write_bytes(valid_bytes[: max(40, len(valid_bytes) // 2)])
    db.insert_incident({
        "id": "inc_corrupt_trunc",
        "video_id": "vid_ev_01",
        "session_id": "ses_ev_test",
        "source_filename": "hallway_cam.mp4",
        "track_id": 8,
        "behaviour_label": "Fight",
        "confidence": 0.84,
        "risk_level": "High",
        "start_frame": 140,
        "end_frame": 150,
        "event_time_sec": 5.6,
        "evidence_image_path": "storage/evidence/inc_corrupt_trunc.jpg",
    }, require_valid_evidence=False)

    # 9 & 10. Path traversal and valid image placed outside evidence_dir (in uploads/)
    _write_valid_jpeg(up_dir / "outside_valid.jpg")
    db.insert_incident({
        "id": "inc_traversal",
        "video_id": "vid_ev_01",
        "session_id": "ses_ev_test",
        "source_filename": "hallway_cam.mp4",
        "track_id": 9,
        "behaviour_label": "Fight",
        "confidence": 0.87,
        "risk_level": "High",
        "start_frame": 155,
        "end_frame": 165,
        "event_time_sec": 6.2,
        "evidence_image_path": "../../storage/uploads/outside_valid.jpg",
    }, require_valid_evidence=False)
    db.insert_incident({
        "id": "inc_outside",
        "video_id": "vid_ev_01",
        "session_id": "ses_ev_test",
        "source_filename": "hallway_cam.mp4",
        "track_id": 10,
        "behaviour_label": "Fall",
        "confidence": 0.89,
        "risk_level": "High",
        "start_frame": 170,
        "end_frame": 180,
        "event_time_sec": 6.8,
        "evidence_image_path": "storage/uploads/outside_valid.jpg",
    }, require_valid_evidence=False)


def test_evidence_eligibility_dedup_security_and_archive(isolated_app):
    """Checks 1, 2, 3, 4, 5, 6, 9."""
    _seed_diverse_incidents(isolated_app)
    client: TestClient = isolated_app["client"]

    # 1. Dedicated evidence-review endpoint returns ONLY valid evidence-backed incidents
    res = client.get("/api/incidents/evidence-review")
    assert res.status_code == 200
    body = res.json()
    assert body["evidence_only"] is True
    assert body["total_count"] == 3
    ids = [i["id"] for i in body["incidents"]]
    assert sorted(ids) == ["inc_legacy", "inc_multi", "inc_valid"]

    # Confirm no incident is duplicated and multi-evidence exposes both items cleanly
    multi = next(i for i in body["incidents"] if i["id"] == "inc_multi")
    assert multi["has_evidence"] is True
    assert multi["evidence_count"] == 2
    assert len(multi["evidence_items"]) == 2
    for ev_item in multi["evidence_items"]:
        ev_img_res = client.get(ev_item["url"])
        assert ev_img_res.status_code == 200
        assert len(ev_img_res.content) > 100

    # Ensure raw local filesystem path is never exposed
    for item in body["incidents"]:
        assert "evidence_image_path" not in item
        assert item["review_eligible"] is True
        assert item["evidence_status"] == "available"

    # 2. Existing /api/incidents with evidence_only=true agrees 100% + pagination works
    p1 = client.get("/api/incidents?evidence_only=true&limit=2&offset=0").json()
    p2 = client.get("/api/incidents?evidence_only=true&limit=2&offset=2").json()
    assert p1["total_count"] == 3 and len(p1["incidents"]) == 2
    assert p2["total_count"] == 3 and len(p2["incidents"]) == 1
    assert {i["id"] for i in p1["incidents"] + p2["incidents"]} == {"inc_valid", "inc_legacy", "inc_multi"}

    # 3. Historical diagnostic query keeps ALL 10 preserved legacy rows when requested explicitly,
    # while default GET /api/incidents returns only active pending valid evidence-backed records
    active_default = client.get("/api/incidents?limit=100").json()
    assert active_default["total_count"] == 3
    hist = client.get("/api/incidents?status=all&evidence_only=false&limit=100").json()
    assert hist["total_count"] == 10
    hist_by_id = {i["id"]: i for i in hist["incidents"]}
    for invalid_id in [
        "inc_no_ev", "inc_missing", "inc_empty",
        "inc_corrupt_text", "inc_corrupt_trunc", "inc_traversal", "inc_outside"
    ]:
        rec = hist_by_id[invalid_id]
        assert rec["has_evidence"] is False
        assert rec["review_eligible"] is False
        assert rec["evidence_status"] == "unavailable"
        assert rec["evidence_url"] is None
        assert rec["review_status"] == "pending"  # never auto-dismissed
        assert client.get(f"/api/incidents/{invalid_id}/evidence").status_code == 404

    assert hist_by_id["inc_no_ev"]["reviewer_notes"] == "Preserved historical note"

    # 4. Summary stats accurately reflect both total and evidence-backed counts
    stats = client.get("/api/incidents/stats/summary").json()["statistics"]
    assert stats["total_incidents"] == 10
    assert stats["evidence_backed_count"] == 3
    assert stats["without_evidence_count"] == 7


def test_review_and_link_enforcement_and_disappearing_file(isolated_app):
    """Checks 3 (dynamic disappearance), 7, 8, 9."""
    _seed_diverse_incidents(isolated_app)
    client: TestClient = isolated_app["client"]
    db: IncidentDatabase = isolated_app["db"]
    ev_dir: Path = isolated_app["evidence_dir"]

    # Register a person for manual linkage checks
    person_id = client.post("/api/verified-persons", json={
        "official_id": "STU-9001",
        "full_name": "Jordan Auditor",
        "role": "student",
    }).json()["person_id"]

    # 1. Valid evidence-backed incidents CAN be reviewed (reviewed + dismissed) and preserve metadata
    r1 = client.patch("/api/incidents/inc_valid/review", json={
        "review_status": "reviewed",
        "reviewer_notes": "Verified via hallway cam frame",
        "reviewer_name": "Officer Vega",
    })
    assert r1.status_code == 200
    inc1 = r1.json()["incident"]
    assert inc1["review_status"] == "reviewed"
    assert inc1["reviewer_notes"] == "Verified via hallway cam frame"
    assert inc1["reviewed_by"] == "Officer Vega"
    assert inc1["reviewed_at"] is not None

    r_leg = client.patch("/api/incidents/inc_legacy/review", json={
        "review_status": "dismissed",
        "reviewer_notes": "False alarm after inspecting legacy PNG",
        "reviewer_name": "Officer Vega",
    })
    assert r_leg.status_code == 200
    assert r_leg.json()["incident"]["review_status"] == "dismissed"

    # Manual person linkage succeeds for valid evidence-backed incident
    l1 = client.post("/api/incidents/inc_valid/link-person", json={
        "person_id": person_id,
        "linked_by": "Officer Vega",
        "notes": "Confirmed badge",
    })
    assert l1.status_code == 200

    # 2. All invalid / missing / empty / corrupted / traversal / outside incidents CANNOT be reviewed
    for bad_id in [
        "inc_no_ev", "inc_missing", "inc_empty",
        "inc_corrupt_text", "inc_corrupt_trunc", "inc_traversal", "inc_outside"
    ]:
        before = db.get_incident(bad_id)
        resp = client.patch(f"/api/incidents/{bad_id}/review", json={
            "review_status": "reviewed",
            "reviewer_notes": "Attempted bypass",
            "reviewer_name": "Attacker",
        })
        assert resp.status_code == 400, f"Expected 400 rejection for {bad_id}, got {resp.status_code}"
        assert "evidence" in resp.json()["detail"].lower()

        after = db.get_incident(bad_id)
        assert after["review_status"] == before["review_status"]
        assert after["reviewer_notes"] == before["reviewer_notes"]
        assert after["reviewed_by"] == before["reviewed_by"]
        assert after["reviewed_at"] == before["reviewed_at"]

        # Manual identification via evidence-review endpoints must also be rejected
        link_resp = client.post(f"/api/incidents/{bad_id}/link-person", json={
            "person_id": person_id,
            "linked_by": "Officer Vega",
        })
        assert link_resp.status_code == 400
        link_track_resp = client.post(
            f"/api/sessions/{before['session_id']}/tracks/{before['track_id']}/link",
            json={
                "person_id": person_id,
                "linked_by": "Officer Vega",
                "incident_id": bad_id,
            },
        )
        assert link_track_resp.status_code == 400

    # 3. Reviewed incidents move out of pending queue and remain preserved in Audit History;
    # disappearing evidence files immediately exclude affected pending incidents
    pending_after_review = client.get("/api/incidents/evidence-review?refresh=true").json()
    assert pending_after_review["total_count"] == 1
    assert [i["id"] for i in pending_after_review["incidents"]] == ["inc_multi"]

    history_rows = client.get("/api/incidents/evidence-review?status=history&refresh=true").json()
    assert {i["id"] for i in history_rows["incidents"]} == {"inc_valid", "inc_legacy"}

    (ev_dir / "inc_valid.jpg").unlink()
    refreshed = client.get("/api/incidents/evidence-review?status=all&refresh=true").json()
    assert refreshed["total_count"] == 2
    assert "inc_valid" not in [i["id"] for i in refreshed["incidents"]]
    assert client.get("/api/incidents/inc_valid/evidence").status_code == 404

    r_gone = client.patch("/api/incidents/inc_valid/review", json={
        "review_status": "dismissed",
        "reviewer_notes": "Try after deletion",
        "reviewer_name": "Officer Vega",
    })
    assert r_gone.status_code == 400
    assert db.get_incident("inc_valid")["review_status"] == "reviewed"  # untouched!
    assert db.get_incident("inc_valid") is not None  # historical record preserved!


def test_frontend_evidence_review_dom_and_refresh():
    """
    Checks 2, 10, 11: Executes the actual frontend/js/dashboard.js against IDs parsed
    from frontend/index.html inside a Node.js DOM harness.
    Verifies collapsed initial state, no premature evidence-review fetch, Review button click,
    metadata + image rendering, historical archive lock for no-evidence rows, Refresh updates,
    and Collapse behavior.
    """
    index_html = (ROOT_DIR / "frontend" / "index.html").read_text(encoding="utf-8")
    js_path = ROOT_DIR / "frontend" / "js" / "dashboard.js"

    # Extract all HTML id attributes so DOM harness creates real elements with initial styles
    all_ids = sorted(set(re.findall(r'id="([^"]+)"', index_html)))
    assert "btnOpenEvidenceReview" in all_ids
    assert "evidenceReviewPanel" in all_ids
    assert "View Saved Evidence" in index_html
    assert re.search(r'id="evidenceReviewPanel"[^>]*display:\s*none', index_html)

    node_script = textwrap.dedent(f"""
        const fs = require("fs");
        const vm = require("vm");
        const assert = require("assert");

        const ALL_IDS = {json.dumps(all_ids)};
        const JS_PATH = {json.dumps(str(js_path))};

        function makeEl(tag, id = "") {{
          const listeners = {{}};
          const classes = new Set();
          const attrs = {{}};
          const children = [];
          let _html = "";
          let _text = "";
          const el = {{
            tagName: (tag || "DIV").toUpperCase(),
            id,
            style: {{}},
            dataset: {{}},
            value: "",
            disabled: false,
            checked: false,
            files: [],
            children,
            classList: {{
              add: (...c) => c.forEach(x => classes.add(x)),
              remove: (...c) => c.forEach(x => classes.delete(x)),
              contains: (c) => classes.has(c),
            }},
            setAttribute: (k, v) => {{ attrs[k] = String(v); }},
            getAttribute: (k) => attrs[k] ?? null,
            removeAttribute: (k) => {{ delete attrs[k]; }},
            addEventListener: (ev, fn) => {{ (listeners[ev] = listeners[ev] || []).push(fn); }},
            dispatchEvent: async (evObj) => {{
              const list = listeners[evObj.type] || [];
              for (const fn of list) {{ await fn(evObj); }}
            }},
            click: async () => {{
              for (const fn of (listeners["click"] || [])) {{ await fn({{ target: el, preventDefault: () => {{}} }}); }}
            }},
            appendChild: (ch) => {{ children.push(ch); return ch; }},
            remove: () => {{}},
            load: () => {{}},
            querySelector: (sel) => {{
              if (sel === "p") {{
                if (!el._pChild) el._pChild = makeEl("p");
                return el._pChild;
              }}
              return null;
            }},
            querySelectorAll: () => [],
            get className() {{ return Array.from(classes).join(" "); }},
            set className(v) {{ classes.clear(); String(v).split(/\\s+/).filter(Boolean).forEach(c => classes.add(c)); }},
            get innerHTML() {{ return _html; }},
            set innerHTML(v) {{
              _html = String(v);
              if (_html === "") children.length = 0;
            }},
            get textContent() {{ return _text; }},
            set textContent(v) {{ _text = String(v); }},
          }};
          return el;
        }}

        const domMap = {{}};
        for (const id of ALL_IDS) {{
          domMap[id] = makeEl("div", id);
        }}
        // Reflect initial hidden state from index.html
        domMap["evidenceReviewPanel"].style.display = "none";
        domMap["incidentReviewModal"].style.display = "none";
        domMap["linkPersonModal"].style.display = "none";
        domMap["evidenceZoomModal"].style.display = "none";

        const docListeners = {{}};
        let queueCalls = [];
        let phase = 1;

        const validInc = {{
          id: "inc_valid_ui",
          video_id: "vid_1",
          session_id: "ses_1",
          source_filename: "gate_cam.mp4",
          track_id: 4,
          track_display: "Track #4",
          behaviour_label: "Fight",
          confidence: 0.93,
          risk_level: "High",
          start_frame: 12,
          end_frame: 28,
          event_time_sec: 0.48,
          associated_emotion: "Angry",
          review_status: "pending",
          reviewer_notes: "",
          created_at: 1700000000,
          has_evidence: true,
          review_eligible: true,
          evidence_status: "available",
          evidence_count: 2,
          evidence_url: "/api/incidents/inc_valid_ui/evidence",
          evidence_items: [
            {{ evidence_id: "ev_1", url: "/api/incidents/inc_valid_ui/evidence?evidence_id=ev_1", frame_idx: 12, timestamp_sec: 0.48 }},
            {{ evidence_id: "ev_2", url: "/api/incidents/inc_valid_ui/evidence?evidence_id=ev_2", frame_idx: 20, timestamp_sec: 0.8 }},
          ],
        }};
        const secondValidInc = {{
          ...validInc,
          id: "inc_valid_ui_2",
          track_id: 9,
          track_display: "Track #9",
          evidence_count: 1,
          evidence_url: "/api/incidents/inc_valid_ui_2/evidence",
          evidence_items: [{{ evidence_id: "ev_3", url: "/api/incidents/inc_valid_ui_2/evidence", frame_idx: 40, timestamp_sec: 1.6 }}],
        }};
        const noEvInc = {{
          id: "inc_no_ev_ui",
          video_id: "vid_1",
          session_id: "ses_1",
          source_filename: "gate_cam.mp4",
          track_id: 7,
          track_display: "Track #7",
          behaviour_label: "Fall",
          confidence: 0.85,
          risk_level: "High",
          start_frame: 50,
          end_frame: 60,
          event_time_sec: 2.0,
          associated_emotion: "Unavailable",
          review_status: "pending",
          created_at: 1700000010,
          has_evidence: false,
          review_eligible: false,
          evidence_status: "unavailable",
          evidence_count: 0,
          evidence_url: null,
          evidence_items: [],
        }};

        async function mockFetch(url) {{
          if (url.startsWith("/api/incidents/evidence-review")) {{
            queueCalls.push(url);
            const active = phase === 1 ? [validInc, noEvInc] : [secondValidInc];
            // Even if server only sends valid ones:
            const serverItems = phase === 1 ? [validInc] : [secondValidInc];
            return {{
              ok: true,
              json: async () => ({{ success: true, total_count: serverItems.length, incidents: serverItems }}),
            }};
          }}
          if (url.startsWith("/api/incidents/stats/summary")) {{
            const cnt = phase === 1 ? 1 : 1;
            return {{
              ok: true,
              json: async () => ({{
                success: true,
                statistics: {{
                  total_incidents: 2,
                  pending_review: 2,
                  evidence_backed_count: cnt,
                  without_evidence_count: 1,
                }},
              }}),
            }};
          }}
          if (url.startsWith("/api/incidents?")) {{
            return {{
              ok: true,
              json: async () => ({{ success: true, total_count: 2, incidents: [validInc, noEvInc] }}),
            }};
          }}
          if (url.startsWith("/api/sample-videos")) {{
            return {{ ok: true, json: async () => ({{ samples: [] }}) }};
          }}
          if (url.startsWith("/api/health")) {{
            return {{ ok: true, json: async () => ({{ status: "healthy" }}) }};
          }}
          return {{ ok: true, json: async () => ({{}}) }};
        }}

        const sandbox = {{
          console,
          setTimeout: (fn) => 1,
          clearTimeout: () => {{}},
          setInterval: () => 1,
          clearInterval: () => {{}},
          FormData: function() {{ return {{ append: () => {{}} }}; }},
          URLSearchParams,
          fetch: mockFetch,
          navigator: {{ mediaDevices: null }},
          window: {{ addEventListener: () => {{}} }},
          document: {{
            getElementById: (id) => domMap[id] || null,
            querySelectorAll: () => [],
            querySelector: () => null,
            createElement: (tag) => makeEl(tag),
            addEventListener: (ev, fn) => {{ (docListeners[ev] = docListeners[ev] || []).push(fn); }},
          }},
        }};
        vm.createContext(sandbox);
        vm.runInContext(fs.readFileSync(JS_PATH, "utf-8"), sandbox);

        (async () => {{
          for (const fn of (docListeners["DOMContentLoaded"] || [])) {{
            await fn();
          }}
          await new Promise(r => setImmediate(r));
          await new Promise(r => setImmediate(r));

          // Check 10: Panel starts collapsed/hidden and evidence-review was NOT fetched on load
          assert.strictEqual(domMap["evidenceReviewPanel"].style.display, "none", "Panel must start hidden");
          assert.strictEqual(queueCalls.length, 0, "Must not fetch evidence-review queue before button click");
          assert.strictEqual(domMap["evidenceReviewBtnCount"].textContent, "1", "Button badge shows eligible count");

          // No saved evidence list or historical rows are shown automatically on initial load
          assert.strictEqual(domMap["incidentsTableBody"].children.length, 0, "No auto-loaded evidence list on initial dashboard load");

          // Switching to Active Pending Queue loads valid evidence-backed pending items only (no no-evidence rows)
          await domMap["btnScopeHistorical"].click();
          await new Promise(r => setImmediate(r));
          await new Promise(r => setImmediate(r));
          const tableRows = domMap["incidentsTableBody"].children;
          assert.strictEqual(tableRows.length, 1, "Only valid evidence-backed incident should be displayed in active dashboard");
          const rowHtml = JSON.stringify(tableRows[0].children.map(td => ({{ html: td.innerHTML, kids: td.children.map(k => k.textContent) }})));
          assert(rowHtml.includes("inc_valid_ui"), "Active table renders valid incident");
          assert(!rowHtml.includes("inc_no_ev_ui"), "Active table excludes incidents without evidence");

          // Click View Saved Evidence button
          await domMap["btnOpenEvidenceReview"].click();
          await new Promise(r => setImmediate(r));
          await new Promise(r => setImmediate(r));

          assert.strictEqual(domMap["evidenceReviewPanel"].style.display, "block", "Panel opens on click");
          assert.strictEqual(queueCalls.length, 1, "Clicking button fetches /api/incidents/evidence-review");
          assert.strictEqual(domMap["evidenceReviewGrid"].children.length, 1, "Renders only valid deduplicated incident card");
          const cardHtml = JSON.stringify(domMap["evidenceReviewGrid"].children[0]);
          assert(cardHtml.includes("inc_valid_ui"), "Card includes incident ID");
          assert(cardHtml.includes("gate_cam.mp4"), "Card includes source");
          assert(cardHtml.includes("Track #4"), "Card includes track ID");
          assert(cardHtml.includes("FIGHT"), "Card includes behaviour");
          assert(cardHtml.includes("/api/incidents/inc_valid_ui/evidence"), "Card includes screenshot URL");

          // Check 11: Refresh updates displayed incidents
          phase = 2;
          await domMap["btnRefreshEvidenceReview"].click();
          await new Promise(r => setImmediate(r));
          await new Promise(r => setImmediate(r));
          assert.strictEqual(queueCalls.length, 2);
          assert(queueCalls[1].includes("refresh=true"), "Refresh triggers server-side re-validation");
          const updatedHtml = JSON.stringify(domMap["evidenceReviewGrid"].children[0]);
          assert(updatedHtml.includes("inc_valid_ui_2"), "Refresh replaces list with latest valid items");

          // Main Refresh while open also refreshes evidence review queue
          await domMap["btnRefreshIncidents"].click();
          await new Promise(r => setImmediate(r));
          await new Promise(r => setImmediate(r));
          assert.strictEqual(queueCalls.length, 3);

          // Check 7 (UI collapse): Collapse button hides section again
          await domMap["btnCloseEvidenceReview"].click();
          assert.strictEqual(domMap["evidenceReviewPanel"].style.display, "none", "Collapse hides panel");

          console.log("FRONTEND_DOM_VERIFIED_OK");
        }})().catch(err => {{
          console.error(err);
          process.exit(1);
        }});
    """).strip()

    proc = subprocess.run(
        ["node", "-e", node_script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Node DOM test failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "FRONTEND_DOM_VERIFIED_OK" in proc.stdout


def test_video_upload_and_webcam_still_work_and_prod_db_untouched(isolated_app, tmp_path: Path):
    """Check 12: Video upload, sample listing, and webcam session lifecycle still function cleanly."""
    client: TestClient = isolated_app["client"]

    # 1. Sample video listing
    samples_res = client.get("/api/sample-videos")
    assert samples_res.status_code == 200
    assert "samples" in samples_res.json()

    # 2. Upload minimal valid MP4 into isolated upload_dir
    vid_file = tmp_path / "mini_test.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(vid_file), fourcc, 10.0, (160, 120))
    for _ in range(5):
        writer.write(np.zeros((120, 160, 3), dtype=np.uint8))
    writer.release()

    with open(vid_file, "rb") as fh:
        up_res = client.post(
            "/api/upload",
            files={"file": ("mini_test.mp4", fh, "video/mp4")},
        )
    assert up_res.status_code == 200
    up_data = up_res.json()
    assert up_data["filename"] == "mini_test.mp4"
    assert up_data["frames"] >= 1
    assert up_data["video_id"]
    app_main.video_registry.pop(up_data["video_id"], None)

    # 3. Webcam start -> status -> stop (without touching heavy frame processing if pipeline lazy)
    with pytest.MonkeyPatch.context() as mp:
        class _DummyPipeline:
            def reset_all(self):
                pass
        mp.setattr(app_main, "get_webcam_pipeline", lambda: _DummyPipeline())

        w_start = client.post("/api/webcam/start")
        assert w_start.status_code == 200
        assert w_start.json()["success"] is True

        w_status = client.get("/api/webcam/status")
        assert w_status.status_code == 200
        assert w_status.json()["active"] is True

        w_stop = client.post("/api/webcam/stop")
        assert w_stop.status_code == 200
        assert w_stop.json()["success"] is True

    # 4. Production database remains preserved and intact
    prod_db = ROOT_DIR / "storage" / "incidents.db"
    if prod_db.exists():
        conn = sqlite3.connect(f"file:{prod_db}?mode=ro", uri=True)
        try:
            assert conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
            assert conn.execute("SELECT COUNT(*) FROM incidents").fetchone()[0] >= 38
        finally:
            conn.close()
