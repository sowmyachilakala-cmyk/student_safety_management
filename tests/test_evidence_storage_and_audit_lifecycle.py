"""
End-to-End Verification Suite: Evidence-Only Incident Storage & Review/Audit Lifecycle
--------------------------------------------------------------------------------------
Verifies all 8 scenarios in strict isolation from production storage/incidents.db:
  1. Incident without evidence -> Not stored and not displayed.
  2. Incident with valid evidence -> Stored and displayed.
  3. Reviewer opens an incident -> It remains in the pending dashboard.
  4. Reviewer completes and submits the audit -> It disappears immediately from active pending dashboard without refresh.
  5. Reviewed incident -> Preserved in SQLite + evidence file on disk and visible in audit history.
  6. Dashboard refresh -> Reviewed incidents do not return to pending.
  7. Restart backend -> Correct incident and review statuses are maintained.
  8. Webcam and uploaded-video incidents -> Both enforce evidence-before-storage validation.
"""

from __future__ import annotations

import base64
import json
import re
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


@pytest.fixture()
def isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    storage_dir = tmp_path / "storage"
    ev_dir = storage_dir / "evidence"
    up_dir = storage_dir / "uploads"
    out_dir = storage_dir / "outputs"
    for d in (storage_dir, ev_dir, up_dir, out_dir):
        d.mkdir(parents=True, exist_ok=True)

    db_path = storage_dir / "incidents.db"
    db = IncidentDatabase(db_path=db_path, evidence_dir=ev_dir)
    detector = IncidentDetector(db=db, min_persistence_frames=2, cooldown_frames=5, evidence_dir=ev_dir)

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
    monkeypatch.setattr(app_main, "incident_db", db)
    monkeypatch.setattr(app_main, "incident_detector", detector)

    # Reset any shared webcam state cleanly
    with app_main._webcam_state_lock:
        app_main._webcam_session["active"] = False
        app_main._webcam_session["session_id"] = None
        app_main._webcam_session["video_id"] = None
        app_main._webcam_session["incident_detector"] = None
        app_main._webcam_session["latest_frame_bytes"] = b""

    return {
        "client": TestClient(app_main.app),
        "db": db,
        "detector": detector,
        "storage_dir": storage_dir,
        "evidence_dir": ev_dir,
        "db_path": db_path,
    }


def _high_risk_record(track_id: int = 3, label: str = "Fight"):
    cid = 2 if label.lower() == "fall" else 1
    return [{
        "track_id": track_id,
        "person_bbox": [20, 20, 120, 200],
        "det_confidence": 0.94,
        "behaviour": {
            "status": "predicted",
            "class_id": cid,
            "class_name": label,
            "confidence": 0.91,
            "risk_level": "High",
            "collected": 30,
        },
        "emotion": {"status": "available", "label": "Angry", "confidence": 0.8},
    }]


def test_storage_validation_webcam_and_uploaded_video_paths(isolated_env, monkeypatch):
    """Scenarios 1, 2, 8: No-evidence refused & valid-evidence stored on both video & webcam."""
    client: TestClient = isolated_env["client"]
    db: IncidentDatabase = isolated_env["db"]
    detector: IncidentDetector = isolated_env["detector"]
    ev_dir: Path = isolated_env["evidence_dir"]

    # 1. Direct DB inserts without valid evidence must be refused
    bad_file = ev_dir / "corrupt_img.jpg"
    bad_file.write_bytes(b"corrupted-not-jpeg")
    empty_file = ev_dir / "zero_img.jpg"
    empty_file.write_bytes(b"")

    for bad_path in [None, "", "storage/evidence/nonexistent.jpg", "storage/evidence/corrupt_img.jpg", "storage/evidence/zero_img.jpg", "../outside.jpg"]:
        with pytest.raises(ValueError):
            db.insert_incident({
                "id": "inc_bad_attempt",
                "video_id": "vid_bad",
                "source_filename": "bad.mp4",
                "track_id": 1,
                "behaviour_label": "Fight",
                "confidence": 0.9,
                "risk_level": "High",
                "start_frame": 1,
                "end_frame": 2,
                "event_time_sec": 0.1,
                "evidence_image_path": bad_path,
            })

    assert db.list_incidents(evidence_only=False)[1] == 0

    # 2. Uploaded-video detector path: missing/empty frame -> not saved; valid frame -> saved
    detector.reset_session(session_id="ses_vid_1")
    detector.process_frame(1, 0.04, None, _high_risk_record(track_id=1), video_id="vid_up_1", source_filename="clip.mp4")
    created_no_frame = detector.process_frame(2, 0.08, None, _high_risk_record(track_id=1), video_id="vid_up_1", source_filename="clip.mp4")
    assert created_no_frame == []
    assert db.list_incidents(evidence_only=False)[1] == 0

    valid_frame = np.full((120, 160, 3), 130, dtype=np.uint8)
    detector.reset_session(session_id="ses_vid_2")
    detector.process_frame(1, 0.04, valid_frame, _high_risk_record(track_id=2), video_id="vid_up_2", source_filename="clip2.mp4")
    created_valid = detector.process_frame(2, 0.08, valid_frame, _high_risk_record(track_id=2), video_id="vid_up_2", source_filename="clip2.mp4")
    assert len(created_valid) == 1
    up_inc = client.get("/api/incidents").json()["incidents"]
    assert [i["id"] for i in up_inc] == created_valid

    # 3. Webcam endpoint path: simulate pipeline returning None vs valid annotated_frame
    ok_jpg, enc = cv2.imencode(".jpg", valid_frame)
    assert ok_jpg
    frame_b64 = "data:image/jpeg;base64," + base64.b64encode(enc.tobytes()).decode("ascii")

    phase = {"return_none_frame": True, "track_id": 4}

    class FakeWebcamPipeline:
        def reset_all(self):
            pass

        def process_frame(self, frame, frame_idx=0, total_frames=0, fps=25.0):
            out_img = None if phase["return_none_frame"] else valid_frame.copy()
            return out_img, _high_risk_record(track_id=phase["track_id"], label="Fall"), []

    monkeypatch.setattr(app_main, "get_webcam_pipeline", lambda: FakeWebcamPipeline())

    assert client.post("/api/webcam/start").status_code == 200
    try:
        # Frames with None annotated_frame -> must NOT persist incident
        r1 = client.post("/api/webcam/frame", json={"image": frame_b64})
        r2 = client.post("/api/webcam/frame", json={"image": frame_b64})
        assert r1.status_code == 200 and r2.status_code == 200
        assert r2.json()["new_incidents"] == []
        assert client.get("/api/incidents").json()["total_count"] == 1  # only vid_up_2

        # Frames with valid annotated_frame -> persists valid webcam incident
        phase["return_none_frame"] = False
        phase["track_id"] = 5
        r3 = client.post("/api/webcam/frame", json={"image": frame_b64})
        r4 = client.post("/api/webcam/frame", json={"image": frame_b64})
        assert r3.status_code == 200 and r4.status_code == 200
        cam_ids = r4.json()["new_incidents"]
        assert len(cam_ids) == 1

        active_ids = {i["id"] for i in client.get("/api/incidents").json()["incidents"]}
        assert cam_ids[0] in active_ids
        assert client.get(f"/api/incidents/{cam_ids[0]}/evidence").status_code == 200
    finally:
        client.post("/api/webcam/stop")


def test_backend_audit_removal_history_preservation_and_restart(isolated_env):
    """Scenarios 3, 4, 5, 6, 7: Pending filtering, review completion, audit history, and DB restart persistence."""
    client: TestClient = isolated_env["client"]
    db: IncidentDatabase = isolated_env["db"]
    ev_dir: Path = isolated_env["evidence_dir"]
    db_path: Path = isolated_env["db_path"]

    img_path = ev_dir / "inc_audit_1.jpg"
    assert cv2.imwrite(str(img_path), np.full((100, 140, 3), 90, dtype=np.uint8))

    db.insert_incident({
        "id": "inc_audit_1",
        "video_id": "vid_aud",
        "session_id": "ses_aud",
        "source_filename": "courtyard.mp4",
        "track_id": 5,
        "behaviour_label": "Fight",
        "confidence": 0.93,
        "risk_level": "High",
        "start_frame": 10,
        "end_frame": 30,
        "event_time_sec": 0.4,
        "evidence_image_path": "storage/evidence/inc_audit_1.jpg",
    })

    # Scenario 2 & 3: Before review submission (merely inspecting GET /api/incidents/{id}), incident stays in pending
    inspect_res = client.get("/api/incidents/inc_audit_1")
    assert inspect_res.status_code == 200
    assert inspect_res.json()["incident"]["review_status"] == "pending"
    assert [i["id"] for i in client.get("/api/incidents").json()["incidents"]] == ["inc_audit_1"]
    assert [i["id"] for i in client.get("/api/incidents/evidence-review").json()["incidents"]] == ["inc_audit_1"]

    # Scenario 4 & 5: Submit Review & Audit -> removed from active pending, preserved in Audit History & disk
    patch_res = client.patch("/api/incidents/inc_audit_1/review", json={
        "review_status": "reviewed",
        "reviewer_notes": "Dispatched campus security team",
        "reviewer_name": "Auditor Maya",
    })
    assert patch_res.status_code == 200
    assert patch_res.json()["incident"]["review_status"] == "reviewed"

    assert client.get("/api/incidents").json()["total_count"] == 0
    assert client.get("/api/incidents/evidence-review").json()["total_count"] == 0

    history_res = client.get("/api/incidents?status=history").json()
    assert history_res["total_count"] == 1
    hist_item = history_res["incidents"][0]
    assert hist_item["id"] == "inc_audit_1"
    assert hist_item["review_status"] == "reviewed"
    assert hist_item["reviewed_by"] == "Auditor Maya"
    assert hist_item["reviewer_notes"] == "Dispatched campus security team"
    assert hist_item["reviewed_at"] is not None
    assert client.get("/api/incidents/inc_audit_1/evidence").status_code == 200
    assert img_path.exists()

    # Scenario 7: Simulate backend restart with a fresh IncidentDatabase instance pointing to same SQLite file
    restarted_db = IncidentDatabase(db_path=db_path, evidence_dir=ev_dir)
    pending_after_restart, p_cnt = restarted_db.list_incidents(review_status="pending", evidence_only=True)
    history_after_restart, h_cnt = restarted_db.list_incidents(review_status="history", evidence_only=True)
    assert p_cnt == 0 and pending_after_restart == []
    assert h_cnt == 1 and history_after_restart[0]["id"] == "inc_audit_1"
    assert history_after_restart[0]["review_status"] == "reviewed"


def test_frontend_open_cancel_submit_remove_without_refresh_and_history_tab():
    """
    Frontend Scenarios 3, 4, 5, 6 in real dashboard.js via Node VM:
      - Opening Review & Audit + Cancel leaves incident in active pending dashboard.
      - Submitting Review & Audit removes incident immediately from active table & View Saved Evidence cards without page reload.
      - Audit History tab shows the audited incident with reviewer name & notes; refresh keeps it out of pending.
    """
    index_html = (ROOT_DIR / "frontend" / "index.html").read_text(encoding="utf-8")
    js_path = ROOT_DIR / "frontend" / "js" / "dashboard.js"
    all_ids = sorted(set(re.findall(r'id="([^"]+)"', index_html)))
    assert "btnScopeReviewedHistory" in all_ids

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
            click: async () => {{
              for (const fn of (listeners["click"] || [])) {{ await fn({{ target: el, preventDefault: () => {{}} }}); }}
            }},
            submit: async () => {{
              for (const fn of (listeners["submit"] || [])) {{ await fn({{ target: el, preventDefault: () => {{}} }}); }}
            }},
            appendChild: (ch) => {{ children.push(ch); return ch; }},
            remove: () => {{}},
            load: () => {{}},
            querySelector: (sel) => {{
              if (sel === "p") {{
                if (!el._pChild) el._pChild = makeEl("p");
                return el._pChild;
              }}
              if (sel === ".subtext") {{
                if (!el._subChild) el._subChild = makeEl("span");
                return el._subChild;
              }}
              return null;
            }},
            querySelectorAll: () => [],
            get className() {{ return Array.from(classes).join(" "); }},
            set className(v) {{ classes.clear(); String(v).split(/\\s+/).filter(Boolean).forEach(c => classes.add(c)); }},
            get innerHTML() {{ return _html; }},
            set innerHTML(v) {{ _html = String(v); if (_html === "") children.length = 0; }},
            get textContent() {{ return _text; }},
            set textContent(v) {{ _text = String(v); }},
          }};
          return el;
        }}

        const domMap = {{}};
        for (const id of ALL_IDS) domMap[id] = makeEl("div", id);
        domMap["evidenceReviewPanel"].style.display = "none";
        domMap["incidentReviewModal"].style.display = "none";
        domMap["filterIncidentStatus"].value = "pending";
        domMap["filterEvidenceReviewStatus"].value = "pending";

        const radioReviewed = makeEl("input");
        radioReviewed.value = "reviewed";
        radioReviewed.checked = true;

        const dbStore = [{{
          id: "inc_flow_1",
          video_id: "vid_1",
          session_id: "ses_1",
          source_filename: "gate.mp4",
          track_id: 2,
          track_display: "Track #2",
          behaviour_label: "Fight",
          confidence: 0.92,
          risk_level: "High",
          start_frame: 5,
          end_frame: 20,
          event_time_sec: 0.6,
          associated_emotion: "Unavailable",
          review_status: "pending",
          reviewed_by: null,
          reviewed_at: null,
          reviewer_notes: "",
          created_at: 1700000000,
          has_evidence: true,
          review_eligible: true,
          evidence_status: "available",
          evidence_count: 1,
          evidence_url: "/api/incidents/inc_flow_1/evidence",
          evidence_items: [{{ evidence_id: "ev_1", url: "/api/incidents/inc_flow_1/evidence", frame_idx: 5, timestamp_sec: 0.6 }}],
        }}];

        const docListeners = {{}};
        const sandbox = {{
          console, setTimeout: () => 1, clearTimeout: () => {{}},
          URLSearchParams, FormData: function() {{ return {{ append: () => {{}} }}; }},
          window: {{ addEventListener: () => {{}} }},
          navigator: {{ mediaDevices: null }},
          document: {{
            getElementById: (id) => domMap[id] || null,
            createElement: (tag) => makeEl(tag),
            querySelector: (sel) => {{
              if (sel === 'input[name="reviewStatusRadio"]:checked') return radioReviewed;
              if (sel === 'input[name="reviewStatusRadio"][value="reviewed"]') return radioReviewed;
              return null;
            }},
            querySelectorAll: () => [],
            addEventListener: (ev, fn) => {{ (docListeners[ev] = docListeners[ev] || []).push(fn); }},
          }},
          fetch: async (url, opts) => {{
            const s = String(url);
            if (s === "/api/incidents/inc_flow_1") {{
              return {{ ok: true, json: async () => ({{ success: true, incident: dbStore[0] }}) }};
            }}
            if (s === "/api/incidents/inc_flow_1/review" && opts && opts.method === "PATCH") {{
              const body = JSON.parse(opts.body);
              dbStore[0].review_status = body.review_status;
              dbStore[0].reviewer_notes = body.reviewer_notes;
              dbStore[0].reviewed_by = body.reviewer_name;
              dbStore[0].reviewed_at = 1700000500;
              return {{ ok: true, json: async () => ({{ success: true, incident: dbStore[0] }}) }};
            }}
            if (s.startsWith("/api/incidents/evidence-review") || s.startsWith("/api/incidents?")) {{
              const qs = new URLSearchParams(s.split("?")[1] || "");
              const st = qs.get("status") || "pending";
              const rows = dbStore.filter(r => st === "history" ? r.review_status !== "pending" : r.review_status === st);
              return {{ ok: true, json: async () => ({{ success: true, total_count: rows.length, incidents: rows }}) }};
            }}
            if (s.startsWith("/api/incidents/stats/summary")) {{
              const pend = dbStore.filter(r => r.review_status === "pending").length;
              const rev = dbStore.filter(r => r.review_status !== "pending").length;
              return {{
                ok: true,
                json: async () => ({{
                  success: true,
                  statistics: {{
                    total_incidents: dbStore.length,
                    pending_review: pend,
                    evidence_backed_count: dbStore.length,
                    evidence_backed_pending: pend,
                    evidence_backed_history: rev,
                  }},
                }}),
              }};
            }}
            return {{ ok: true, json: async () => ({{}}) }};
          }},
        }};
        vm.runInNewContext(fs.readFileSync(JS_PATH, "utf-8"), sandbox);

        (async () => {{
          for (const fn of (docListeners["DOMContentLoaded"] || [])) await fn();
          await new Promise(r => setImmediate(r));
          await new Promise(r => setImmediate(r));

          // Open Active Pending Queue + View Saved Evidence panel
          await domMap["btnScopeHistorical"].click();
          await domMap["btnOpenEvidenceReview"].click();
          await new Promise(r => setImmediate(r));
          await new Promise(r => setImmediate(r));
          assert.strictEqual(domMap["incidentsTableBody"].children.length, 1);
          assert.strictEqual(domMap["evidenceReviewGrid"].children.length, 1);

          // Find Review & Audit button in active table row & open modal -> then Cancel (must remain in pending)
          const row = domMap["incidentsTableBody"].children[0];
          const reviewBtn = row.children[7].children[0];
          assert.strictEqual(reviewBtn.textContent, "Review & Audit");
          await reviewBtn.click();
          await new Promise(r => setImmediate(r));
          assert.strictEqual(domMap["incidentReviewModal"].style.display, "flex");

          await domMap["btnModalCancel"].click();
          assert.strictEqual(domMap["incidentReviewModal"].style.display, "none");
          assert.strictEqual(domMap["incidentsTableBody"].children.length, 1, "Cancelling modal must keep incident pending");
          assert.strictEqual(domMap["evidenceReviewGrid"].children.length, 1);

          // Re-open Review & Audit and submit audit -> disappears immediately from active table and cards
          await reviewBtn.click();
          await new Promise(r => setImmediate(r));
          domMap["inputReviewerName"].value = "Supervisor Patel";
          domMap["textareaReviewerNotes"].value = "Verified altercation & logged";
          await domMap["incidentReviewForm"].submit();
          await new Promise(r => setImmediate(r));
          await new Promise(r => setImmediate(r));

          assert.strictEqual(domMap["incidentReviewModal"].style.display, "none");
          assert.strictEqual(domMap["incidentsTableBody"].children.length, 0, "Audited incident must disappear from active pending table");
          assert.strictEqual(domMap["evidenceReviewGrid"].children.length, 0, "Audited incident must disappear from pending evidence cards");
          assert.strictEqual(domMap["incidentsEmptyPlaceholder"].style.display, "flex");

          // Refresh active pending queue -> stays empty (does not return to pending)
          await domMap["btnRefreshIncidents"].click();
          await new Promise(r => setImmediate(r));
          await new Promise(r => setImmediate(r));
          assert.strictEqual(domMap["incidentsTableBody"].children.length, 0);

          // Switch to Audit History -> audited incident is preserved with reviewer info
          await domMap["btnScopeReviewedHistory"].click();
          await new Promise(r => setImmediate(r));
          await new Promise(r => setImmediate(r));
          assert.strictEqual(domMap["incidentsTableBody"].children.length, 1);
          const histRowJson = JSON.stringify(domMap["incidentsTableBody"].children[0].children.map(td => td.innerHTML));
          assert(histRowJson.includes("Supervisor Patel"));
          assert(histRowJson.includes("Verified altercation"));

          console.log("AUDIT_LIFECYCLE_DOM_OK");
        }})().catch(err => {{ console.error(err); process.exit(1); }});
    """).strip()

    proc = subprocess.run(["node", "-e", node_script], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Node DOM test failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "AUDIT_LIFECYCLE_DOM_OK" in proc.stdout

