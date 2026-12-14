"""
Regression suite for:
  1. Fresh, independent local database per installation + restart persistence
  2. "View Saved Evidence" dashboard workflow, empty-state messaging,
     zoom inspection, and exclusion of missing/corrupted/inaccessible files.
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
from typing import Any, Dict

import cv2
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent


def _copy_clean_install(dest: Path) -> Path:
    """Creates an isolated installation directory mimicking a clean GitHub clone."""
    dest.mkdir(parents=True, exist_ok=True)
    shutil.copytree(ROOT_DIR / "backend", dest / "backend", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    shutil.copytree(ROOT_DIR / "frontend", dest / "frontend", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy2(ROOT_DIR / "run.py", dest / "run.py")
    (dest / "storage" / "evidence").mkdir(parents=True, exist_ok=True)
    (dest / "storage" / "uploads").mkdir(parents=True, exist_ok=True)
    (dest / "storage" / "outputs").mkdir(parents=True, exist_ok=True)
    return dest


def _run_python(install_root: Path, code: str) -> Dict[str, Any]:
    env = os.environ.copy()
    env.pop("SSMS_STORAGE_DIR", None)
    env.pop("SSMS_DB_PATH", None)
    env["SSMS_ANONYMOUS_ACCESS"] = "1"
    env["PYTHONPATH"] = str(install_root)
    proc = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        cwd=str(install_root),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    last_line = [ln for ln in proc.stdout.strip().splitlines() if ln.strip()][-1]
    return json.loads(last_line)


def test_fresh_install_empty_restart_persists_and_evidence_validated(tmp_path: Path):
    """Verifies fresh install = empty DB, restart = preserved DB, and corrupt/missing exclusion."""
    install_a = _copy_clean_install(tmp_path / "laptop_a")
    install_b = _copy_clean_install(tmp_path / "laptop_b")

    # 1. Fresh launch on Laptop A -> empty DB, empty saved evidence, no auto-seeded dummy rows
    fresh_res = _run_python(
        install_a,
        """
        import json
        from fastapi.testclient import TestClient
        from backend.app.main import app

        client = TestClient(app)
        ev = client.get("/api/incidents/evidence-review").json()
        stats = client.get("/api/incidents/stats/summary").json()["statistics"]
        persons = client.get("/api/verified-persons").json()
        print(json.dumps({"ev": ev, "stats": stats, "persons": persons}))
        """,
    )
    assert fresh_res["ev"]["total_count"] == 0
    assert fresh_res["ev"]["incidents"] == []
    assert fresh_res["stats"]["total_incidents"] == 0
    assert fresh_res["stats"]["evidence_backed_count"] == 0
    assert fresh_res["persons"]["count"] == 0

    # 2. Record valid, missing, empty, and corrupted evidence in Laptop A
    valid_img = install_a / "storage" / "evidence" / "valid_ev.jpg"
    corrupt_img = install_a / "storage" / "evidence" / "corrupt_ev.jpg"
    empty_img = install_a / "storage" / "evidence" / "empty_ev.jpg"
    frame = np.zeros((120, 160, 3), dtype=np.uint8)
    frame[:, :] = (40, 120, 220)
    assert cv2.imwrite(str(valid_img), frame)
    corrupt_img.write_bytes(b"not-a-jpeg-file")
    empty_img.write_bytes(b"")

    create_res = _run_python(
        install_a,
        """
        import json
        from backend.app.main import incident_db

        incident_db.create_session({
            "id": "ses_a1",
            "video_id": "vid_a1",
            "source_filename": "hallway_a.mp4",
            "total_frames": 60,
            "fps": 30.0,
            "status": "completed",
        })
        p_id = incident_db.create_verified_person({
            "official_id": "STU-A101",
            "full_name": "Asha Verma",
            "role": "Student",
            "department": "CSE",
        })
        incident_db.insert_incident({
            "id": "inc_valid_a",
            "video_id": "vid_a1",
            "session_id": "ses_a1",
            "source_filename": "hallway_a.mp4",
            "track_id": 1,
            "behaviour_label": "Fight",
            "confidence": 0.91,
            "risk_level": "High",
            "start_frame": 10,
            "end_frame": 25,
            "event_time_sec": 0.8,
            "evidence_image_path": "storage/evidence/valid_ev.jpg",
        })
        rejected = []
        for bad_id, bad_path in [
            ("inc_missing_a", "storage/evidence/does_not_exist.jpg"),
            ("inc_corrupt_a", "storage/evidence/corrupt_ev.jpg"),
            ("inc_empty_a", "storage/evidence/empty_ev.jpg"),
        ]:
            try:
                incident_db.insert_incident({
                    "id": bad_id,
                    "video_id": "vid_a1",
                    "session_id": "ses_a1",
                    "source_filename": "hallway_a.mp4",
                    "track_id": 2,
                    "behaviour_label": "Fall",
                    "confidence": 0.85,
                    "risk_level": "High",
                    "start_frame": 30,
                    "end_frame": 40,
                    "event_time_sec": 1.2,
                    "evidence_image_path": bad_path,
                })
            except ValueError:
                rejected.append(bad_id)
        assert len(rejected) == 3, f"Expected all invalid evidence inserts rejected, got {rejected}"
        incident_db.update_review("inc_valid_a", "reviewed", "Verified by guard", "Guard 1")
        print(json.dumps({"person_id": p_id, "rejected": rejected}))
        """,
    )
    assert create_res["person_id"]
    assert create_res["rejected"] == ["inc_missing_a", "inc_corrupt_a", "inc_empty_a"]

    # 3. Simulated close & reopen on Laptop A -> reviewed saved evidence preserved in Audit History & excluded from pending
    reopen_a = _run_python(
        install_a,
        """
        import json
        from fastapi.testclient import TestClient
        from backend.app.main import app

        client = TestClient(app)
        ev_pending = client.get("/api/incidents/evidence-review", params={"refresh": "true"}).json()
        ev_history = client.get("/api/incidents/evidence-review", params={"status": "history", "refresh": "true"}).json()
        img_ok = client.get("/api/incidents/inc_valid_a/evidence").status_code
        img_corrupt = client.get("/api/incidents/inc_corrupt_a/evidence").status_code
        img_empty = client.get("/api/incidents/inc_empty_a/evidence").status_code
        img_missing = client.get("/api/incidents/inc_missing_a/evidence").status_code
        persons = client.get("/api/verified-persons").json()
        print(json.dumps({
            "ev_pending": ev_pending,
            "ev_history": ev_history,
            "img_ok": img_ok,
            "img_corrupt": img_corrupt,
            "img_empty": img_empty,
            "img_missing": img_missing,
            "persons": persons,
        }))
        """,
    )
    assert reopen_a["ev_pending"]["total_count"] == 0
    assert reopen_a["ev_history"]["total_count"] == 1
    assert [i["id"] for i in reopen_a["ev_history"]["incidents"]] == ["inc_valid_a"]
    assert reopen_a["ev_history"]["incidents"][0]["review_status"] == "reviewed"
    assert reopen_a["ev_history"]["incidents"][0]["reviewer_notes"] == "Verified by guard"
    assert reopen_a["img_ok"] == 200
    assert reopen_a["img_corrupt"] == 404
    assert reopen_a["img_empty"] == 404
    assert reopen_a["img_missing"] == 404
    assert reopen_a["persons"]["count"] == 1

    # 4. Launch on Laptop B -> completely independent and empty
    fresh_b = _run_python(
        install_b,
        """
        import json
        from fastapi.testclient import TestClient
        from backend.app.main import app

        client = TestClient(app)
        ev = client.get("/api/incidents/evidence-review").json()
        all_inc = client.get("/api/incidents").json()
        persons = client.get("/api/verified-persons").json()
        print(json.dumps({"ev": ev, "all_inc": all_inc, "persons": persons}))
        """,
    )
    assert fresh_b["ev"]["total_count"] == 0
    assert fresh_b["all_inc"]["total_count"] == 0
    assert fresh_b["persons"]["count"] == 0


def test_view_saved_evidence_button_empty_and_zoom_flow():
    """
    Verifies frontend HTML + JS DOM behavior for "View Saved Evidence":
      - Button labeled "View Saved Evidence" is present.
      - Dashboard load keeps saved evidence hidden and does not auto-load evidence list.
      - Clicking "View Saved Evidence" with 0 saved evidence displays "No saved evidence available."
      - Clicking "View Saved Evidence" with valid evidence loads it and opens zoom modal on image click.
    """
    index_html = (ROOT_DIR / "frontend" / "index.html").read_text(encoding="utf-8")
    js_path = ROOT_DIR / "frontend" / "js" / "dashboard.js"
    all_ids = sorted(set(re.findall(r'id="([^"]+)"', index_html)))

    assert "View Saved Evidence" in index_html
    assert "No saved evidence available." in index_html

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
            set innerHTML(v) {{ _html = String(v); if (_html === "") children.length = 0; }},
            get textContent() {{ return _text; }},
            set textContent(v) {{ _text = String(v); }},
          }};
          return el;
        }}

        const domMap = {{}};
        for (const id of ALL_IDS) domMap[id] = makeEl("div", id);
        domMap["evidenceReviewPanel"].style.display = "none";

        let mode = "empty";
        const fetchedUrls = [];
        const docListeners = {{}};

        const sandbox = {{
          console, setTimeout, clearTimeout,
          requestAnimationFrame: () => {{}},
          URLSearchParams, FormData: class {{ append() {{}} }},
          EventSource: class {{ close() {{}} }},
          window: {{ addEventListener: () => {{}} }},
          navigator: {{ mediaDevices: {{ getUserMedia: async () => ({{}}) }} }},
          document: {{
            getElementById: (id) => domMap[id] || null,
            createElement: (tag) => makeEl(tag),
            querySelector: () => null,
            querySelectorAll: () => [],
            addEventListener: (ev, fn) => {{ (docListeners[ev] = docListeners[ev] || []).push(fn); }},
          }},
          fetch: async (url) => {{
            const s = String(url);
            fetchedUrls.push(s);
            if (s.startsWith("/api/incidents/stats/summary")) {{
              return {{
                ok: true,
                json: async () => ({{
                  success: true,
                  statistics: mode === "empty"
                    ? {{ total_incidents: 0, pending_review: 0, evidence_backed_count: 0 }}
                    : {{ total_incidents: 1, pending_review: 1, evidence_backed_count: 1 }},
                }}),
              }};
            }}
            if (s.startsWith("/api/incidents/evidence-review")) {{
              const incidents = mode === "empty" ? [] : [{{
                id: "inc_saved_1",
                video_id: "vid_1",
                session_id: "ses_1",
                source_filename: "clip.mp4",
                track_id: 2,
                track_display: "Track #2",
                behaviour_label: "Fight",
                confidence: 0.9,
                risk_level: "High",
                start_frame: 10,
                end_frame: 20,
                event_time_sec: 1.0,
                review_status: "pending",
                has_evidence: true,
                evidence_url: "/api/incidents/inc_saved_1/evidence",
                evidence_items: [{{ evidence_id: "ev_1", url: "/api/incidents/inc_saved_1/evidence", frame_idx: 10, timestamp_sec: 1.0 }}],
              }}];
              return {{ ok: true, json: async () => ({{ success: true, total_count: incidents.length, incidents }}) }};
            }}
            if (s.startsWith("/api/incidents")) {{
              return {{ ok: true, json: async () => ({{ success: true, total_count: 0, incidents: [] }}) }};
            }}
            return {{ ok: true, json: async () => ({{}}) }};
          }},
        }};
        sandbox.window.document = sandbox.document;
        vm.runInNewContext(fs.readFileSync(JS_PATH, "utf-8"), sandbox);

        (async () => {{
          for (const fn of (docListeners["DOMContentLoaded"] || [])) await fn();
          await new Promise(r => setImmediate(r));
          await new Promise(r => setImmediate(r));

          // 1. Dashboard load must NOT open evidence panel or fetch evidence list
          assert.strictEqual(domMap["evidenceReviewPanel"].style.display, "none");
          assert.strictEqual(fetchedUrls.filter(u => u.includes("evidence-review")).length, 0);
          assert.strictEqual(domMap["incidentsTableBody"].children.length, 0);

          // 2. Click "View Saved Evidence" with empty database -> shows "No saved evidence available."
          await domMap["btnOpenEvidenceReview"].click();
          await new Promise(r => setImmediate(r));
          await new Promise(r => setImmediate(r));
          assert.strictEqual(domMap["evidenceReviewPanel"].style.display, "block");
          assert.strictEqual(domMap["evidenceReviewEmpty"].style.display, "flex");
          assert.strictEqual(domMap["evidenceReviewEmpty"].querySelector("p").textContent, "No saved evidence available.");

          // 3. Re-open with saved evidence -> card + zoom image inspection works
          await domMap["btnCloseEvidenceReview"].click();
          mode = "populated";
          await domMap["btnOpenEvidenceReview"].click();
          await new Promise(r => setImmediate(r));
          await new Promise(r => setImmediate(r));
          assert.strictEqual(domMap["evidenceReviewGrid"].children.length, 1);

          const card = domMap["evidenceReviewGrid"].children[0];
          const actionsRow = card.children[card.children.length - 1];
          const viewBtn = actionsRow.children[0];
          assert.strictEqual(viewBtn.textContent, "View Image");
          await viewBtn.click();
          assert.strictEqual(domMap["evidenceZoomModal"].style.display, "flex");
          assert.strictEqual(domMap["zoomModalImg"].src, "/api/incidents/inc_saved_1/evidence");

          console.log("SAVED_EVIDENCE_FLOW_OK");
        }})().catch(err => {{ console.error(err); process.exit(1); }});
    """).strip()

    proc = subprocess.run(["node", "-e", node_script], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Node DOM test failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "SAVED_EVIDENCE_FLOW_OK" in proc.stdout

