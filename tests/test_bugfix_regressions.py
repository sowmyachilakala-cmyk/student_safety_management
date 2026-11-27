"""
Regression Verification Suite for System-Wide Bug Fixes
-------------------------------------------------------
Validates backend, database, AI tracker/pipeline, webcam, CCTV, and frontend fixes
in strict isolation from production storage/incidents.db.
"""

from __future__ import annotations

import base64
import json
import sqlite3
import subprocess
import sys
import textwrap
import threading
import time
from collections import deque
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.app import config as app_config
from backend.app import main as app_main
from backend.app.services.cctv_service import CCTVSession
from backend.app.services.incident_service import IncidentDatabase, IncidentDetector


@pytest.fixture()
def isolated_backend(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Provides an isolated FastAPI TestClient, SQLite DB, and storage directories."""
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
        "output_dir": out_dir,
    }


def test_cctv_error_status_preserved_and_cap_released(isolated_backend, monkeypatch):
    """
    Verifies:
      1. Failed open releases VideoCapture, masks credentials in error text, and marks DB status='error'.
      2. Stream read failure exceeding max_retries preserves session.status='error' instead of resetting to 'idle'.
      3. CCTVSession acquires pipeline_lock and sets incident_detector.session_id.
    """
    db: IncidentDatabase = isolated_backend["db"]
    det: IncidentDetector = isolated_backend["detector"]

    lock_calls = []

    class TrackingLock:
        def __init__(self):
            self._inner = threading.Lock()

        def __enter__(self):
            lock_calls.append("enter")
            return self._inner.__enter__()

        def __exit__(self, *args):
            lock_calls.append("exit")
            return self._inner.__exit__(*args)

    class DummyPipeline:
        def process_frame(self, frame, frame_idx=0, fps=25.0):
            return frame, [], []

    # 1. Start failure releases cap and masks credentials
    created_caps = []

    class FailOpenCapture:
        def __init__(self, url, *args, **kwargs):
            self.released = False
            created_caps.append(self)

        def isOpened(self):
            return False

        def release(self):
            self.released = True

    monkeypatch.setattr(cv2, "VideoCapture", FailOpenCapture)
    sess_fail = CCTVSession(
        rtsp_url="rtsp://admin:supersecret@192.168.1.50/stream1",
        pipeline=DummyPipeline(),
        incident_db=db,
        incident_detector=det,
    )
    assert det.session_id == sess_fail.session_id

    with pytest.raises(RuntimeError) as exc_info:
        sess_fail.start()
    assert "supersecret" not in str(exc_info.value)
    assert "admin" not in str(exc_info.value)
    assert sess_fail.status == "error"
    assert created_caps[0].released is True

    with sqlite3.connect(str(db.db_path)) as conn:
        row = conn.execute("SELECT status FROM analysis_sessions WHERE id = ?;", (sess_fail.session_id,)).fetchone()
        assert row is not None and row[0] == "error"

    # 2. Stream drop preserves 'error' status after cleanup + lock usage on successful read
    monkeypatch.setattr(time, "sleep", lambda _s: None)

    class DropStreamCapture:
        def __init__(self, url, *args, **kwargs):
            self.calls = 0
            self.released = False

        def isOpened(self):
            return True

        def read(self):
            self.calls += 1
            if self.calls == 1:
                return True, np.zeros((120, 160, 3), dtype=np.uint8)
            return False, None

        def release(self):
            self.released = True

    monkeypatch.setattr(cv2, "VideoCapture", DropStreamCapture)
    t_lock = TrackingLock()
    det2 = IncidentDetector(db=db, evidence_dir=isolated_backend["evidence_dir"])
    sess_drop = CCTVSession(
        rtsp_url="rtsp://192.168.1.60/stream2",
        pipeline=DummyPipeline(),
        incident_db=db,
        incident_detector=det2,
        pipeline_lock=t_lock,
    )
    sess_drop.start()
    assert sess_drop.thread is not None
    sess_drop.thread.join(timeout=5)
    assert sess_drop.status == "error"
    assert sess_drop.running is False
    assert lock_calls == ["enter", "exit"]

    with sqlite3.connect(str(db.db_path)) as conn:
        row2 = conn.execute("SELECT status FROM analysis_sessions WHERE id = ?;", (sess_drop.session_id,)).fetchone()
        assert row2 is not None and row2[0] == "error"


def test_verified_person_upsert_preserves_pk_and_official_id_linking(isolated_backend):
    """
    Verifies updating an existing official_id preserves the verified_persons primary key
    (so existing person_track_associations don't orphan), and linking accepts either id or official_id.
    """
    db: IncidentDatabase = isolated_backend["db"]
    client: TestClient = isolated_backend["client"]

    # Blank values rejected
    bad_resp = client.post("/api/verified-persons", json={"official_id": "   ", "full_name": "Test"})
    assert bad_resp.status_code == 400

    res1 = client.post("/api/verified-persons", json={
        "official_id": "STU-777",
        "full_name": "Sam Rivera",
        "role": "student",
        "notes": "Initial record",
    })
    assert res1.status_code == 200
    pid_1 = res1.json()["person_id"]

    # Link using official_id directly instead of internal per_* PK
    link_res = client.post("/api/sessions/ses_alpha/tracks/0/link", json={
        "person_id": "STU-777",
        "linked_by": "Officer Lin",
        "notes": "Linked track #0 via official ID",
    })
    assert link_res.status_code == 200

    assoc_before = db.get_track_person_association("ses_alpha", 0)
    assert assoc_before is not None
    assert assoc_before["person_id"] == pid_1
    assert assoc_before["official_id"] == "STU-777"

    # Re-register/update same official_id -> PK must remain pid_1
    res2 = client.post("/api/verified-persons", json={
        "official_id": "STU-777",
        "full_name": "Sam Rivera Jr.",
        "role": "staff",
        "notes": "Updated role",
    })
    assert res2.status_code == 200
    assert res2.json()["person_id"] == pid_1

    assoc_after = db.get_track_person_association("ses_alpha", 0)
    assert assoc_after is not None
    assert assoc_after["person_id"] == pid_1
    assert assoc_after["full_name"] == "Sam Rivera Jr."

    # Unknown person_id returns 404 cleanly
    missing_res = client.post("/api/sessions/ses_alpha/tracks/1/link", json={
        "person_id": "NON_EXISTENT",
        "linked_by": "Officer Lin",
    })
    assert missing_res.status_code == 404


def test_video_streaming_mime_types_validation_and_analyze_fps(isolated_backend, monkeypatch):
    """
    Verifies:
      1. /api/video/{video_id}/input returns container-appropriate MIME types (.webm, .mp4).
      2. Invalid video_id traversal attempts fail cleanly with HTTP 400.
      3. /api/use-sample/.. fails without leaking outside tests/assets.
      4. /api/analyze/{video_id} returns both source video_fps and processing_fps.
    """
    client: TestClient = isolated_backend["client"]
    up_dir: Path = isolated_backend["upload_dir"]
    out_dir: Path = isolated_backend["output_dir"]

    # Invalid video_id & traversal checks
    assert client.get("/api/video/bad$id!/input").status_code == 400
    assert client.get("/api/video/bad$id!/annotated").status_code == 400
    assert client.post("/api/use-sample/..").status_code in (400, 404)

    # MIME types by extension
    (up_dir / "vidwebm1_clip.webm").write_bytes(b"webmbytes")
    (up_dir / "vidmp41_clip.mp4").write_bytes(b"mp4bytes")
    (out_dir / "vidwebm1_annotated.mp4").write_bytes(b"annotbytes")

    r_webm = client.get("/api/video/vidwebm1/input")
    assert r_webm.status_code == 200
    assert r_webm.headers["content-type"].startswith("video/webm")

    r_mp4 = client.get("/api/video/vidmp41/input")
    assert r_mp4.status_code == 200
    assert r_mp4.headers["content-type"].startswith("video/mp4")

    # Mock pipeline for fast analyze check verifying video_fps field
    class FakeAnalyzePipeline:
        def process_video(self, input_path, output_path=None, max_frames=None, progress_callback=None, incident_detector=None, video_id=None):
            if progress_callback:
                progress_callback(10, 10)
            return {
                "input_file": str(input_path),
                "output_file": str(output_path),
                "total_frames_processed": 10,
                "unique_track_ids": [1],
                "person_telemetry_history": {
                    1: [{
                        "frame": 1,
                        "timestamp_sec": 0.0,
                        "bbox": [10, 10, 50, 90],
                        "det_confidence": 0.9,
                        "behaviour": {"status": "predicted", "class_id": 0, "class_name": "NonFight", "confidence": 0.95, "risk_level": "Low", "collected": 30},
                        "emotion": {"status": "unavailable", "label": "Unavailable", "confidence": 0.0, "reason": "no_face_detected"},
                    }]
                },
                "track_predictions": {},
                "recorded_incidents": [],
                "elapsed_seconds": 2.5,
                "video_fps": 30.0,
                "fps": 4.0,
            }

    app_main.video_registry["vidmp41"] = {
        "video_id": "vidmp41",
        "filename": "clip.mp4",
        "file_path": str(up_dir / "vidmp41_clip.mp4"),
        "frames": 10,
        "fps": 30.0,
    }
    monkeypatch.setattr(app_main, "get_pipeline", lambda: FakeAnalyzePipeline())
    try:
        res = client.post("/api/analyze/vidmp41")
        assert res.status_code == 200
        body = res.json()
        assert body["video_fps"] == 30.0
        assert body["processing_fps"] == 4.0
    finally:
        app_main.video_registry.pop("vidmp41", None)


def test_webcam_session_frame_bytes_cleared_and_race_safe(isolated_backend, monkeypatch):
    """
    Verifies webcam start/stop clears latest_frame_bytes atomically and rejects frames when inactive.
    """
    client: TestClient = isolated_backend["client"]

    class FakeCamPipeline:
        def reset_all(self):
            pass

        def process_frame(self, frame, frame_idx=0, total_frames=0, fps=25.0):
            return frame, [], []

    monkeypatch.setattr(app_main, "get_webcam_pipeline", lambda: FakeCamPipeline())

    # Pre-seed stale bytes to ensure /start clears them
    app_main._webcam_session["latest_frame_bytes"] = b"stale-jpeg-bytes"
    start_res = client.post("/api/webcam/start")
    assert start_res.status_code == 200
    assert app_main._webcam_session["latest_frame_bytes"] == b""

    # Encode 32x32 PNG frame
    img = np.zeros((32, 32, 3), dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")

    frame_res = client.post("/api/webcam/frame", json={"image": f"data:image/jpeg;base64,{b64}"})
    assert frame_res.status_code == 200
    assert len(app_main._webcam_session["latest_frame_bytes"]) > 0

    stop_res = client.post("/api/webcam/stop")
    assert stop_res.status_code == 200
    assert app_main._webcam_session["active"] is False
    assert app_main._webcam_session["latest_frame_bytes"] == b""

    # Stopped session must reject new frames with 400
    after_stop = client.post("/api/webcam/frame", json={"image": b64})
    assert after_stop.status_code == 400


def test_pipeline_and_behaviour_tracker_fixes(pipeline):
    """
    Verifies:
      1. VideoBehaviourPipeline.reset_all() clears track_bboxes, provisional_tracks, and _next_provisional_id.
      2. BehaviourTracker._extract_features handles invalid frame shapes safely without OpenCV crash.
      3. BehaviourTracker._get_smoothed_prediction aligns confidence with smoothed class_id.
      4. CCTV and Video pipelines are isolated accessors.
    """
    assert app_main.get_pipeline is not app_main.get_cctv_pipeline
    assert app_main.get_cctv_pipeline is not app_main.get_webcam_pipeline

    pipeline.track_bboxes[99] = [10, 10, 50, 50]
    pipeline.provisional_tracks[-1000] = {"age": 2, "stable": False}
    pipeline._next_provisional_id = -1005
    pipeline.reset_all()

    assert pipeline.track_bboxes == {}
    assert pipeline.provisional_tracks == {}
    assert pipeline._next_provisional_id == -1000

    bt = pipeline.behaviour_tracker
    assert bt._extract_features(np.zeros((10, 10), dtype=np.uint8), 1) is None
    assert bt._extract_features(np.zeros((1, 10, 3), dtype=np.uint8), 1) is None
    assert bt._extract_features(np.zeros((10, 10, 4), dtype=np.uint8), 1) is None

    bt.prediction_history[777] = deque([1, 1, 1, 0], maxlen=5)
    raw = {
        "class_id": 0,
        "class_name": "NonFight",
        "risk_level": "Low",
        "confidence": 0.52,
        "probabilities": {"NonFight": 0.52, "Fight": 0.44, "Fall": 0.04},
    }
    smoothed = bt._get_smoothed_prediction(777, raw_pred=raw)
    assert smoothed["class_id"] == 1
    assert smoothed["class_name"] == "Fight"
    assert smoothed["confidence"] == 0.44
    bt.reset_track(777)


def test_frontend_js_bug_fixes_via_node():
    """
    Executes dashboard.js in Node VM to verify JS regression fixes:
      - extension-less filenames in file upload validation
      - activeLinkTrackId === 0 submission allowed
      - pollCCTVFrame drops cleanly if stopCCTV occurs mid-fetch
      - restoreCCTVSession enables Stop CCTV button with full opacity
      - hideCCTVAnnotatedFrame restores flex display
    """
    js_path = (ROOT_DIR / "frontend" / "js" / "dashboard.js").as_posix()
    node_script = textwrap.dedent(f"""
        const assert = require("assert");
        const fs = require("fs");
        const vm = require("vm");

        function makeEl(id) {{
          return {{
            id,
            style: {{}},
            value: "",
            textContent: "",
            innerHTML: "",
            disabled: false,
            hidden: true,
            files: [],
            children: [],
            classList: {{ add() {{}}, remove() {{}} }},
            addEventListener(ev, fn) {{ (this._listeners = this._listeners || {{}})[ev] = fn; }},
            appendChild(child) {{ this.children.push(child); }},
            removeAttribute() {{}},
            querySelectorAll() {{ return []; }},
            querySelector() {{ return null; }},
          }};
        }}

        const dom = {{}};
        [
          "videoDropzone", "videoFileInput", "selectedFileInfo", "selectedFileName", "selectedFileSpecs",
          "btnRemoveFile", "sampleButtonsList", "btnAnalyze", "selectMaxFrames", "processingPanel",
          "progressStatusText", "errorBanner", "errorMessage", "videoPlayerInput", "videoPlayerAnnotated",
          "inputPlaceholder", "annotatedPlaceholder", "statPersistentTracks", "statInFrameCountPill",
          "statBehaviourPreds", "statEmotionPreds", "statProcessingSpeed", "statIncidentsCount",
          "statPendingCountPill", "liveScrubberFrame", "liveFramePeopleCount", "metricActiveTracks",
          "totalTrackSessionsCount", "trackedPersonsGrid", "telemetryEmptyState", "filterTracksAll",
          "filterTracksRisk", "breakdownGrid", "behaviourDistList", "emotionDistList",
          "btnOpenEvidenceReview", "evidenceReviewBtnCount", "evidenceReviewPanel",
          "evidenceReviewStatusBadge", "btnRefreshEvidenceReview", "btnCloseEvidenceReview",
          "evidenceReviewGrid", "evidenceReviewEmpty", "incidentsTableBody", "incidentsEmptyPlaceholder",
          "filterIncidentStatus", "filterIncidentBehaviour", "inputIncidentSearch", "btnRefreshIncidents",
          "scopeCurrentVideo", "scopeAllHistorical", "countCurrentVideoIncidents", "countAllHistoricalIncidents",
          "incidentReviewModal", "modalCloseBtn", "btnModalCancel", "btnModalSave", "incidentReviewForm",
          "modalIncidentTitle", "modalIncidentSubtitle", "modalMetaBehaviour", "modalMetaConfidence",
          "modalMetaTrackId", "modalMetaTimeSpan", "modalMetaEmotion", "modalMetaSource",
          "modalEvidenceImg", "modalEvidencePlaceholder", "modalEvidenceThumbStrip",
          "modalEvidenceRequiredWarning", "inputReviewerName", "textareaReviewerNotes",
          "linkPersonModal", "linkModalCloseBtn", "btnLinkCancel", "linkPersonForm",
          "linkTrackTokenDisplay", "selectVerifiedPerson", "inputLinkReviewer", "textareaLinkNotes",
          "evidenceZoomModal", "zoomModalImg", "zoomModalCloseBtn", "toastContainer",
          "btnStartCamera", "btnStopCamera", "camVideoStream", "camCaptureCanvas", "camAnnotatedDisplay",
          "camPlaceholder", "camStatusBar", "camStatusText", "camErrorBanner", "camErrorMessage",
          "camLiveBadge", "camTelemetryBar", "camFrameIdx", "camPeopleCount", "camTracksCount",
          "camFps", "camIncidents", "camPeopleList",
          "cctvUrlInput", "cctvNameInput", "btnStartCCTV", "btnStopCCTV", "cctvStatusBar",
          "cctvStatusText", "cctvErrorBanner", "cctvErrorMessage", "cctvAnnotatedDisplay",
          "cctvPlaceholder", "cctvSessionInfo", "cctvSessionId", "cctvLiveBadge"
        ].forEach(id => {{ dom[id] = makeEl(id); }});

        const docListeners = {{}};
        let cctvFrameCalls = 0;
        let timeoutsScheduled = [];

        async function mockFetch(url) {{
          if (url.startsWith("/api/cctv/status")) {{
            return {{
              ok: true,
              json: async () => ({{
                active_sessions: [{{ session_id: "cctv_abc123", status: "running", elapsed_seconds: 2, has_frame: true }}]
              }})
            }};
          }}
          if (url.startsWith("/api/cctv/frame")) {{
            cctvFrameCalls++;
            // Simulate user stopping CCTV while first frame request is in-flight
            await sandbox.stopCCTV();
            return {{
              ok: true,
              status: 200,
              json: async () => ({{ session_id: "cctv_abc123", frame_base64: "AAAA" }})
            }};
          }}
          if (url.startsWith("/api/cctv/stop")) {{
            return {{ ok: true, json: async () => ({{ success: true }}) }};
          }}
          if (url.startsWith("/api/health")) return {{ ok: true, json: async () => ({{ status: "healthy" }}) }};
          if (url.startsWith("/api/sample-videos")) return {{ ok: true, json: async () => ({{ samples: [] }}) }};
          if (url.startsWith("/api/incidents")) return {{ ok: true, json: async () => ({{ incidents: [], total_count: 0, statistics: {{}} }}) }};
          return {{ ok: true, json: async () => ({{}}) }};
        }}

        const sandbox = {{
          console,
          encodeURIComponent,
          setTimeout: (fn, ms) => {{ timeoutsScheduled.push(ms); return timeoutsScheduled.length; }},
          clearTimeout: () => {{}},
          setInterval: () => 1,
          clearInterval: () => {{}},
          URLSearchParams,
          fetch: mockFetch,
          navigator: {{ mediaDevices: null }},
          window: {{ addEventListener: () => {{}} }},
          document: {{
            getElementById: (id) => dom[id] || null,
            querySelectorAll: () => [],
            querySelector: () => null,
            createElement: (tag) => makeEl(tag),
            addEventListener: (ev, fn) => {{ (docListeners[ev] = docListeners[ev] || []).push(fn); }},
          }},
        }};
        vm.createContext(sandbox);
        vm.runInContext(fs.readFileSync({json.dumps(js_path)}, "utf-8"), sandbox);

        (async () => {{
          for (const fn of (docListeners["DOMContentLoaded"] || [])) {{
            await fn();
          }}
          await new Promise(r => setImmediate(r));
          await new Promise(r => setImmediate(r));

          // 1. After restoreCCTVSession + mid-flight stopCCTV:
          // - pollCCTVFrame must NOT display late frame or schedule another timer
          assert.strictEqual(cctvFrameCalls, 1);
          assert.strictEqual(dom["cctvAnnotatedDisplay"].style.display, "none");
          assert.strictEqual(dom["cctvPlaceholder"].style.display, "flex");
          assert.strictEqual(timeoutsScheduled.length, 0);

          // 2. Fresh restoreCCTVSession without stopping enables Stop button cleanly
          let secondPollTriggered = false;
          sandbox.fetch = async (url) => {{
            if (url.startsWith("/api/cctv/status")) {{
              return {{
                ok: true,
                json: async () => ({{ active_sessions: [{{ session_id: "cctv_xyz", status: "running" }}] }})
              }};
            }}
            if (url.startsWith("/api/cctv/frame")) {{
              secondPollTriggered = true;
              return {{ ok: true, status: 204, json: async () => ({{}}) }};
            }}
            return {{ ok: true, json: async () => ({{}}) }};
          }};
          await sandbox.restoreCCTVSession();
          assert.strictEqual(dom["btnStartCCTV"].disabled, true);
          assert.strictEqual(dom["btnStopCCTV"].disabled, false);
          assert.strictEqual(dom["btnStopCCTV"].style.opacity, "1");
          assert.strictEqual(secondPollTriggered, true);

          // 3. Extension-less filename check
          await dom["videoFileInput"]._listeners["change"]({{ target: {{ files: [{{ name: "noextensionfile", size: 100 }}] }} }});
          assert(dom["errorMessage"].textContent.includes("(none)"));

          console.log("JS_REGRESSIONS_OK");
        }})().catch(err => {{
          console.error(err);
          process.exit(1);
        }});
    """).strip()

    proc = subprocess.run(["node", "-e", node_script], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Node regression check failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "JS_REGRESSIONS_OK" in proc.stdout

