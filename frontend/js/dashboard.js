/**
 * Student Safety Monitoring System - Frontend Dashboard Script
 * -------------------------------------------------------------
 * Connects UI to FastAPI backend video behaviour & emotion pipeline.
 * Real-time state management, video upload, sample video selection,
 * dual player synchronization, compact telemetry cards with accordion details,
 * live frame scrubber tracking, session scoping, and incident audit review.
 */

document.addEventListener("DOMContentLoaded", () => {
  // DOM Elements - Video Selection & Analysis
  const dropzone = document.getElementById("videoDropzone");
  const fileInput = document.getElementById("videoFileInput");
  const selectedFileInfo = document.getElementById("selectedFileInfo");
  const selectedFileName = document.getElementById("selectedFileName");
  const selectedFileSpecs = document.getElementById("selectedFileSpecs");
  const btnRemoveFile = document.getElementById("btnRemoveFile");
  const sampleButtonsContainer = document.getElementById("sampleButtonsList");
  const btnAnalyze = document.getElementById("btnAnalyze");
  const selectMaxFrames = document.getElementById("selectMaxFrames");

  const processingPanel = document.getElementById("processingPanel");
  const progressStatusText = document.getElementById("progressStatusText");
  const errorBanner = document.getElementById("errorBanner");
  const errorMessage = document.getElementById("errorMessage");

  const videoPlayerInput = document.getElementById("videoPlayerInput");
  const videoPlayerAnnotated = document.getElementById("videoPlayerAnnotated");
  const inputPlaceholder = document.getElementById("inputPlaceholder");
  const annotatedPlaceholder = document.getElementById("annotatedPlaceholder");

  // Summary Stat Elements
  const statPersistentTracks = document.getElementById("statPersistentTracks");
  const statInFrameCountPill = document.getElementById("statInFrameCountPill");
  const statBehaviourPreds = document.getElementById("statBehaviourPreds");
  const statEmotionPreds = document.getElementById("statEmotionPreds");
  const statProcessingSpeed = document.getElementById("statProcessingSpeed");
  const statIncidentsCount = document.getElementById("statIncidentsCount");
  const statPendingCountPill = document.getElementById("statPendingCountPill");

  // Telemetry Grid & Scrubber
  const liveScrubberFrame = document.getElementById("liveScrubberFrame");
  const liveFramePeopleCount = document.getElementById("liveFramePeopleCount");
  const metricActiveTracks = document.getElementById("metricActiveTracks");
  const totalTrackSessionsCount = document.getElementById("totalTrackSessionsCount");
  const filterTracksAll = document.getElementById("filterTracksAll");
  const filterTracksRisk = document.getElementById("filterTracksRisk");
  const trackedPersonsGrid = document.getElementById("trackedPersonsGrid");
  const emptyResultsPlaceholder = document.getElementById("emptyResultsPlaceholder");
  const statsBreakdownGrid = document.getElementById("statsBreakdownGrid");
  const behaviourDistList = document.getElementById("behaviourDistList");
  const emotionDistList = document.getElementById("emotionDistList");

  // Incident Management Elements
  const btnOpenEvidenceReview = document.getElementById("btnOpenEvidenceReview");
  const evidenceReviewBtnCount = document.getElementById("evidenceReviewBtnCount");
  const evidenceReviewPanel = document.getElementById("evidenceReviewPanel");
  const btnCloseEvidenceReview = document.getElementById("btnCloseEvidenceReview");
  const btnRefreshEvidenceReview = document.getElementById("btnRefreshEvidenceReview");
  const evidenceReviewQueueCount = document.getElementById("evidenceReviewQueueCount");
  const filterEvidenceReviewStatus = document.getElementById("filterEvidenceReviewStatus");
  const filterEvidenceReviewBehaviour = document.getElementById("filterEvidenceReviewBehaviour");
  const evidenceReviewLoading = document.getElementById("evidenceReviewLoading");
  const evidenceReviewGrid = document.getElementById("evidenceReviewGrid");
  const evidenceReviewEmpty = document.getElementById("evidenceReviewEmpty");

  const btnScopeCurrentVideo = document.getElementById("btnScopeCurrentVideo");
  const btnScopeHistorical = document.getElementById("btnScopeHistorical");
  const btnScopeReviewedHistory = document.getElementById("btnScopeReviewedHistory");
  const countCurrentVideoIncidents = document.getElementById("countCurrentVideoIncidents");
  const countAllHistoricalIncidents = document.getElementById("countAllHistoricalIncidents");
  const countReviewedHistoryIncidents = document.getElementById("countReviewedHistoryIncidents");
  const incidentScopeNotice = document.getElementById("incidentScopeNotice");

  const incidentsTableBody = document.getElementById("incidentsTableBody");
  const incidentsEmptyPlaceholder = document.getElementById("incidentsEmptyPlaceholder");
  const filterIncidentStatus = document.getElementById("filterIncidentStatus");
  const filterIncidentBehaviour = document.getElementById("filterIncidentBehaviour");
  const inputIncidentSearch = document.getElementById("inputIncidentSearch");
  const btnRefreshIncidents = document.getElementById("btnRefreshIncidents");

  // Incident Review Modal Elements
  const incidentReviewModal = document.getElementById("incidentReviewModal");
  const modalCloseBtn = document.getElementById("modalCloseBtn");
  const btnModalCancel = document.getElementById("btnModalCancel");
  const btnModalSave = document.getElementById("btnModalSave");
  const incidentReviewForm = document.getElementById("incidentReviewForm");
  const modalIncidentTitle = document.getElementById("modalIncidentTitle");
  const modalIncidentSubtitle = document.getElementById("modalIncidentSubtitle");
  const modalEvidenceImg = document.getElementById("modalEvidenceImg");
  const modalEvidencePlaceholder = document.getElementById("modalEvidencePlaceholder");
  const modalEvidenceThumbStrip = document.getElementById("modalEvidenceThumbStrip");
  const modalEvidenceRequiredWarning = document.getElementById("modalEvidenceRequiredWarning");
  const modalMetaBehaviour = document.getElementById("modalMetaBehaviour");
  const modalMetaConfidence = document.getElementById("modalMetaConfidence");
  const modalMetaTrackId = document.getElementById("modalMetaTrackId");
  const modalMetaTimeSpan = document.getElementById("modalMetaTimeSpan");
  const modalMetaEmotion = document.getElementById("modalMetaEmotion");
  const modalMetaSource = document.getElementById("modalMetaSource");
  const inputReviewerName = document.getElementById("inputReviewerName");
  const textareaReviewerNotes = document.getElementById("textareaReviewerNotes");

  // Verified Person Linkage Modal Elements
  const linkPersonModal = document.getElementById("linkPersonModal");
  const linkModalCloseBtn = document.getElementById("linkModalCloseBtn");
  const btnLinkCancel = document.getElementById("btnLinkCancel");
  const linkPersonForm = document.getElementById("linkPersonForm");
  const linkTrackTokenDisplay = document.getElementById("linkTrackTokenDisplay");
  const selectVerifiedPerson = document.getElementById("selectVerifiedPerson");
  const inputLinkReviewer = document.getElementById("inputLinkReviewer");
  const textareaLinkNotes = document.getElementById("textareaLinkNotes");

  const evidenceZoomModal = document.getElementById("evidenceZoomModal");
  const zoomModalCloseBtn = document.getElementById("zoomModalCloseBtn");
  const zoomModalImg = document.getElementById("zoomModalImg");
  const toastContainer = document.getElementById("toastContainer");

  // State
  let currentVideoId = null;
  let currentSessionId = null;
  let currentFile = null;
  let isProcessing = false;
  let activeReviewIncidentId = null;
  let activeLinkTrackId = null;
  let activeLinkSessionId = null;
  let activeLinkIncidentId = null;
  let isEvidenceReviewOpen = false;
  let evidenceReviewIncidents = [];
  let allLoadedIncidents = [];
  let incidentScope = "current"; // "current" | "historical"
  let latestTelemetryTimeline = {};
  let currentFPS = 25.0;
  let latestTrackedPeople = [];
  let trackFilterMode = "all"; // "all" | "risk"

  // Initialize
  checkSystemHealth();
  fetchSampleVideos();
  fetchIncidents();
  fetchIncidentStats();

  // ==========================================================================
  // 1. System Health Check
  // ==========================================================================
  async function checkSystemHealth() {
    try {
      const res = await fetch("/api/health");
      if (res.ok) {
        const data = await res.json();
        const healthBadge = document.getElementById("systemHealthBadge");
        if (healthBadge) {
          healthBadge.innerHTML = `<span class="pulse-dot"></span> 5 Models Online`;
        }
      }
    } catch (err) {
      console.warn("Backend health check warning:", err);
    }
  }

  // ==========================================================================
  // 2. Sample Videos Fetcher
  // ==========================================================================
  async function fetchSampleVideos() {
    try {
      const res = await fetch("/api/sample-videos");
      if (!res.ok) return;
      const data = await res.json();
      const samples = data.samples || [];

      if (samples.length === 0) {
        sampleButtonsContainer.innerHTML = `<div style="font-size:0.78rem;color:var(--text-muted);">No pre-loaded sample videos available.</div>`;
        return;
      }

      sampleButtonsContainer.innerHTML = "";
      samples.forEach(sample => {
        const btn = document.createElement("button");
        btn.className = "sample-btn";
        btn.id = `sample-${sample.filename.replace(/[^a-zA-Z0-9]/g, "_")}`;
        btn.innerHTML = `
          <span>${escapeHtml(sample.filename)}</span>
          <span class="sample-specs">${escapeHtml(sample.frames)} frames · ${escapeHtml(sample.fps)} FPS · ${escapeHtml(sample.duration_sec)}s</span>
        `;
        btn.addEventListener("click", () => selectSampleVideo(sample.filename, btn));
        sampleButtonsContainer.appendChild(btn);
      });
    } catch (err) {
      console.warn("Could not fetch sample videos:", err);
    }
  }

  async function selectSampleVideo(filename, buttonEl) {
    if (isProcessing) return;
    clearError();

    document.querySelectorAll(".sample-btn").forEach(b => b.classList.remove("active"));
    buttonEl.classList.add("active");

    showProcessing(true, `Selecting sample video: ${filename}...`);

    try {
      const res = await fetch(`/api/use-sample/${encodeURIComponent(filename)}`, { method: "POST" });
      if (!res.ok) {
        const err = await res.json();
        throw new Error(err.detail || "Failed to select sample video.");
      }

      const meta = await res.json();
      currentVideoId = meta.video_id;
      currentSessionId = null;
      currentFPS = meta.fps || 25.0;
      currentFile = null;

      displayFileSelection({
        name: meta.filename,
        size: meta.file_size,
        frames: meta.frames,
        fps: meta.fps,
        duration: meta.duration_sec,
        previewUrl: meta.preview_url,
      });

      setVideoSource(videoPlayerInput, meta.preview_url, inputPlaceholder);
      resetAnnotatedPlayer();
      btnAnalyze.disabled = false;

      // Reset telemetry and refresh scoped incidents
      resetTelemetryView();
      fetchIncidents();
      fetchIncidentStats();
    } catch (err) {
      showError(err.message);
    } finally {
      showProcessing(false);
    }
  }

  // ==========================================================================
  // 3. File Upload & Drag-and-Drop
  // ==========================================================================
  dropzone.addEventListener("click", () => {
    if (!isProcessing) fileInput.click();
  });

  dropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    if (!isProcessing) dropzone.classList.add("drag-over");
  });

  dropzone.addEventListener("dragleave", () => {
    dropzone.classList.remove("drag-over");
  });

  dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropzone.classList.remove("drag-over");
    if (isProcessing) return;

    if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
      handleFileSelected(e.dataTransfer.files[0]);
    }
  });

  fileInput.addEventListener("change", (e) => {
    if (e.target.files && e.target.files.length > 0) {
      handleFileSelected(e.target.files[0]);
    }
  });

  btnRemoveFile.addEventListener("click", resetUploadState);

  async function handleFileSelected(file) {
    clearError();
    document.querySelectorAll(".sample-btn").forEach(b => b.classList.remove("active"));

    const validExtensions = [".mp4", ".avi", ".mov", ".mkv", ".webm"];
    const dotIdx = file.name.lastIndexOf(".");
    const ext = dotIdx > 0 ? file.name.substring(dotIdx).toLowerCase() : "";

    if (!validExtensions.includes(ext)) {
      showError(`Unsupported file format '${ext || "(none)"}'. Please choose an MP4, AVI, MOV, MKV, or WEBM video.`);
      return;
    }

    if (file.size === 0) {
      showError("The selected video file is empty (0 bytes).");
      return;
    }

    currentFile = file;
    showProcessing(true, `Uploading & validating ${file.name}...`);
    btnAnalyze.disabled = true;

    const formData = new FormData();
    formData.append("file", file);

    try {
      const res = await fetch("/api/upload", {
        method: "POST",
        body: formData,
      });

      if (!res.ok) {
        const err = await res.json();
        throw new Error(err.detail || "Upload validation failed.");
      }

      const meta = await res.json();
      currentVideoId = meta.video_id;
      currentSessionId = null;
      currentFPS = meta.fps || 25.0;

      displayFileSelection({
        name: meta.filename,
        size: meta.file_size,
        frames: meta.frames,
        fps: meta.fps,
        duration: meta.duration_sec,
        previewUrl: meta.preview_url,
      });

      setVideoSource(videoPlayerInput, meta.preview_url, inputPlaceholder);
      resetAnnotatedPlayer();
      btnAnalyze.disabled = false;

      resetTelemetryView();
      fetchIncidents();
      fetchIncidentStats();
    } catch (err) {
      showError(err.message);
      resetUploadState();
    } finally {
      showProcessing(false);
    }
  }

  function displayFileSelection(meta) {
    selectedFileName.textContent = meta.name;
    const sizeMb = (meta.size / (1024 * 1024)).toFixed(2);
    selectedFileSpecs.textContent = `${sizeMb} MB · ${meta.frames || '?'} frames · ${meta.fps || 25} FPS · ${meta.duration || 0}s`;
    selectedFileInfo.style.display = "flex";
  }

  function resetUploadState() {
    currentVideoId = null;
    currentSessionId = null;
    currentFile = null;
    fileInput.value = "";
    selectedFileInfo.style.display = "none";
    btnAnalyze.disabled = true;
    document.querySelectorAll(".sample-btn").forEach(b => b.classList.remove("active"));

    setVideoSource(videoPlayerInput, null, inputPlaceholder);
    resetAnnotatedPlayer();
    resetTelemetryView();
    fetchIncidents();
    fetchIncidentStats();
    clearError();
  }

  function resetTelemetryView() {
    latestTrackedPeople = [];
    latestTelemetryTimeline = {};
    if (trackedPersonsGrid) trackedPersonsGrid.innerHTML = "";
    if (emptyResultsPlaceholder) {
      emptyResultsPlaceholder.style.display = "block";
      emptyResultsPlaceholder.textContent = "Run video analysis to inspect tracked students, body behaviour classes, and facial emotions.";
    }
    if (statsBreakdownGrid) statsBreakdownGrid.style.display = "none";
    if (liveScrubberFrame) liveScrubberFrame.textContent = "Frame —";
    if (liveFramePeopleCount) liveFramePeopleCount.textContent = "0 detected";
    if (metricActiveTracks) metricActiveTracks.textContent = "0";
    if (totalTrackSessionsCount) totalTrackSessionsCount.textContent = "0";
    if (statInFrameCountPill) statInFrameCountPill.style.display = "none";
  }

  // ==========================================================================
  // 4. Video Analysis Execution
  // ==========================================================================
  btnAnalyze.addEventListener("click", async () => {
    if (!currentVideoId || isProcessing) return;

    clearError();
    const maxFrames = selectMaxFrames.value;
    const isSample = Boolean(maxFrames);
    const msg = isSample 
      ? `Processing Fast Test Sample (${maxFrames} frames)...`
      : `Processing Full Video across all frames (YOLO11 + Pose BiLSTM + BlazeFace + Emotion)...`;
    showProcessing(true, msg);
    btnAnalyze.disabled = true;

    const progressBarFill = document.querySelector(".progress-bar-fill");
    if (progressBarFill) {
      progressBarFill.classList.add("determinate");
      progressBarFill.style.width = "0%";
    }

    const url = maxFrames 
      ? `/api/analyze/${encodeURIComponent(currentVideoId)}?max_frames=${encodeURIComponent(maxFrames)}`
      : `/api/analyze/${encodeURIComponent(currentVideoId)}`;

    const pollInterval = setInterval(async () => {
      try {
        const progRes = await fetch(`/api/progress/${encodeURIComponent(currentVideoId)}`);
        if (progRes.ok) {
          const prog = await progRes.json();
          if (prog.status === "processing" && prog.total_frames > 0) {
            processingAutoElapsed = false;
            const scopeLabel = isSample ? `Sample (${maxFrames}f)` : `Full Video`;
            progressStatusText.textContent = `Analyzing ${scopeLabel}: Frame ${prog.current_frame}/${prog.total_frames} (${prog.percent}%) · ${prog.fps} FPS`;
            if (progressBarFill) {
              progressBarFill.style.width = `${Math.min(100, prog.percent)}%`;
            }
          }
        }
      } catch (e) {}
    }, 500);

    try {
      const res = await fetch(url, { method: "POST" });
      if (!res.ok) {
        const err = await res.json();
        throw new Error(err.detail || "Video analysis failed on server.");
      }

      if (progressBarFill) {
        progressBarFill.style.width = "100%";
      }
      const data = await res.json();
      currentSessionId = data.session_id;
      currentFPS = data.video_fps || currentFPS || 25.0;
      renderAnalysisResults(data);
    } catch (err) {
      showError(err.message);
    } finally {
      clearInterval(pollInterval);
      showProcessing(false);
      btnAnalyze.disabled = false;
      if (progressBarFill) {
        progressBarFill.classList.remove("determinate");
        progressBarFill.style.width = "100%";
      }
    }
  });

  // ==========================================================================
  // 5. Results & Telemetry Rendering (Simplified, Clutter-Free)
  // ==========================================================================
  function renderAnalysisResults(data) {
    // 1. Mount Annotated Video Player
    const annotatedUrl = data.video_urls.annotated;
    setVideoSource(videoPlayerAnnotated, annotatedUrl, annotatedPlaceholder);

    // 2. Populate Header Stats Cards
    const stats = data.statistics;
    statPersistentTracks.textContent = stats.persistent_tracks_count;
    statBehaviourPreds.textContent = stats.total_behaviour_predictions;
    statEmotionPreds.textContent = stats.total_emotion_predictions;
    statProcessingSpeed.textContent = `${data.processing_fps} FPS`;

    // 3. Update Telemetry Context Bar
    if (metricActiveTracks) metricActiveTracks.textContent = stats.persistent_tracks_count;
    if (totalTrackSessionsCount) totalTrackSessionsCount.textContent = stats.total_observed_tracks_count || stats.persistent_tracks_count;
    if (liveFramePeopleCount) liveFramePeopleCount.textContent = `${stats.current_visible_detections || 0} detected`;
    if (liveScrubberFrame) liveScrubberFrame.textContent = `Frame ${data.total_frames_processed}`;

    if (statInFrameCountPill) {
      statInFrameCountPill.textContent = `${stats.current_visible_detections || 0} in Frame`;
      statInFrameCountPill.style.display = "inline-block";
    }

    // 4. Save Timeline and Render Tracked Individuals Grid
    latestTrackedPeople = data.tracked_people || [];
    renderTrackedPeopleGrid();

    // 5. Render Distribution Bars
    renderDistributions(stats.behaviour_distribution, stats.emotion_distribution);
    statsBreakdownGrid.style.display = "grid";

    // 6. Refresh Incident Management Log
    fetchIncidents();
    fetchIncidentStats();
    if (data.recorded_incidents_count && data.recorded_incidents_count > 0) {
      showToast(`Detected & recorded ${data.recorded_incidents_count} high-risk security incident(s) for review.`, "success");
    }
  }

  function renderTrackedPeopleGrid() {
    if (!trackedPersonsGrid) return;

    let filtered = latestTrackedPeople;
    if (trackFilterMode === "risk") {
      filtered = latestTrackedPeople.filter(p => {
        const b = p.latest_behaviour || {};
        const risk = (b.risk_level || "").toLowerCase();
        const cname = (b.class_name || "").toLowerCase();
        return risk === "high" || cname.includes("fight") || cname.includes("fall");
      });
    }

    if (filtered.length === 0) {
      emptyResultsPlaceholder.style.display = "block";
      emptyResultsPlaceholder.textContent = trackFilterMode === "risk"
        ? "No tracks currently exhibiting High-Risk behaviour."
        : "No individuals were detected or tracked in this video segment.";
      trackedPersonsGrid.innerHTML = "";
    } else {
      emptyResultsPlaceholder.style.display = "none";
      trackedPersonsGrid.innerHTML = "";

      filtered.forEach(person => {
        const card = createPersonTelemetryCard(person);
        trackedPersonsGrid.appendChild(card);
      });
    }
  }

  // Filter Chip Event Listeners
  if (filterTracksAll) {
    filterTracksAll.addEventListener("click", () => {
      trackFilterMode = "all";
      filterTracksAll.classList.add("active");
      if (filterTracksRisk) filterTracksRisk.classList.remove("active");
      renderTrackedPeopleGrid();
    });
  }

  if (filterTracksRisk) {
    filterTracksRisk.addEventListener("click", () => {
      trackFilterMode = "risk";
      filterTracksRisk.classList.add("active");
      if (filterTracksAll) filterTracksAll.classList.remove("active");
      renderTrackedPeopleGrid();
    });
  }

  // Live Scrubber Synchronization on Video Playback
  function updateLiveScrubber(videoEl) {
    if (!videoEl || !videoEl.duration) return;
    const curTime = videoEl.currentTime;
    const curFrame = Math.max(1, Math.floor(curTime * currentFPS) + 1);
    if (liveScrubberFrame) {
      liveScrubberFrame.textContent = `Frame ${curFrame} (${curTime.toFixed(1)}s)`;
    }

    // Determine how many persistent tracks were active during this frame
    let activeNow = 0;
    latestTrackedPeople.forEach(p => {
      if (curFrame >= p.first_frame && curFrame <= p.last_frame) {
        activeNow++;
      }
    });

    if (liveFramePeopleCount) {
      liveFramePeopleCount.textContent = `${activeNow} detected in frame`;
    }
    if (statInFrameCountPill) {
      statInFrameCountPill.textContent = `${activeNow} in Frame`;
      statInFrameCountPill.style.display = activeNow > 0 ? "inline-block" : "none";
    }
  }

  videoPlayerAnnotated.addEventListener("timeupdate", () => updateLiveScrubber(videoPlayerAnnotated));
  videoPlayerInput.addEventListener("timeupdate", () => updateLiveScrubber(videoPlayerInput));

  function createPersonTelemetryCard(person) {
    const card = document.createElement("div");
    card.className = "person-card compact";

    const isTemp = person.is_temporary_id;
    const tidLabel = isTemp ? `Ephemeral Detection (${person.track_id})` : `Track ID #${person.track_id}`;
    const badgeClass = isTemp ? "badge-temporary" : "badge-persistent";
    const badgeText = isTemp ? "Untracked" : "Persistent Track";

    // Body behaviour evaluation
    const b = person.latest_behaviour;
    let bClassTag = "tag-collecting";
    let bLabelText = b.class_name || "Unavailable";
    let bSubNote = "";
    let isHighRisk = false;

    if (b.status === "predicted") {
      const risk = (b.risk_level || "").toLowerCase();
      if (risk === "high" || (bLabelText.includes("Fight") && !bLabelText.includes("Non"))) {
        bClassTag = "tag-fight";
        isHighRisk = true;
      } else if (risk === "high" || bLabelText.includes("Fall")) {
        bClassTag = "tag-fight";
        isHighRisk = true;
      } else {
        bClassTag = "tag-normal";
      }
    } else if (b.status === "collecting") {
      const collected = b.collected || 0;
      if (collected > 0) {
        bLabelText = `Collecting ${collected}/30`;
        bSubNote = `Gathering observation sequence (${collected}/30 frames)`;
      } else {
        bLabelText = "Pose Unavailable";
        bSubNote = "Keypoints unresolvable in pose detector (occlusion / partial body)";
      }
    } else {
      bLabelText = "Pose Unavailable";
      bSubNote = "Pose keypoints unresolvable (e.g. occlusion, distant subject, non-frontal view)";
    }

    const bConfidenceText = b.status === "predicted" 
      ? `${(b.confidence * 100).toFixed(1)}%` 
      : `${b.confidence.toFixed(2)}`;

    // Facial emotion evaluation
    const e = person.latest_emotion;
    const isAvailable = e.status === "available";
    let eClassTag = isAvailable ? `tag-${(e.label || "").toLowerCase()}` : "tag-unavailable";
    let eLabelText = isAvailable ? e.label : "Unavailable";
    let eConfidenceText = isAvailable ? `${(e.confidence * 100).toFixed(1)}%` : "0.0%";

    let eReasonText = "";
    if (!isAvailable) {
      if (e.reason === "no_face_detected") {
        eReasonText = "No face detected in upper head zone (occluded or turned)";
      } else if (e.reason === "face_ambiguous") {
        eReasonText = "Ambiguous face match between overlapping individuals (rejected)";
      } else {
        eReasonText = "Face detection unassociated or uncertain";
      }
    }

    const riskBadge = isHighRisk 
      ? `<span class="badge-status-pill dismissed" style="background:rgba(244,63,94,0.2);color:#fda4af;font-size:0.68rem;padding:2px 6px;">Altercation Detected</span>`
      : `<span class="badge-status-pill reviewed" style="font-size:0.68rem;padding:2px 6px;">Normal Activity</span>`;

    card.innerHTML = `
      <!-- Compact Summary Header -->
      <div class="person-card-header">
        <div class="person-id-badge">
          <span>${escapeHtml(tidLabel)}</span>
          <span class="badge-pill ${escapeHtml(badgeClass)}">${escapeHtml(badgeText)}</span>
          ${riskBadge}
        </div>
        <div class="person-frames-meta">
          Frame ${escapeHtml(person.first_frame)}–${escapeHtml(person.last_frame)} (${escapeHtml(person.first_timestamp_sec)}s–${escapeHtml(person.last_timestamp_sec)}s) · ${escapeHtml(person.total_frames_tracked)} frames
        </div>
      </div>

      <!-- Compact Row: Behaviour & Emotion Quick Pills -->
      <div class="person-card-compact-row">
        <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;">
          <span class="prediction-tag ${escapeHtml(bClassTag)}" style="font-size:0.78rem;">● Body: ${escapeHtml(bLabelText)} (${escapeHtml(bConfidenceText)})</span>
          <span class="prediction-tag ${escapeHtml(eClassTag)}" style="font-size:0.78rem;">● Face: ${escapeHtml(eLabelText)} (${isAvailable ? escapeHtml(eConfidenceText) : '—'})</span>
        </div>
        <button class="btn-track-toggle" id="btn-toggle-${escapeHtml(person.track_id)}">
          <span>▼ Full Telemetry</span>
        </button>
      </div>

      <!-- Expandable Telemetry Details Accordion (Hidden by default) -->
      <div class="person-card-details" id="details-${escapeHtml(person.track_id)}" style="display: none;">
        <!-- Branch 1: Body Behaviour -->
        <div class="branch-block">
          <div class="branch-title">
            <span>Body Behaviour Telemetry</span>
            <span>${b.status === "predicted" ? "BiLSTM Model" : "Buffer Gathering"}</span>
          </div>
          <div class="branch-badge-row">
            <span class="prediction-tag ${bClassTag}">● ${bLabelText}</span>
            <span class="conf-tag">Conf: ${bConfidenceText}</span>
          </div>
          ${bSubNote ? `<div class="unavailable-reason">ℹ ${bSubNote}</div>` : ""}
        </div>

        <!-- Branch 2: Facial Emotion -->
        <div class="branch-block">
          <div class="branch-title">
            <span>Facial Emotion Telemetry</span>
            <span>${isAvailable ? "EfficientNetB0" : "Unassociated"}</span>
          </div>
          <div class="branch-badge-row">
            <span class="prediction-tag ${eClassTag}">● ${eLabelText}</span>
            <span class="conf-tag">${isAvailable ? `Conf: ${eConfidenceText}` : "—"}</span>
          </div>
          ${eReasonText ? `<div class="unavailable-reason">ℹ ${eReasonText}</div>` : ""}
        </div>

        <!-- Ethical & Verified Link Section -->
        <div style="display:flex;justify-content:space-between;align-items:center;padding-top:6px;border-top:1px dashed var(--border-subtle);flex-wrap:wrap;gap:6px;">
          <span style="font-size:0.7rem;color:var(--text-muted);">
            ℹ Temporary YOLO11 tracking ID — not a verified student identity.
          </span>
          <button class="btn-link-person" id="btn-link-person-${person.track_id}">
            🔗 Link to Registered Student/Staff
          </button>
        </div>
      </div>
    `;

    // Accordion Toggle Event
    const btnToggle = card.querySelector(`#btn-toggle-${person.track_id}`);
    const detailsContainer = card.querySelector(`#details-${person.track_id}`);
    btnToggle.addEventListener("click", () => {
      const isExpanded = detailsContainer.style.display !== "none";
      detailsContainer.style.display = isExpanded ? "none" : "flex";
      btnToggle.innerHTML = isExpanded ? "<span>▼ Full Telemetry</span>" : "<span>▲ Collapse</span>";
    });

    // Person Linkage Button Event
    const btnLink = card.querySelector(`#btn-link-person-${person.track_id}`);
    if (btnLink) {
      btnLink.addEventListener("click", () => openLinkPersonModal(person.track_id));
    }

    return card;
  }

  function renderDistributions(behDist, emoDist) {
    const totalBeh = Object.values(behDist).reduce((a, b) => a + b, 0) || 1;
    behaviourDistList.innerHTML = Object.entries(behDist).map(([cls, count]) => {
      const pct = ((count / totalBeh) * 100).toFixed(1);
      let color = "var(--accent-primary)";
      if (cls === "Fight") color = "var(--accent-rose)";
      else if (cls === "Fall") color = "var(--accent-orange)";
      else if (cls === "NonFight") color = "var(--accent-emerald)";
      else if (cls === "Collecting") color = "var(--accent-amber)";
      else if (cls === "Unavailable") color = "var(--text-muted)";

      return `
        <div class="dist-item">
          <div class="dist-item-top">
            <span>${cls}</span>
            <span>${count} (${pct}%)</span>
          </div>
          <div class="dist-bar-bg">
            <div class="dist-bar-fill" style="width: ${pct}%; background: ${color};"></div>
          </div>
        </div>
      `;
    }).join("");

    const totalEmo = Object.values(emoDist).reduce((a, b) => a + b, 0) || 1;
    emotionDistList.innerHTML = Object.entries(emoDist).map(([cls, count]) => {
      const pct = ((count / totalEmo) * 100).toFixed(1);
      let color = "var(--accent-cyan)";
      if (cls === "Unavailable") color = "var(--text-muted)";
      else if (cls === "Happy") color = "var(--accent-emerald)";
      else if (cls === "Angry") color = "var(--accent-rose)";

      return `
        <div class="dist-item">
          <div class="dist-item-top">
            <span>${cls}</span>
            <span>${count} (${pct}%)</span>
          </div>
          <div class="dist-bar-bg">
            <div class="dist-bar-fill" style="width: ${pct}%; background: ${color};"></div>
          </div>
        </div>
      `;
    }).join("");
  }

  // ==========================================================================
  // 6. Helpers & UI Utilities
  // ==========================================================================
  function setVideoSource(videoEl, src, placeholderEl) {
    if (src) {
      const cacheBustSrc = src.includes("?") ? `${src}&_t=${Date.now()}` : `${src}?_t=${Date.now()}`;
      videoEl.src = cacheBustSrc;
      videoEl.style.display = "block";
      if (placeholderEl) placeholderEl.style.display = "none";
      videoEl.load();
    } else {
      videoEl.removeAttribute("src");
      videoEl.style.display = "none";
      if (placeholderEl) placeholderEl.style.display = "flex";
    }
  }

  videoPlayerAnnotated.addEventListener("error", () => {
    if (videoPlayerAnnotated.src) {
      console.warn("Annotated player error:", videoPlayerAnnotated.error);
      showError("The browser encountered an error decoding or playing the annotated output video.");
    }
  });

  function resetAnnotatedPlayer() {
    setVideoSource(videoPlayerAnnotated, null, annotatedPlaceholder);
  }

  let processingTimer = null;
  let processingStart = 0;
  let processingAutoElapsed = true;

  function showProcessing(show, text = "Processing...") {
    isProcessing = show;
    if (processingTimer) {
      clearInterval(processingTimer);
      processingTimer = null;
    }
    if (show) {
      processingStart = Date.now();
      processingAutoElapsed = true;
      progressStatusText.textContent = text;
      processingPanel.style.display = "block";
      processingTimer = setInterval(() => {
        if (!processingAutoElapsed) return;
        const sec = Math.floor((Date.now() - processingStart) / 1000);
        progressStatusText.textContent = `${text} (${sec}s elapsed)`;
      }, 1000);
    } else {
      processingPanel.style.display = "none";
    }
  }

  function showError(msg) {
    errorMessage.textContent = msg;
    errorBanner.style.display = "block";
  }

  function clearError() {
    errorMessage.textContent = "";
    errorBanner.style.display = "none";
  }

  // ==========================================================================
  // 7. Incident Management & Evidence-Backed Review Log Logic
  // ==========================================================================

  function escapeHtml(val) {
    if (val === null || val === undefined) return "";
    return String(val)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function formatIncidentCreatedAt(ts) {
    if (!ts) return "—";
    try {
      return new Date(Number(ts) * 1000).toLocaleString();
    } catch (e) {
      return "—";
    }
  }

  if (btnOpenEvidenceReview) {
    btnOpenEvidenceReview.addEventListener("click", () => {
      if (isEvidenceReviewOpen) {
        closeEvidenceReview();
      } else {
        openEvidenceReview();
      }
    });
  }

  if (btnCloseEvidenceReview) {
    btnCloseEvidenceReview.addEventListener("click", closeEvidenceReview);
  }

  if (btnRefreshEvidenceReview) {
    btnRefreshEvidenceReview.addEventListener("click", () => {
      fetchEvidenceReviewIncidents(true);
      fetchIncidentStats();
      showToast("Evidence-backed review queue refreshed.", "success");
    });
  }

  if (filterEvidenceReviewStatus) {
    filterEvidenceReviewStatus.addEventListener("change", () => fetchEvidenceReviewIncidents(false));
  }

  if (filterEvidenceReviewBehaviour) {
    filterEvidenceReviewBehaviour.addEventListener("change", () => fetchEvidenceReviewIncidents(false));
  }

  function openEvidenceReview() {
    isEvidenceReviewOpen = true;
    if (evidenceReviewPanel) evidenceReviewPanel.style.display = "block";
    if (btnOpenEvidenceReview) {
      btnOpenEvidenceReview.classList.add("active");
      btnOpenEvidenceReview.setAttribute("aria-expanded", "true");
    }
    fetchEvidenceReviewIncidents(false);
  }

  function closeEvidenceReview() {
    isEvidenceReviewOpen = false;
    if (evidenceReviewPanel) evidenceReviewPanel.style.display = "none";
    if (btnOpenEvidenceReview) {
      btnOpenEvidenceReview.classList.remove("active");
      btnOpenEvidenceReview.setAttribute("aria-expanded", "false");
    }
  }

  function deduplicateIncidents(items) {
    const seen = new Set();
    const result = [];
    for (const item of items || []) {
      if (!item || !item.id || seen.has(item.id)) continue;
      seen.add(item.id);
      result.push(item);
    }
    return result;
  }

  async function fetchEvidenceReviewIncidents(forceRefresh = false) {
    if (!isEvidenceReviewOpen) return;
    if (evidenceReviewLoading) evidenceReviewLoading.style.display = "block";
    if (evidenceReviewEmpty) evidenceReviewEmpty.style.display = "none";

    try {
      const params = new URLSearchParams();
      const statusVal = (filterEvidenceReviewStatus && filterEvidenceReviewStatus.value) ? filterEvidenceReviewStatus.value : "pending";
      const behVal = filterEvidenceReviewBehaviour ? filterEvidenceReviewBehaviour.value : "";
      params.append("status", statusVal);
      if (behVal) params.append("behaviour", behVal);
      if (forceRefresh) params.append("refresh", "true");
      params.append("limit", "100");

      const res = await fetch(`/api/incidents/evidence-review?${params.toString()}`);
      if (!res.ok) {
        throw new Error("Could not load evidence-backed incidents from server.");
      }
      const data = await res.json();
      const items = deduplicateIncidents(
        (data.incidents || []).filter(i => i.has_evidence && i.evidence_url)
      );
      evidenceReviewIncidents = items;

      if (evidenceReviewQueueCount) {
        const total = typeof data.total_count === "number" ? data.total_count : items.length;
        evidenceReviewQueueCount.textContent = `${total} eligible`;
      }
      renderEvidenceReviewCards(items);
    } catch (err) {
      console.warn("Could not fetch evidence-backed incidents:", err);
      if (evidenceReviewGrid) evidenceReviewGrid.innerHTML = "";
      if (evidenceReviewEmpty) {
        evidenceReviewEmpty.style.display = "flex";
        const msgEl = evidenceReviewEmpty.querySelector("p");
        if (msgEl) msgEl.textContent = "Unable to load evidence-backed incidents right now.";
      }
    } finally {
      if (evidenceReviewLoading) evidenceReviewLoading.style.display = "none";
    }
  }

  function renderEvidenceReviewCards(incidents) {
    if (!evidenceReviewGrid) return;
    evidenceReviewGrid.innerHTML = "";

    if (!incidents || incidents.length === 0) {
      if (evidenceReviewEmpty) {
        const msgEl = evidenceReviewEmpty.querySelector("p");
        const curStatus = (filterEvidenceReviewStatus && filterEvidenceReviewStatus.value) || "pending";
        const hasFilter = Boolean(
          (curStatus && !["pending", "all"].includes(curStatus)) ||
          (filterEvidenceReviewBehaviour && filterEvidenceReviewBehaviour.value)
        );
        if (msgEl) {
          msgEl.textContent = hasFilter
            ? "No saved evidence matches the selected filter."
            : "No saved evidence available.";
        }
        evidenceReviewEmpty.style.display = "flex";
      }
      return;
    }

    if (evidenceReviewEmpty) evidenceReviewEmpty.style.display = "none";

    incidents.forEach(inc => {
      if (!inc.has_evidence || !inc.evidence_url) return;

      const card = document.createElement("article");
      card.className = "evidence-review-card";
      card.dataset.incidentId = inc.id;

      const evidenceItems = Array.isArray(inc.evidence_items) && inc.evidence_items.length > 0
        ? inc.evidence_items
        : [{ evidence_id: "primary", url: inc.evidence_url, frame_idx: inc.start_frame, timestamp_sec: inc.event_time_sec }];

      const primaryUrl = evidenceItems[0].url || inc.evidence_url;
      const confPct = Math.round((inc.confidence || 0) * 100);
      const isFight = (inc.behaviour_label || "").toLowerCase().includes("fight");
      const behBadgeClass = isFight ? "badge-event-fight" : "badge-event-fall";
      const trackLabel = inc.track_display || (inc.track_id !== null && inc.track_id !== undefined ? `Track #${inc.track_id}` : "Untracked");
      const canLinkPerson = Boolean(inc.has_evidence && inc.session_id && inc.track_id !== null && inc.track_id !== undefined && Number(inc.track_id) >= 0);

      // Media block
      const mediaBox = document.createElement("div");
      mediaBox.className = "evidence-card-media";

      const previewImg = document.createElement("img");
      previewImg.className = "evidence-card-preview-img";
      previewImg.src = primaryUrl;
      previewImg.alt = `Evidence screenshot for ${inc.id}`;
      previewImg.loading = "lazy";
      previewImg.title = "Click to zoom evidence screenshot";
      previewImg.addEventListener("click", () => openZoomModal(previewImg.src));
      previewImg.addEventListener("error", () => {
        previewImg.style.display = "none";
        const fallback = document.createElement("div");
        fallback.className = "evidence-card-fallback";
        fallback.textContent = "Evidence file unavailable or disappeared on disk. Click Refresh to re-validate.";
        mediaBox.appendChild(fallback);
      });
      mediaBox.appendChild(previewImg);
      card.appendChild(mediaBox);

      if (evidenceItems.length > 1) {
        const strip = document.createElement("div");
        strip.className = "evidence-thumb-strip";
        evidenceItems.forEach((item, idx) => {
          const thumbBtn = document.createElement("button");
          thumbBtn.type = "button";
          thumbBtn.className = `evidence-strip-item${idx === 0 ? " active" : ""}`;
          thumbBtn.title = `Frame ${item.frame_idx ?? "?"} (${item.timestamp_sec ?? "?"}s)`;
          const thumbImg = document.createElement("img");
          thumbImg.src = item.url;
          thumbImg.alt = `Evidence ${idx + 1}`;
          thumbImg.loading = "lazy";
          thumbImg.addEventListener("error", () => { thumbBtn.style.display = "none"; });
          thumbBtn.appendChild(thumbImg);
          thumbBtn.addEventListener("click", () => {
            previewImg.style.display = "block";
            previewImg.src = item.url;
            strip.querySelectorAll(".evidence-strip-item").forEach(b => b.classList.remove("active"));
            thumbBtn.classList.add("active");
          });
          strip.appendChild(thumbBtn);
        });
        card.appendChild(strip);
      }

      // Header badges: ID, Risk, Status
      const topRow = document.createElement("div");
      topRow.className = "evidence-card-top";
      topRow.innerHTML = `
        <div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap;">
          <span class="badge-inc-id">${escapeHtml(inc.id)}</span>
          <span class="${behBadgeClass}">${escapeHtml((inc.behaviour_label || "").toUpperCase())} (${confPct}%)</span>
        </div>
        <div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap;">
          <span class="badge-track-token">${escapeHtml(inc.risk_level || "High")} Risk</span>
          <span class="badge-status-pill ${escapeHtml(inc.review_status)}">${escapeHtml(inc.review_status)}</span>
        </div>
      `;
      card.appendChild(topRow);

      // Metadata Grid
      const metaGrid = document.createElement("div");
      metaGrid.className = "evidence-card-meta-grid";
      metaGrid.innerHTML = `
        <div class="evidence-card-meta-item">
          <span class="evidence-card-meta-label">Timestamp &amp; Span</span>
          <span class="evidence-card-meta-value">${escapeHtml(inc.event_time_sec)}s · Frame ${escapeHtml(inc.start_frame)}–${escapeHtml(inc.end_frame)}</span>
          <div style="font-size:0.68rem;color:var(--text-muted);margin-top:2px;">${escapeHtml(formatIncidentCreatedAt(inc.created_at))}</div>
        </div>
        <div class="evidence-card-meta-item">
          <span class="evidence-card-meta-label">Source</span>
          <span class="evidence-card-meta-value">${escapeHtml(inc.source_filename || "Video")}</span>
          <div style="font-size:0.68rem;color:var(--text-muted);margin-top:2px;">ID: ${escapeHtml(inc.video_id || "—")}</div>
        </div>
        <div class="evidence-card-meta-item">
          <span class="evidence-card-meta-label">Track &amp; Emotion</span>
          <span class="evidence-card-meta-value">${escapeHtml(trackLabel)}</span>
          <div style="font-size:0.68rem;color:var(--text-muted);margin-top:2px;">Face: ${escapeHtml(inc.associated_emotion || "Unavailable")}</div>
        </div>
        <div class="evidence-card-meta-item">
          <span class="evidence-card-meta-label">Evidence Files</span>
          <span class="evidence-card-meta-value">${evidenceItems.length} verified image${evidenceItems.length === 1 ? "" : "s"}</span>
          <div style="font-size:0.68rem;color:var(--text-muted);margin-top:2px;">${inc.reviewed_by ? `By ${escapeHtml(inc.reviewed_by)}` : "Awaiting audit"}</div>
        </div>
      `;
      card.appendChild(metaGrid);

      if (inc.reviewer_notes) {
        const notesEl = document.createElement("div");
        notesEl.style.cssText = "font-size:0.75rem;color:var(--text-secondary);padding:6px 8px;border-radius:6px;background:rgba(15,23,42,0.35);";
        notesEl.textContent = `Notes: ${inc.reviewer_notes}`;
        card.appendChild(notesEl);
      }

      // Action buttons
      const actionsRow = document.createElement("div");
      actionsRow.className = "evidence-card-actions";

      const btnViewImg = document.createElement("button");
      btnViewImg.type = "button";
      btnViewImg.className = "btn-secondary-sm";
      btnViewImg.textContent = "View Image";
      btnViewImg.title = "Open and inspect full-size saved evidence image";
      btnViewImg.addEventListener("click", () => openZoomModal(previewImg.src));
      actionsRow.appendChild(btnViewImg);

      const btnReview = document.createElement("button");
      btnReview.type = "button";
      btnReview.className = "btn-action-review";
      btnReview.textContent = inc.review_status === "pending" ? "Review & Audit" : "Update Review";
      btnReview.addEventListener("click", () => openReviewModal(inc.id));
      actionsRow.appendChild(btnReview);

      if (canLinkPerson) {
        const btnLink = document.createElement("button");
        btnLink.type = "button";
        btnLink.className = "btn-link-person";
        btnLink.style.marginTop = "0";
        btnLink.textContent = "Link Person";
        btnLink.addEventListener("click", () => openLinkPersonModal(inc.track_id, {
          sessionId: inc.session_id,
          incidentId: inc.id,
        }));
        actionsRow.appendChild(btnLink);
      }

      card.appendChild(actionsRow);
      evidenceReviewGrid.appendChild(card);
    });
  }

  if (btnScopeCurrentVideo) {
    btnScopeCurrentVideo.addEventListener("click", () => switchIncidentScope("current"));
  }

  if (btnScopeHistorical) {
    btnScopeHistorical.addEventListener("click", () => switchIncidentScope("historical"));
  }

  if (btnScopeReviewedHistory) {
    btnScopeReviewedHistory.addEventListener("click", () => switchIncidentScope("history"));
  }

  function switchIncidentScope(scope) {
    incidentScope = scope;
    if (btnScopeCurrentVideo) btnScopeCurrentVideo.classList.remove("active");
    if (btnScopeHistorical) btnScopeHistorical.classList.remove("active");
    if (btnScopeReviewedHistory) btnScopeReviewedHistory.classList.remove("active");

    if (scope === "current") {
      if (btnScopeCurrentVideo) btnScopeCurrentVideo.classList.add("active");
      if (filterIncidentStatus && ["history", "reviewed", "dismissed", "audited"].includes(filterIncidentStatus.value)) {
        filterIncidentStatus.value = "pending";
      }
      if (incidentScopeNotice) {
        const activeId = currentVideoId || window._activeCamVideoId || null;
        incidentScopeNotice.textContent = activeId
          ? `Showing pending evidence-backed incidents for active stream (${activeId})`
          : `Showing current video pending incidents (None loaded)`;
      }
    } else if (scope === "history") {
      if (btnScopeReviewedHistory) btnScopeReviewedHistory.classList.add("active");
      if (filterIncidentStatus) filterIncidentStatus.value = "history";
      if (incidentScopeNotice) {
        incidentScopeNotice.textContent = "Audit History: previously reviewed incidents & preserved evidence";
      }
    } else {
      if (btnScopeHistorical) btnScopeHistorical.classList.add("active");
      if (filterIncidentStatus && ["history", "reviewed", "dismissed", "audited"].includes(filterIncidentStatus.value)) {
        filterIncidentStatus.value = "pending";
      }
      if (incidentScopeNotice) {
        incidentScopeNotice.textContent = "Showing all pending evidence-backed incidents awaiting Review & Audit";
      }
    }
    fetchIncidents();
  }

  async function fetchIncidents() {
    try {
      const defaultStatus = incidentScope === "history" ? "history" : "pending";
      const statusVal = (filterIncidentStatus && filterIncidentStatus.value) ? filterIncidentStatus.value : defaultStatus;
      const behVal = filterIncidentBehaviour ? filterIncidentBehaviour.value : "";

      const params = new URLSearchParams();
      params.append("status", statusVal);
      params.append("evidence_only", "true");
      if (behVal) params.append("behaviour", behVal);
      params.append("limit", "100");

      // Scope filtering: if scope is 'current', require an active video/live stream ID
      // so saved historical incidents & evidence are not loaded automatically on load.
      const activeScopedVideoId = currentVideoId || window._activeCamVideoId || null;
      if (incidentScope === "current") {
        if (!activeScopedVideoId) {
          allLoadedIncidents = [];
          filterAndRenderLocal();
          updateScopeBadgeCounts();
          return;
        }
        params.append("video_id", activeScopedVideoId);
      }

      const res = await fetch(`/api/incidents?${params.toString()}`);
      if (!res.ok) return;
      const data = await res.json();
      allLoadedIncidents = deduplicateIncidents(
        (data.incidents || []).filter(i => i.has_evidence && i.evidence_url)
      );
      filterAndRenderLocal();

      updateScopeBadgeCounts();
    } catch (err) {
      console.warn("Could not fetch incidents:", err);
    }
  }

  async function updateScopeBadgeCounts() {
    try {
      const activeScopedVideoId = currentVideoId || window._activeCamVideoId || null;
      if (activeScopedVideoId && countCurrentVideoIncidents) {
        const r1 = await fetch(`/api/incidents?video_id=${encodeURIComponent(activeScopedVideoId)}&status=pending&evidence_only=true&limit=1`);
        if (r1.ok) {
          const d1 = await r1.json();
          countCurrentVideoIncidents.textContent = d1.total_count || 0;
        }
      } else if (countCurrentVideoIncidents) {
        countCurrentVideoIncidents.textContent = "0";
      }

      if (countAllHistoricalIncidents) {
        const r2 = await fetch(`/api/incidents?status=pending&evidence_only=true&limit=1`);
        if (r2.ok) {
          const d2 = await r2.json();
          countAllHistoricalIncidents.textContent = d2.total_count || 0;
        }
      }

      if (countReviewedHistoryIncidents) {
        const r3 = await fetch(`/api/incidents?status=history&evidence_only=true&limit=1`);
        if (r3.ok) {
          const d3 = await r3.json();
          countReviewedHistoryIncidents.textContent = d3.total_count || 0;
        }
      }
    } catch (e) {}
  }

  async function fetchIncidentStats() {
    try {
      const res = await fetch("/api/incidents/stats/summary");
      if (!res.ok) return;
      const data = await res.json();
      const stats = data.statistics || {};
      if (statIncidentsCount) {
        statIncidentsCount.textContent = stats.evidence_backed_pending ?? stats.total_incidents ?? 0;
      }
      if (statPendingCountPill) {
        const pending = stats.evidence_backed_pending ?? stats.pending_review ?? 0;
        statPendingCountPill.textContent = `${pending} Pending`;
        statPendingCountPill.style.display = pending > 0 ? "inline-block" : "none";
      }
      if (evidenceReviewBtnCount) {
        evidenceReviewBtnCount.textContent = stats.evidence_backed_pending ?? stats.evidence_backed_count ?? 0;
      }
    } catch (err) {
      console.warn("Could not fetch incident stats:", err);
    }
  }

  function filterAndRenderLocal() {
    const q = inputIncidentSearch ? inputIncidentSearch.value.trim().toLowerCase() : "";
    let filtered = allLoadedIncidents;
    if (q) {
      filtered = allLoadedIncidents.filter(inc => {
        const idMatch = inc.id.toLowerCase().includes(q);
        const vidMatch = (inc.video_id || "").toLowerCase().includes(q);
        const trackMatch = inc.track_id !== null && inc.track_id.toString().includes(q);
        const fileMatch = (inc.source_filename || "").toLowerCase().includes(q);
        return idMatch || vidMatch || trackMatch || fileMatch;
      });
    }
    renderIncidentsTable(filtered);
  }

  function renderIncidentsTable(incidents) {
    if (!incidentsTableBody) return;

    const uniqueIncidents = deduplicateIncidents(incidents);
    if (!uniqueIncidents || uniqueIncidents.length === 0) {
      incidentsTableBody.innerHTML = "";
      if (incidentsEmptyPlaceholder) {
        const msgEl = incidentsEmptyPlaceholder.querySelector("p");
        const subEl = incidentsEmptyPlaceholder.querySelector(".subtext");
        if (incidentScope === "history" || (filterIncidentStatus && ["history", "reviewed", "dismissed", "audited"].includes(filterIncidentStatus.value))) {
          if (msgEl) msgEl.textContent = "No reviewed incidents in audit history yet.";
          if (subEl) subEl.textContent = "Completed incident audits are preserved here with reviewer notes and evidence screenshots.";
        } else if (incidentScope === "current" && !(currentVideoId || window._activeCamVideoId)) {
          if (msgEl) msgEl.textContent = "No active video or live stream analyzed yet.";
          if (subEl) subEl.textContent = "Upload a video, start live camera, or switch to Active Pending Queue / View Saved Evidence.";
        } else {
          if (msgEl) msgEl.textContent = "No pending evidence-backed incidents available.";
          if (subEl) subEl.textContent = "All eligible incidents have been reviewed, or no High-Risk events with valid evidence were detected.";
        }
        incidentsEmptyPlaceholder.style.display = "flex";
      }
      return;
    }

    if (incidentsEmptyPlaceholder) incidentsEmptyPlaceholder.style.display = "none";
    incidentsTableBody.innerHTML = "";

    uniqueIncidents.forEach(inc => {
      const row = document.createElement("tr");

      // 1. ID
      const tdId = document.createElement("td");
      tdId.innerHTML = `<span class="badge-inc-id">${escapeHtml(inc.id)}</span>`;

      // 2. Time & Source
      const tdTime = document.createElement("td");
      const spanFrames = `Frame ${escapeHtml(inc.start_frame)}–${escapeHtml(inc.end_frame)}`;
      tdTime.innerHTML = `
        <div style="font-weight:600;color:var(--text-primary);">${escapeHtml(inc.event_time_sec)}s · ${spanFrames}</div>
        <div style="font-size:0.72rem;color:var(--text-muted);">${escapeHtml(inc.source_filename || 'Video')}</div>
      `;

      // 3. Behaviour Event (RED for Fight, ORANGE for Fall)
      const tdEvent = document.createElement("td");
      const confPct = Math.round((inc.confidence || 0) * 100);
      const behLabel = String(inc.behaviour_label || "Unknown");
      const isFight = behLabel.toLowerCase().includes("fight");
      const behBadgeClass = isFight ? "badge-event-fight" : "badge-event-fall";
      tdEvent.innerHTML = `<span class="${behBadgeClass}">
        ${escapeHtml(behLabel.toUpperCase())} (${confPct}%)
      </span>`;

      // 4. Track Token (Explicit temporary tracker label)
      const tdTrack = document.createElement("td");
      tdTrack.innerHTML = `<span class="badge-track-token" title="Ephemeral YOLO tracker token — not real-world identity">${escapeHtml(inc.track_display || ('Track #' + inc.track_id))}</span>`;

      // 5. Emotion (Decoupled contextual telemetry)
      const tdEmotion = document.createElement("td");
      const em = inc.associated_emotion || "Unavailable";
      if (em.toLowerCase() !== "unavailable") {
        tdEmotion.innerHTML = `<span class="badge-emotion-tag">${escapeHtml(em)}</span>`;
      } else {
        tdEmotion.innerHTML = `<span class="badge-emotion-unavail">Unavailable</span>`;
      }

      // 6. Evidence Thumbnail & Availability Status
      const tdEvidence = document.createElement("td");
      if (inc.has_evidence && inc.evidence_url) {
        const thumb = document.createElement("div");
        thumb.className = "evidence-thumb-wrapper";
        thumb.title = "Click to inspect evidence frame screenshot";
        const imgEl = document.createElement("img");
        imgEl.className = "evidence-thumb-img";
        imgEl.src = inc.evidence_url;
        imgEl.alt = "Evidence Frame";
        imgEl.loading = "lazy";
        imgEl.addEventListener("error", () => {
          tdEvidence.innerHTML = `<span class="evidence-status-tag unavailable">Unavailable on Disk</span>`;
        });
        thumb.appendChild(imgEl);
        thumb.addEventListener("click", () => openZoomModal(inc.evidence_url));
        tdEvidence.appendChild(thumb);

        const evCount = inc.evidence_count || (Array.isArray(inc.evidence_items) ? inc.evidence_items.length : 1);
        const tag = document.createElement("span");
        tag.className = "evidence-status-tag available";
        tag.textContent = evCount > 1 ? `Available (${evCount})` : "Evidence Available";
        tdEvidence.appendChild(tag);
      } else {
        tdEvidence.innerHTML = `<span class="evidence-status-tag unavailable">No Valid Evidence</span>`;
      }

      // 7. Review Status & Audit Info
      const tdStatus = document.createElement("td");
      let auditHtml = `<span class="badge-status-pill ${escapeHtml(inc.review_status)}">${escapeHtml(inc.review_status)}</span>`;
      if (inc.review_status && inc.review_status.toLowerCase() !== "pending") {
        const revBy = inc.reviewed_by ? escapeHtml(inc.reviewed_by) : "Authorized Reviewer";
        const revAt = inc.reviewed_at ? escapeHtml(formatIncidentCreatedAt(inc.reviewed_at)) : "";
        auditHtml += `<div style="font-size:0.68rem;color:var(--text-muted);margin-top:4px;">By ${revBy}${revAt ? ` · ${revAt}` : ""}</div>`;
        if (inc.reviewer_notes) {
          auditHtml += `<div style="font-size:0.68rem;color:var(--text-secondary);margin-top:2px;max-width:190px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;" title="${escapeHtml(inc.reviewer_notes)}">${escapeHtml(inc.reviewer_notes)}</div>`;
        }
      }
      tdStatus.innerHTML = auditHtml;

      // 8. Actions (Only evidence-backed incidents can be reviewed)
      const tdActions = document.createElement("td");
      if (inc.has_evidence) {
        const btnRev = document.createElement("button");
        btnRev.className = "btn-action-review";
        btnRev.textContent = inc.review_status === "pending" ? "Review & Audit" : "Audit Details";
        btnRev.addEventListener("click", () => openReviewModal(inc.id));
        tdActions.appendChild(btnRev);
      } else {
        const lockedSpan = document.createElement("span");
        lockedSpan.className = "btn-action-review-locked";
        lockedSpan.title = "Historical metadata preserved. Review is disabled because no valid accessible evidence exists.";
        lockedSpan.textContent = "No Evidence (Read-Only)";
        tdActions.appendChild(lockedSpan);
      }

      row.appendChild(tdId);
      row.appendChild(tdTime);
      row.appendChild(tdEvent);
      row.appendChild(tdTrack);
      row.appendChild(tdEmotion);
      row.appendChild(tdEvidence);
      row.appendChild(tdStatus);
      row.appendChild(tdActions);

      incidentsTableBody.appendChild(row);
    });
  }

  // ==========================================================================
  // 8. Incident Review Modal Handlers
  // ==========================================================================
  async function openReviewModal(incidentId) {
    activeReviewIncidentId = incidentId;
    try {
      const res = await fetch(`/api/incidents/${encodeURIComponent(incidentId)}`);
      if (!res.ok) {
        showToast("Failed to load incident details from server.", "error");
        return;
      }
      const data = await res.json();
      const inc = data.incident;

      modalIncidentTitle.textContent = `Review Incident: ${inc.id}`;
      modalIncidentSubtitle.textContent = `High-Risk ${inc.behaviour_label} Detection · Source: ${inc.source_filename}`;

      modalMetaBehaviour.textContent = `${inc.behaviour_label} (${inc.risk_level} Risk)`;
      modalMetaConfidence.textContent = `${(inc.confidence * 100).toFixed(1)}% model confidence`;
      modalMetaTrackId.textContent = inc.track_display || `Track #${inc.track_id}`;
      modalMetaTimeSpan.textContent = `${inc.event_time_sec}s (Frame ${inc.start_frame}–${inc.end_frame})`;
      modalMetaEmotion.textContent = inc.associated_emotion !== "Unavailable" 
        ? `${inc.associated_emotion} (${((inc.emotion_confidence || 0) * 100).toFixed(0)}%)`
        : "Unavailable (No associated face)";
      modalMetaSource.textContent = inc.source_filename || "Video Source";

      if (modalEvidenceThumbStrip) {
        modalEvidenceThumbStrip.innerHTML = "";
        modalEvidenceThumbStrip.style.display = "none";
      }

      if (inc.has_evidence && inc.evidence_url) {
        const items = Array.isArray(inc.evidence_items) && inc.evidence_items.length > 0
          ? inc.evidence_items
          : [{ evidence_id: "primary", url: inc.evidence_url }];
        modalEvidenceImg.src = items[0].url;
        modalEvidenceImg.style.display = "block";
        modalEvidencePlaceholder.style.display = "none";
        modalEvidenceImg.onclick = () => openZoomModal(modalEvidenceImg.src);
        modalEvidenceImg.onerror = () => {
          modalEvidenceImg.style.display = "none";
          modalEvidencePlaceholder.style.display = "flex";
          if (modalEvidenceRequiredWarning) modalEvidenceRequiredWarning.style.display = "block";
          if (btnModalSave) btnModalSave.disabled = true;
        };

        if (modalEvidenceThumbStrip && items.length > 1) {
          modalEvidenceThumbStrip.style.display = "flex";
          items.forEach((ev, idx) => {
            const btn = document.createElement("button");
            btn.type = "button";
            btn.className = `evidence-strip-item${idx === 0 ? " active" : ""}`;
            const img = document.createElement("img");
            img.src = ev.url;
            img.alt = `Evidence ${idx + 1}`;
            btn.appendChild(img);
            btn.addEventListener("click", () => {
              modalEvidenceImg.src = ev.url;
              modalEvidenceThumbStrip.querySelectorAll(".evidence-strip-item").forEach(b => b.classList.remove("active"));
              btn.classList.add("active");
            });
            modalEvidenceThumbStrip.appendChild(btn);
          });
        }

        if (modalEvidenceRequiredWarning) modalEvidenceRequiredWarning.style.display = "none";
        if (btnModalSave) btnModalSave.disabled = false;
      } else {
        modalEvidenceImg.removeAttribute("src");
        modalEvidenceImg.style.display = "none";
        modalEvidencePlaceholder.style.display = "flex";
        if (modalEvidenceRequiredWarning) modalEvidenceRequiredWarning.style.display = "block";
        if (btnModalSave) btnModalSave.disabled = true;
      }

      // Default pending items to 'reviewed' when auditing; preserve existing decision for history items
      const targetRadioVal = (!inc.review_status || inc.review_status === "pending" || inc.review_status === "audited")
        ? "reviewed"
        : inc.review_status;
      const radio = document.querySelector(`input[name="reviewStatusRadio"][value="${targetRadioVal}"]`);
      if (radio) radio.checked = true;

      inputReviewerName.value = inc.reviewed_by || "Authorized Reviewer";
      textareaReviewerNotes.value = inc.reviewer_notes || "";

      incidentReviewModal.style.display = "flex";
    } catch (err) {
      showToast("Error fetching incident record.", "error");
    }
  }

  function closeReviewModal() {
    incidentReviewModal.style.display = "none";
    activeReviewIncidentId = null;
  }

  if (modalCloseBtn) modalCloseBtn.addEventListener("click", closeReviewModal);
  if (btnModalCancel) btnModalCancel.addEventListener("click", closeReviewModal);

  if (incidentReviewForm) {
    incidentReviewForm.addEventListener("submit", async (e) => {
      e.preventDefault();
      if (!activeReviewIncidentId) return;

      const selectedRadio = document.querySelector('input[name="reviewStatusRadio"]:checked');
      const newStatus = selectedRadio ? selectedRadio.value : "reviewed";
      const notes = textareaReviewerNotes.value.trim();
      const reviewer = inputReviewerName.value.trim();

      try {
        const res = await fetch(`/api/incidents/${encodeURIComponent(activeReviewIncidentId)}/review`, {
          method: "PATCH",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            review_status: newStatus,
            reviewer_notes: notes,
            reviewer_name: reviewer,
          }),
        });

        if (!res.ok) {
          const err = await res.json();
          if (isEvidenceReviewOpen) fetchEvidenceReviewIncidents(true);
          fetchIncidents();
          fetchIncidentStats();
          throw new Error(err.detail || "Failed to update review status.");
        }

        const completedId = activeReviewIncidentId;
        const completedStatus = String(newStatus || "").toLowerCase();

        showToast(`Incident ${completedId} marked as ${completedStatus}.`, "success");
        closeReviewModal();

        if (completedStatus !== "pending") {
          const evStatusFilter = (filterEvidenceReviewStatus && filterEvidenceReviewStatus.value) || "pending";
          if (evStatusFilter === "pending") {
            evidenceReviewIncidents = evidenceReviewIncidents.filter(item => item.id !== completedId);
            if (evidenceReviewQueueCount) {
              evidenceReviewQueueCount.textContent = `${evidenceReviewIncidents.length} eligible`;
            }
            renderEvidenceReviewCards(evidenceReviewIncidents);
          }

          const tableStatusFilter = (filterIncidentStatus && filterIncidentStatus.value) || (incidentScope === "history" ? "history" : "pending");
          if (incidentScope !== "history" && tableStatusFilter === "pending") {
            allLoadedIncidents = allLoadedIncidents.filter(item => item.id !== completedId);
            filterAndRenderLocal();
          }
        }

        fetchIncidents();
        fetchIncidentStats();
        if (isEvidenceReviewOpen) {
          fetchEvidenceReviewIncidents(false);
        }
      } catch (err) {
        showToast(err.message, "error");
      }
    });
  }

  // ==========================================================================
  // 9. Verified Person Linkage Modal (Authorized Auditor Review)
  // ==========================================================================
  async function openLinkPersonModal(trackId, options = {}) {
    activeLinkTrackId = trackId;
    activeLinkSessionId = options.sessionId || null;
    activeLinkIncidentId = options.incidentId || null;
    const displaySession = activeLinkSessionId || currentSessionId || "Current Video";
    if (linkTrackTokenDisplay) {
      linkTrackTokenDisplay.value = `Track #${trackId} (Session: ${displaySession})`;
    }

    // Populate registry options
    try {
      const res = await fetch("/api/verified-persons");
      if (res.ok) {
        const data = await res.json();
        const persons = data.persons || [];
        if (selectVerifiedPerson) {
          selectVerifiedPerson.innerHTML = `<option value="">-- Choose registered student/staff --</option>`;
          persons.forEach(p => {
            const opt = document.createElement("option");
            opt.value = p.id;
            opt.textContent = `${p.full_name} (${p.official_id}) — ${p.role.toUpperCase()}`;
            selectVerifiedPerson.appendChild(opt);
          });
        }
      }
    } catch (e) {}

    if (linkPersonModal) linkPersonModal.style.display = "flex";
  }

  function closeLinkPersonModal() {
    if (linkPersonModal) linkPersonModal.style.display = "none";
    activeLinkTrackId = null;
    activeLinkSessionId = null;
    activeLinkIncidentId = null;
  }

  if (linkModalCloseBtn) linkModalCloseBtn.addEventListener("click", closeLinkPersonModal);
  if (btnLinkCancel) btnLinkCancel.addEventListener("click", closeLinkPersonModal);

  if (linkPersonForm) {
    linkPersonForm.addEventListener("submit", async (e) => {
      e.preventDefault();
      if (activeLinkTrackId === null || activeLinkTrackId === undefined) return;

      const personId = selectVerifiedPerson.value;
      if (!personId) {
        showToast("Please select a registered person from the list.", "error");
        return;
      }
      const reviewer = inputLinkReviewer.value.trim();
      const notes = textareaLinkNotes.value.trim();
      const sessId = activeLinkSessionId || currentSessionId || `ses_legacy_${(currentVideoId || 'vid').substring(0, 8)}`;

      try {
        const payload = {
          person_id: personId,
          linked_by: reviewer,
          notes: notes,
        };
        if (activeLinkIncidentId) {
          payload.incident_id = activeLinkIncidentId;
        }
        const res = await fetch(`/api/sessions/${encodeURIComponent(sessId)}/tracks/${encodeURIComponent(activeLinkTrackId)}/link`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        });

        if (!res.ok) {
          const err = await res.json();
          throw new Error(err.detail || "Failed to link track to person.");
        }

        showToast(`Track #${activeLinkTrackId} successfully linked to registered individual.`, "success");
        closeLinkPersonModal();
      } catch (err) {
        showToast(err.message, "error");
      }
    });
  }

  // ==========================================================================
  // 10. Evidence Zoom Modal Handlers & Toast
  // ==========================================================================
  function openZoomModal(imgUrl) {
    if (zoomModalImg) zoomModalImg.src = imgUrl;
    if (evidenceZoomModal) evidenceZoomModal.style.display = "flex";
  }

  function closeZoomModal() {
    if (evidenceZoomModal) evidenceZoomModal.style.display = "none";
  }

  if (zoomModalCloseBtn) zoomModalCloseBtn.addEventListener("click", closeZoomModal);

  window.addEventListener("click", (e) => {
    if (e.target === incidentReviewModal) closeReviewModal();
    if (e.target === evidenceZoomModal) closeZoomModal();
    if (e.target === linkPersonModal) closeLinkPersonModal();
  });

  function showToast(message, type = "success") {
    if (!toastContainer) return;
    const toast = document.createElement("div");
    toast.className = `toast-message ${type}`;
    const icon = type === "success" ? "✓" : "⚠";
    toast.innerHTML = `<span>${icon}</span> <span>${escapeHtml(message)}</span>`;
    toastContainer.appendChild(toast);
    setTimeout(() => {
      toast.style.opacity = "0";
      toast.style.transform = "translateX(40px)";
      toast.style.transition = "all 0.25s ease-out";
      setTimeout(() => toast.remove(), 250);
    }, 4000);
  }

  // Filter Toolbar Event Handlers
  if (filterIncidentStatus) filterIncidentStatus.addEventListener("change", fetchIncidents);
  if (filterIncidentBehaviour) filterIncidentBehaviour.addEventListener("change", fetchIncidents);
  if (inputIncidentSearch) inputIncidentSearch.addEventListener("input", filterAndRenderLocal);
  if (btnRefreshIncidents) {
    btnRefreshIncidents.addEventListener("click", () => {
      fetchIncidents();
      fetchIncidentStats();
      if (isEvidenceReviewOpen) {
        fetchEvidenceReviewIncidents(true);
      }
      showToast("Incident log refreshed.", "success");
    });
  }

  // ==========================================================================
  // 11. Live Camera Analysis
  // ==========================================================================
  const btnStartCamera = document.getElementById("btnStartCamera");
  const btnStopCamera = document.getElementById("btnStopCamera");
  const camVideoStream = document.getElementById("camVideoStream");
  const camCaptureCanvas = document.getElementById("camCaptureCanvas");
  const camAnnotatedDisplay = document.getElementById("camAnnotatedDisplay");
  const camPlaceholder = document.getElementById("camPlaceholder");
  const camStatusBar = document.getElementById("camStatusBar");
  const camStatusText = document.getElementById("camStatusText");
  const camErrorBanner = document.getElementById("camErrorBanner");
  const camErrorMessage = document.getElementById("camErrorMessage");
  const camLiveBadge = document.getElementById("camLiveBadge");
  const camTelemetryBar = document.getElementById("camTelemetryBar");
  const camFrameIdx = document.getElementById("camFrameIdx");
  const camPeopleCount = document.getElementById("camPeopleCount");
  const camTracksCount = document.getElementById("camTracksCount");
  const camFps = document.getElementById("camFps");
  const camIncidents = document.getElementById("camIncidents");
  const camPeopleList = document.getElementById("camPeopleList");

  let camActive = false;
  let camStream = null;
  let camSessionId = null;
  let camVideoId = null;
  let camLoopRunning = false;
  let camFrameInFlight = false;  // prevent overlapping frame requests

  if (btnStartCamera) {
    btnStartCamera.addEventListener("click", startCamera);
  }
  if (btnStopCamera) {
    btnStopCamera.addEventListener("click", stopCamera);
  }

  async function startCamera() {
    if (camActive) return;
    clearCamError();

    // Request camera permission
    camStatusBar.style.display = "block";
    camStatusText.textContent = "Requesting camera access...";

    try {
      camStream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: "user" },
        audio: false,
      });
    } catch (err) {
      let msg = "Camera access denied.";
      if (err.name === "NotAllowedError") {
        msg = "Camera permission denied. Please allow camera access in your browser settings.";
      } else if (err.name === "NotFoundError") {
        msg = "No camera device found. Please connect a webcam.";
      } else if (err.name === "NotReadableError") {
        msg = "Camera is in use by another application.";
      } else {
        msg = `Camera error: ${err.message || err.name}`;
      }
      showCamError(msg);
      camStatusBar.style.display = "none";
      return;
    }

    camVideoStream.srcObject = camStream;
    camVideoStream.style.display = "none"; // keep hidden, we show annotated frame instead

    // Wait for video metadata without hanging if already ready or closed
    await new Promise((resolve) => {
      if (camVideoStream.readyState >= 1) {
        resolve();
        return;
      }
      let settled = false;
      const done = () => {
        if (!settled) {
          settled = true;
          resolve();
        }
      };
      camVideoStream.onloadedmetadata = done;
      camVideoStream.onerror = done;
      setTimeout(done, 4000);
    });
    if (typeof camVideoStream.play === "function") {
      await camVideoStream.play().catch(() => {});
    }

    // Start backend session
    camStatusText.textContent = "Starting analysis session...";
    try {
      const res = await fetch("/api/webcam/start", { method: "POST" });
      if (!res.ok) {
        const err = await res.json();
        throw new Error(err.detail || "Failed to start webcam session.");
      }
      const data = await res.json();
      camSessionId = data.session_id;
      camVideoId = data.video_id;
      window._activeCamVideoId = data.video_id;
    } catch (err) {
      showCamError(err.message);
      stopCamStream();
      camStatusBar.style.display = "none";
      return;
    }

    // Activate UI
    camActive = true;
    camLoopRunning = true;
    camFrameInFlight = false;
    btnStartCamera.disabled = true;
    btnStopCamera.disabled = false;
    btnStopCamera.style.opacity = "1";
    camPlaceholder.style.display = "none";
    camAnnotatedDisplay.style.display = "block";
    camLiveBadge.style.display = "inline-block";
    camTelemetryBar.style.display = "block";
    camPeopleList.style.display = "block";
    camStatusText.textContent = "Live analysis active — processing frames...";

    // Start frame capture loop
    requestAnimationFrame(camCaptureLoop);
  }

  function camCaptureLoop() {
    if (!camLoopRunning || !camActive) return;

    // Skip if a frame request is still in-flight (throttle to pipeline speed)
    if (!camFrameInFlight) {
      captureAndSendFrame();
    }

    // Target ~4-5 FPS to avoid overwhelming the pipeline
    setTimeout(() => {
      if (camLoopRunning) requestAnimationFrame(camCaptureLoop);
    }, 220);
  }

  async function captureAndSendFrame() {
    if (!camActive || !camStream) return;

    // Check if camera tracks are still active (handle disconnection)
    const tracks = camStream.getVideoTracks();
    if (!tracks || tracks.length === 0 || tracks[0].readyState !== "live") {
      showCamError("Camera disconnected. Please reconnect and restart.");
      stopCamera();
      return;
    }

    const vw = camVideoStream.videoWidth;
    const vh = camVideoStream.videoHeight;
    if (vw === 0 || vh === 0) return;

    // Capture frame to canvas
    camCaptureCanvas.width = vw;
    camCaptureCanvas.height = vh;
    const ctx = camCaptureCanvas.getContext("2d");
    ctx.drawImage(camVideoStream, 0, 0, vw, vh);

    // Convert to JPEG base64
    const dataUrl = camCaptureCanvas.toDataURL("image/jpeg", 0.75);

    camFrameInFlight = true;
    try {
      const res = await fetch("/api/webcam/frame", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ image: dataUrl }),
      });

      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        console.warn("[Camera] Frame processing error:", err.detail || res.statusText);
        return;
      }

      const data = await res.json();
      if (!camActive || !camLoopRunning) return;

      // Update annotated display
      if (data.annotated_frame) {
        camAnnotatedDisplay.src = "data:image/jpeg;base64," + data.annotated_frame;
        camAnnotatedDisplay.style.display = "block";
      }

      // Update telemetry bar
      if (camFrameIdx) camFrameIdx.textContent = data.frame_idx || 0;
      if (camPeopleCount) camPeopleCount.textContent = data.people_count || 0;
      if (camTracksCount) camTracksCount.textContent = data.persistent_tracks || 0;
      if (camFps) camFps.textContent = data.processing_fps || 0;
      if (camIncidents) camIncidents.textContent = data.total_incidents || 0;

      // Update status text
      camStatusText.textContent = `Frame ${data.frame_idx} | ${data.people_count} people | ${data.processing_fps} FPS | ${data.elapsed_sec}s elapsed`;

      // Render per-person detection cards
      renderCamPeople(data.people || []);

      // If new incidents detected, show toast and refresh incident table
      if (data.new_incidents && data.new_incidents.length > 0) {
        showToast(`Live camera: ${data.new_incidents.length} new high-risk incident(s) detected for review.`, "success");
        fetchIncidents();
        fetchIncidentStats();
      }
    } catch (err) {
      console.warn("[Camera] Network error sending frame:", err);
    } finally {
      camFrameInFlight = false;
    }
  }

  function renderCamPeople(people) {
    if (!camPeopleList) return;
    if (!people || people.length === 0) {
      camPeopleList.innerHTML = '<div style="font-size:0.75rem;color:var(--text-muted);padding:6px;">No people detected in current frame.</div>';
      return;
    }

    let html = "";
    people.forEach(p => {
      const beh = p.behaviour || {};
      const emo = p.emotion || {};

      // Behaviour display
      let bClass = "tag-collecting";
      let bText = beh.class_name || "Unknown";
      if (beh.status === "predicted") {
        const risk = (beh.risk_level || "").toLowerCase();
        if (risk === "high" || bText.toLowerCase().includes("fight") || bText.toLowerCase().includes("fall")) {
          bClass = "tag-fight";
        } else {
          bClass = "tag-normal";
        }
        bText += ` (${(beh.confidence * 100).toFixed(0)}%)`;
      } else if (beh.status === "collecting") {
        bText = `Collecting ${beh.collected || 0}/30`;
        bClass = "tag-collecting";
      } else {
        bText = "Pose Unavailable";
      }

      // Emotion display
      let eText = "Unavailable";
      let eClass = "tag-unavailable";
      if (emo.status === "available") {
        eText = `${emo.label} (${(emo.confidence * 100).toFixed(0)}%)`;
        eClass = "tag-" + (emo.label || "").toLowerCase();
      }

      html += `
        <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;padding:5px 0;border-bottom:1px solid var(--border-subtle);font-size:0.75rem;">
          <span style="font-weight:600;color:var(--text-primary);min-width:60px;">ID ${escapeHtml(p.track_id)}</span>
          <span class="prediction-tag ${escapeHtml(bClass)}" style="font-size:0.72rem;">● Body: ${escapeHtml(bText)}</span>
          <span class="prediction-tag ${escapeHtml(eClass)}" style="font-size:0.72rem;">● Face: ${escapeHtml(eText)}</span>
        </div>
      `;
    });
    camPeopleList.innerHTML = html;
  }

  async function stopCamera() {
    camLoopRunning = false;
    camActive = false;
    camFrameInFlight = false;

    // Stop backend session
    if (camSessionId) {
      try {
        const res = await fetch("/api/webcam/stop", { method: "POST" });
        if (res.ok) {
          const data = await res.json();
          showToast(`Webcam session ended: ${data.total_frames_processed} frames processed, ${data.recorded_incidents_count} incidents.`, "success");
          // Refresh incidents to include webcam session incidents
          fetchIncidents();
          fetchIncidentStats();
        }
      } catch (err) {
        console.warn("[Camera] Error stopping session:", err);
      }
    }

    stopCamStream();

    // Reset UI
    btnStartCamera.disabled = false;
    btnStopCamera.disabled = true;
    btnStopCamera.style.opacity = "0.6";
    camAnnotatedDisplay.style.display = "none";
    camAnnotatedDisplay.removeAttribute("src");
    camPlaceholder.style.display = "flex";
    camLiveBadge.style.display = "none";
    camTelemetryBar.style.display = "none";
    camPeopleList.style.display = "none";
    camPeopleList.innerHTML = "";
    camStatusBar.style.display = "none";
    camSessionId = null;
    camVideoId = null;
  }

  function stopCamStream() {
    if (camStream) {
      camStream.getTracks().forEach(track => track.stop());
      camStream = null;
    }
    if (camVideoStream) {
      camVideoStream.srcObject = null;
    }
  }

  function showCamError(msg) {
    if (camErrorBanner) camErrorBanner.style.display = "block";
    if (camErrorMessage) camErrorMessage.textContent = msg;
  }

  function clearCamError() {
    if (camErrorBanner) camErrorBanner.style.display = "none";
    if (camErrorMessage) camErrorMessage.textContent = "";
  }

});

// ==================== CCTV Integration ====================

// State controller for CCTV sessions
const cctvCtrl = {
    sessionId: null,
    polling: false,
    pollHandle: null,
    url: '',
    name: ''
};

function showCCTVError(msg) {
    const banner = document.getElementById('cctvErrorBanner');
    const message = document.getElementById('cctvErrorMessage');
    if (message) message.textContent = msg;
    if (banner) banner.style.display = 'block';
}

function clearCCTVError() {
    const banner = document.getElementById('cctvErrorBanner');
    if (banner) banner.style.display = 'none';
}

function updateCCTVStatus(text) {
    const bar = document.getElementById('cctvStatusBar');
    const span = document.getElementById('cctvStatusText');
    if (bar) bar.style.display = 'block';
    if (span) span.textContent = text;
}

function clearCCTVStatus() {
    const bar = document.getElementById('cctvStatusBar');
    if (bar) bar.style.display = 'none';
}

function setCCTVLiveBadge(visible) {
    const badge = document.getElementById('cctvLiveBadge');
    if (badge) badge.style.display = visible ? 'inline-block' : 'none';
}

function showCCTVAnnotatedFrame(b64) {
    const img = document.getElementById('cctvAnnotatedDisplay');
    const placeholder = document.getElementById('cctvPlaceholder');
    if (img) {
        img.src = 'data:image/jpeg;base64,' + b64;
        img.style.display = 'block';
    }
    if (placeholder) placeholder.style.display = 'none';
}

function hideCCTVAnnotatedFrame() {
    const img = document.getElementById('cctvAnnotatedDisplay');
    const placeholder = document.getElementById('cctvPlaceholder');
    if (img) {
        img.style.display = 'none';
        img.removeAttribute('src');
    }
    if (placeholder) placeholder.style.display = 'flex';
}

async function startCCTV() {
    clearCCTVError();
    const urlInput = document.getElementById('cctvUrlInput');
    const nameInput = document.getElementById('cctvNameInput');
    if (!urlInput) return;
    const rtspUrl = urlInput.value.trim();
    const camName = nameInput ? nameInput.value.trim() : '';
    if (!rtspUrl) { showCCTVError('RTSP URL is required'); return; }
    const startBtn = document.getElementById('btnStartCCTV');
    const stopBtn = document.getElementById('btnStopCCTV');
    if (startBtn) startBtn.disabled = true;
    if (stopBtn) {
        stopBtn.disabled = false;
        stopBtn.style.opacity = '1';
    }
    updateCCTVStatus('Starting session…');
    setCCTVLiveBadge(false);
    try {
        const res = await fetch('/api/cctv/start', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ rtsp_url: rtspUrl, camera_name: camName })
        });
        if (!res.ok) {
            const err = await res.json();
            throw new Error(err.detail || 'Failed');
        }
        const data = await res.json();
        cctvCtrl.sessionId = data.session_id;
        cctvCtrl.url = rtspUrl;
        cctvCtrl.name = camName;
        const sidEl = document.getElementById('cctvSessionId');
        if (sidEl) sidEl.textContent = data.session_id;
        const sInfo = document.getElementById('cctvSessionInfo');
        if (sInfo) sInfo.hidden = false;
        setCCTVLiveBadge(true);
        updateCCTVStatus('Running');
        cctvCtrl.polling = true;
        pollCCTVFrame();
    } catch (e) {
        showCCTVError('Start failed: ' + e.message);
        if (startBtn) startBtn.disabled = false;
        if (stopBtn) {
            stopBtn.disabled = true;
            stopBtn.style.opacity = '0.6';
        }
        clearCCTVStatus();
    }
}

async function stopCCTV() {
    clearCCTVError();
    const stopBtn = document.getElementById('btnStopCCTV');
    const startBtn = document.getElementById('btnStartCCTV');
    const activeSid = cctvCtrl.sessionId;
    cctvCtrl.polling = false;
    cctvCtrl.sessionId = null;
    if (cctvCtrl.pollHandle) {
        clearTimeout(cctvCtrl.pollHandle);
        cctvCtrl.pollHandle = null;
    }
    if (stopBtn) {
        stopBtn.disabled = true;
        stopBtn.style.opacity = '0.6';
    }
    if (activeSid) {
        try {
            await fetch('/api/cctv/stop', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ session_id: activeSid })
            });
        } catch (_) {}
    }
    hideCCTVAnnotatedFrame();
    setCCTVLiveBadge(false);
    clearCCTVStatus();
    const sInfo = document.getElementById('cctvSessionInfo');
    if (sInfo) sInfo.hidden = true;
    if (startBtn) startBtn.disabled = false;
}

async function pollCCTVFrame() {
    if (!cctvCtrl.polling || !cctvCtrl.sessionId) return;
    const reqSessionId = cctvCtrl.sessionId;
    try {
        const res = await fetch(`/api/cctv/frame?session_id=${encodeURIComponent(reqSessionId)}`);
        if (!cctvCtrl.polling || cctvCtrl.sessionId !== reqSessionId) return;
        if (res.status === 200) {
            const data = await res.json();
            if (!cctvCtrl.polling || cctvCtrl.sessionId !== reqSessionId) return;
            if (data.frame_base64) showCCTVAnnotatedFrame(data.frame_base64);
        } else if (res.status === 204) {
            // no frame yet
        } else {
            const err = await res.json();
            throw new Error(err.detail || 'Error retrieving frame');
        }
    } catch (e) {
        if (!cctvCtrl.polling || cctvCtrl.sessionId !== reqSessionId) return;
        showCCTVError('Frame fetch error: ' + e.message);
        await stopCCTV();
        return;
    }
    if (cctvCtrl.polling && cctvCtrl.sessionId === reqSessionId) {
        cctvCtrl.pollHandle = setTimeout(pollCCTVFrame, 200);
    }
}

async function restoreCCTVSession() {
    try {
        const res = await fetch('/api/cctv/status');
        if (!res.ok) return;
        const data = await res.json();
        if (data.active_sessions && data.active_sessions.length > 0) {
            const sess = data.active_sessions[0];
            cctvCtrl.sessionId = sess.session_id;
            const sidEl = document.getElementById('cctvSessionId');
            if (sidEl) sidEl.textContent = sess.session_id;
            const sInfo = document.getElementById('cctvSessionInfo');
            if (sInfo) sInfo.hidden = false;
            const startBtn = document.getElementById('btnStartCCTV');
            const stopBtn = document.getElementById('btnStopCCTV');
            if (startBtn) startBtn.disabled = true;
            if (stopBtn) {
                stopBtn.disabled = false;
                stopBtn.style.opacity = '1';
            }
            if (sess.status === 'error') {
                setCCTVLiveBadge(false);
                updateCCTVStatus('Stream error (click Stop CCTV to reset)');
                showCCTVError('CCTV stream encountered a read error.');
            } else {
                setCCTVLiveBadge(sess.status === 'running');
                updateCCTVStatus('Running (restored)');
                cctvCtrl.polling = true;
                pollCCTVFrame();
            }
        }
    } catch (_) {}
}

document.addEventListener('DOMContentLoaded', () => {
    const startBtn = document.getElementById('btnStartCCTV');
    const stopBtn = document.getElementById('btnStopCCTV');
    if (startBtn) startBtn.addEventListener('click', startCCTV);
    if (stopBtn) stopBtn.addEventListener('click', stopCCTV);
    restoreCCTVSession();
});
