"use strict";

const state = {
  presign: null,
  createJob: null,
  status: null,
  pollTimer: null,
  pollCount: 0,
};

const el = {
  apiBaseUrl: document.getElementById("apiBaseUrl"),
  jobId: document.getElementById("jobId"),
  rightOffsetFrames: document.getElementById("rightOffsetFrames"),
  outputS3UriOverride: document.getElementById("outputS3UriOverride"),
  pollIntervalSec: document.getElementById("pollIntervalSec"),
  maxPolls: document.getElementById("maxPolls"),

  leftVideo: document.getElementById("leftVideo"),
  rightVideo: document.getElementById("rightVideo"),
  calibrationPoints: document.getElementById("calibrationPoints"),
  fieldSpec: document.getElementById("fieldSpec"),
  settingsJson: document.getElementById("settingsJson"),

  btnPresign: document.getElementById("btnPresign"),
  btnUpload: document.getElementById("btnUpload"),
  btnCreateJob: document.getElementById("btnCreateJob"),
  btnPoll: document.getElementById("btnPoll"),
  btnFullFlow: document.getElementById("btnFullFlow"),
  btnStopPoll: document.getElementById("btnStopPoll"),
  btnReset: document.getElementById("btnReset"),

  currentJobId: document.getElementById("currentJobId"),
  currentState: document.getElementById("currentState"),
  currentOutputS3: document.getElementById("currentOutputS3"),

  presignResponse: document.getElementById("presignResponse"),
  createResponse: document.getElementById("createResponse"),
  statusResponse: document.getElementById("statusResponse"),
  artifactList: document.getElementById("artifactList"),
  activityLog: document.getElementById("activityLog"),
};

function jsonPretty(v) {
  return JSON.stringify(v, null, 2);
}

function setCurrentState(label, cssClass = "") {
  el.currentState.textContent = label;
  el.currentState.classList.remove("ok", "fail");
  if (cssClass) {
    el.currentState.classList.add(cssClass);
  }
}

function log(message) {
  const stamp = new Date().toISOString();
  el.activityLog.textContent += `[${stamp}] ${message}\n`;
  el.activityLog.scrollTop = el.activityLog.scrollHeight;
}

function getApiBase() {
  return el.apiBaseUrl.value.trim().replace(/\/+$/, "");
}

function ensureFile(inputEl, label) {
  const file = inputEl.files && inputEl.files[0];
  if (!file) {
    throw new Error(`${label} file is required.`);
  }
  return file;
}

function getInputFiles() {
  return {
    leftVideo: ensureFile(el.leftVideo, "Left video"),
    rightVideo: ensureFile(el.rightVideo, "Right video"),
    calibrationPoints: ensureFile(el.calibrationPoints, "Calibration points"),
    fieldSpec: ensureFile(el.fieldSpec, "Field spec"),
  };
}

function parseSettingsJson() {
  const raw = el.settingsJson.value.trim();
  if (!raw) {
    return {};
  }
  try {
    const parsed = JSON.parse(raw);
    if (typeof parsed !== "object" || Array.isArray(parsed) || parsed === null) {
      throw new Error("Settings JSON must be an object.");
    }
    return parsed;
  } catch (err) {
    throw new Error(`Invalid settings JSON: ${err.message}`);
  }
}

function updateSummaryFromKnownState() {
  const jobId = state.createJob?.job_id || state.presign?.job_id || el.jobId.value.trim() || "-";
  el.currentJobId.textContent = jobId;
  const outputUri = state.createJob?.output_s3_uri || el.outputS3UriOverride.value.trim() || "-";
  el.currentOutputS3.textContent = outputUri;
}

async function callJson(url, options = {}) {
  const response = await fetch(url, options);
  const text = await response.text();
  let payload;
  try {
    payload = text ? JSON.parse(text) : {};
  } catch (err) {
    throw new Error(`Non-JSON response (${response.status}): ${text}`);
  }
  if (!response.ok) {
    throw new Error(`HTTP ${response.status}: ${payload.detail || text}`);
  }
  return payload;
}

async function handlePresign() {
  const files = getInputFiles();
  const body = {
    left_video_filename: files.leftVideo.name,
    right_video_filename: files.rightVideo.name,
    calibration_points_filename: files.calibrationPoints.name,
    field_spec_filename: files.fieldSpec.name,
    left_video_content_type: files.leftVideo.type || "video/mp4",
    right_video_content_type: files.rightVideo.type || "video/mp4",
    calibration_points_content_type: files.calibrationPoints.type || "application/x-yaml",
    field_spec_content_type: files.fieldSpec.type || "application/x-yaml",
  };
  const givenJobId = el.jobId.value.trim();
  if (givenJobId) {
    body.job_id = givenJobId;
  }

  const apiBase = getApiBase();
  log("Requesting presigned upload URLs...");
  const payload = await callJson(`${apiBase}/v1/jobs/presign-uploads`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });

  state.presign = payload;
  el.presignResponse.textContent = jsonPretty(payload);
  el.jobId.value = payload.job_id || el.jobId.value;
  el.btnUpload.disabled = false;
  el.btnCreateJob.disabled = false;
  updateSummaryFromKnownState();
  log(`Presign succeeded for job_id=${payload.job_id}`);
}

async function uploadOne(label, file, target) {
  const response = await fetch(target.upload_url, {
    method: "PUT",
    headers: { "Content-Type": target.content_type || "application/octet-stream" },
    body: file,
  });
  if (!response.ok) {
    const text = await response.text();
    throw new Error(`Upload failed for ${label}: HTTP ${response.status} ${text}`);
  }
}

async function handleUpload() {
  if (!state.presign?.upload_targets) {
    throw new Error("Run presign first.");
  }
  const files = getInputFiles();
  const t = state.presign.upload_targets;

  log("Uploading left video...");
  await uploadOne("left_video", files.leftVideo, t.left_video);
  log("Uploading right video...");
  await uploadOne("right_video", files.rightVideo, t.right_video);
  log("Uploading calibration points...");
  await uploadOne("calibration_points", files.calibrationPoints, t.calibration_points);
  log("Uploading field spec...");
  await uploadOne("field_spec", files.fieldSpec, t.field_spec);
  log("All uploads completed.");
}

function buildCreatePayload() {
  if (!state.presign?.suggested_create_job_payload) {
    throw new Error("Run presign first.");
  }
  const payload = JSON.parse(JSON.stringify(state.presign.suggested_create_job_payload));
  payload.input.right_offset_frames = Number(el.rightOffsetFrames.value || "0");
  payload.settings = parseSettingsJson();

  const overrideUri = el.outputS3UriOverride.value.trim();
  if (overrideUri) {
    payload.output_s3_uri = overrideUri;
  }
  return payload;
}

async function handleCreateJob() {
  const createBody = buildCreatePayload();
  const apiBase = getApiBase();

  log("Creating queued job...");
  const payload = await callJson(`${apiBase}/v1/jobs`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(createBody),
  });

  state.createJob = payload;
  el.createResponse.textContent = jsonPretty(payload);
  el.jobId.value = payload.job_id || el.jobId.value;
  el.btnPoll.disabled = false;
  updateSummaryFromKnownState();
  setCurrentState(payload.status || "QUEUED");
  log(`Job queued: job_id=${payload.job_id}`);
}

function renderArtifacts(artifacts) {
  el.artifactList.innerHTML = "";
  if (!Array.isArray(artifacts) || artifacts.length === 0) {
    const li = document.createElement("li");
    li.textContent = "No artifacts available yet.";
    el.artifactList.appendChild(li);
    return;
  }

  artifacts.forEach((item) => {
    const li = document.createElement("li");
    const text = document.createElement("span");
    text.textContent = `${item.name} `;
    li.appendChild(text);

    if (item.download_url) {
      const link = document.createElement("a");
      link.href = item.download_url;
      link.target = "_blank";
      link.rel = "noopener noreferrer";
      link.textContent = "[download]";
      li.appendChild(link);
    } else {
      const uri = document.createElement("span");
      uri.className = "mono";
      uri.textContent = item.s3_uri || "";
      li.appendChild(uri);
    }

    el.artifactList.appendChild(li);
  });
}

async function fetchStatusOnce() {
  const jobId = el.jobId.value.trim();
  if (!jobId) {
    throw new Error("Job ID is required.");
  }
  const apiBase = getApiBase();
  const params = new URLSearchParams();
  params.set("include_download_urls", "true");
  const outputUri = state.createJob?.output_s3_uri || el.outputS3UriOverride.value.trim();
  if (outputUri) {
    params.set("output_s3_uri", outputUri);
  }

  const payload = await callJson(`${apiBase}/v1/jobs/${encodeURIComponent(jobId)}?${params.toString()}`, {
    method: "GET",
  });
  state.status = payload;
  el.statusResponse.textContent = jsonPretty(payload);
  renderArtifacts(payload.artifacts);
  setCurrentState(payload.status || "UNKNOWN", payload.status === "SUCCEEDED" ? "ok" : payload.status === "FAILED" ? "fail" : "");
  updateSummaryFromKnownState();
  return payload;
}

function stopPolling() {
  if (state.pollTimer) {
    clearInterval(state.pollTimer);
    state.pollTimer = null;
    el.btnStopPoll.disabled = true;
    log("Polling stopped.");
  }
}

async function startPolling() {
  stopPolling();
  state.pollCount = 0;
  const intervalSec = Math.max(1, Number(el.pollIntervalSec.value || "5"));
  const maxPolls = Math.max(1, Number(el.maxPolls.value || "120"));
  el.btnStopPoll.disabled = false;

  const runTick = async () => {
    try {
      state.pollCount += 1;
      log(`Polling status (${state.pollCount}/${maxPolls})...`);
      const payload = await fetchStatusOnce();
      if (payload.status === "SUCCEEDED" || payload.status === "FAILED" || state.pollCount >= maxPolls) {
        stopPolling();
      }
    } catch (err) {
      log(`Polling error: ${err.message}`);
    }
  };

  await runTick();
  if (!state.pollTimer) {
    state.pollTimer = setInterval(runTick, intervalSec * 1000);
  }
}

function setBusy(busy) {
  const buttons = [
    el.btnPresign,
    el.btnUpload,
    el.btnCreateJob,
    el.btnPoll,
    el.btnFullFlow,
    el.btnReset,
  ];
  buttons.forEach((button) => {
    if (button) {
      if (busy) {
        button.dataset.prevDisabled = button.disabled ? "1" : "0";
        button.disabled = true;
      } else {
        const prevDisabled = button.dataset.prevDisabled === "1";
        button.disabled = prevDisabled;
        delete button.dataset.prevDisabled;
      }
    }
  });
}

function resetAll() {
  stopPolling();
  state.presign = null;
  state.createJob = null;
  state.status = null;
  state.pollCount = 0;
  el.presignResponse.textContent = "{}";
  el.createResponse.textContent = "{}";
  el.statusResponse.textContent = "{}";
  el.artifactList.innerHTML = "";
  el.activityLog.textContent = "";
  el.btnUpload.disabled = true;
  el.btnCreateJob.disabled = true;
  el.btnPoll.disabled = true;
  setCurrentState("IDLE");
  updateSummaryFromKnownState();
  log("State reset.");
}

async function runAction(action) {
  try {
    setBusy(true);
    await action();
  } catch (err) {
    setCurrentState("FAILED", "fail");
    log(err.message || String(err));
  } finally {
    setBusy(false);
    el.btnUpload.disabled = !state.presign;
    el.btnCreateJob.disabled = !state.presign;
    el.btnPoll.disabled = !state.createJob;
  }
}

el.btnPresign.addEventListener("click", () => runAction(handlePresign));
el.btnUpload.addEventListener("click", () => runAction(handleUpload));
el.btnCreateJob.addEventListener("click", () => runAction(handleCreateJob));
el.btnPoll.addEventListener("click", () => runAction(startPolling));
el.btnStopPoll.addEventListener("click", stopPolling);
el.btnReset.addEventListener("click", resetAll);

el.btnFullFlow.addEventListener("click", () =>
  runAction(async () => {
    await handlePresign();
    await handleUpload();
    await handleCreateJob();
    await startPolling();
  }),
);

resetAll();
