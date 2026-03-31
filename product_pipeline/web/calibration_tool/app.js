"use strict";

const state = {
  coneLayout: null,
  selectedConeIndex: 0,
  points: {
    left_camera: {},
    right_camera: {},
  },
  images: {
    left: null,
    right: null,
  },
};

const el = {
  coneLayoutFile: document.getElementById("coneLayoutFile"),
  clickPayloadFile: document.getElementById("clickPayloadFile"),
  leftImageFile: document.getElementById("leftImageFile"),
  rightImageFile: document.getElementById("rightImageFile"),
  btnPrevCone: document.getElementById("btnPrevCone"),
  btnNextCone: document.getElementById("btnNextCone"),
  btnClearLeft: document.getElementById("btnClearLeft"),
  btnClearRight: document.getElementById("btnClearRight"),
  btnClearAll: document.getElementById("btnClearAll"),
  btnExportClickJson: document.getElementById("btnExportClickJson"),
  btnExportCalibrationYaml: document.getElementById("btnExportCalibrationYaml"),
  selectedCone: document.getElementById("selectedCone"),
  fieldDimensions: document.getElementById("fieldDimensions"),
  matchedCount: document.getElementById("matchedCount"),
  statusLog: document.getElementById("statusLog"),
  coneTableBody: document.getElementById("coneTableBody"),
  leftCanvas: document.getElementById("leftCanvas"),
  rightCanvas: document.getElementById("rightCanvas"),
};

const ctx = {
  left: el.leftCanvas.getContext("2d"),
  right: el.rightCanvas.getContext("2d"),
};

function logStatus(message) {
  const stamp = new Date().toISOString();
  el.statusLog.textContent += `[${stamp}] ${message}\n`;
  el.statusLog.scrollTop = el.statusLog.scrollHeight;
}

function readFileText(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result || ""));
    reader.onerror = () => reject(reader.error || new Error("Failed to read file"));
    reader.readAsText(file);
  });
}

function parseNumberValue(line, key) {
  const prefix = `${key}:`;
  if (!line.startsWith(prefix)) {
    return null;
  }
  const raw = line.slice(prefix.length).trim();
  const n = Number(raw);
  if (!Number.isFinite(n)) {
    throw new Error(`Invalid numeric value for ${key}: ${raw}`);
  }
  return n;
}

function parseStringValue(line, key) {
  const prefix = `${key}:`;
  if (!line.startsWith(prefix)) {
    return null;
  }
  return line
    .slice(prefix.length)
    .trim()
    .replace(/^["']|["']$/g, "");
}

function parseConeLayoutYaml(text) {
  const lines = text.split(/\r?\n/);
  let inCones = false;
  let currentCone = null;
  const cones = [];
  let lengthM = null;
  let widthM = null;

  function pushCurrentCone() {
    if (!currentCone) {
      return;
    }
    const coneId = String(currentCone.cone_id || "").trim();
    if (!coneId) {
      throw new Error("Every cone entry must include cone_id");
    }
    const x = Number(currentCone.x_m);
    const y = Number(currentCone.y_m);
    if (!Number.isFinite(x) || !Number.isFinite(y)) {
      throw new Error(`Cone ${coneId} must include numeric x_m and y_m`);
    }
    cones.push({ cone_id: coneId, x_m: x, y_m: y });
    currentCone = null;
  }

  for (const rawLine of lines) {
    const line = rawLine.replace(/#.*$/, "").trim();
    if (!line) {
      continue;
    }
    if (line === "cones:") {
      pushCurrentCone();
      inCones = true;
      continue;
    }
    if (line === "field:") {
      pushCurrentCone();
      inCones = false;
      continue;
    }

    if (!inCones) {
      const lm = parseNumberValue(line, "length_m");
      if (lm !== null) {
        lengthM = lm;
        continue;
      }
      const wm = parseNumberValue(line, "width_m");
      if (wm !== null) {
        widthM = wm;
      }
      continue;
    }

    if (line.startsWith("- ")) {
      pushCurrentCone();
      currentCone = {};
      const maybeConeId = parseStringValue(line.slice(2).trim(), "cone_id");
      if (maybeConeId !== null) {
        currentCone.cone_id = maybeConeId;
      }
      continue;
    }
    if (!currentCone) {
      currentCone = {};
    }
    const coneId = parseStringValue(line, "cone_id");
    if (coneId !== null) {
      currentCone.cone_id = coneId;
      continue;
    }
    const x = parseNumberValue(line, "x_m");
    if (x !== null) {
      currentCone.x_m = x;
      continue;
    }
    const y = parseNumberValue(line, "y_m");
    if (y !== null) {
      currentCone.y_m = y;
    }
  }

  pushCurrentCone();

  if (!Number.isFinite(lengthM) || !Number.isFinite(widthM)) {
    throw new Error("field.length_m and field.width_m are required in cone layout YAML");
  }
  if (cones.length < 4) {
    throw new Error("Cone layout must include at least 4 cones");
  }

  const seen = new Set();
  for (const cone of cones) {
    if (seen.has(cone.cone_id)) {
      throw new Error(`Duplicate cone_id in layout: ${cone.cone_id}`);
    }
    seen.add(cone.cone_id);
  }

  return {
    field: {
      length_m: Number(lengthM),
      width_m: Number(widthM),
    },
    cones,
  };
}

function normalizeClickPayload(obj) {
  const out = { left_camera: {}, right_camera: {} };
  for (const cameraKey of ["left_camera", "right_camera"]) {
    const arr = obj[cameraKey];
    if (!Array.isArray(arr)) {
      throw new Error(`${cameraKey} must be an array`);
    }
    for (const row of arr) {
      const coneId = String(row.cone_id || "").trim();
      const u = Number(row.u);
      const v = Number(row.v);
      if (!coneId || !Number.isFinite(u) || !Number.isFinite(v)) {
        throw new Error(`Invalid click entry in ${cameraKey}`);
      }
      out[cameraKey][coneId] = { u, v };
    }
  }
  return out;
}

function parseClickPayloadYaml(text) {
  const lines = text.split(/\r?\n/);
  let section = null;
  let current = null;
  const out = { left_camera: [], right_camera: [] };

  function pushCurrent() {
    if (!current || !section) {
      return;
    }
    out[section].push(current);
    current = null;
  }

  for (const rawLine of lines) {
    const line = rawLine.replace(/#.*$/, "").trim();
    if (!line) {
      continue;
    }
    if (line === "left_camera:" || line === "right_camera:") {
      pushCurrent();
      section = line.slice(0, -1);
      continue;
    }
    if (!section) {
      continue;
    }
    if (line.startsWith("- ")) {
      pushCurrent();
      current = {};
      const maybeConeId = parseStringValue(line.slice(2).trim(), "cone_id");
      if (maybeConeId !== null) {
        current.cone_id = maybeConeId;
      }
      continue;
    }
    if (!current) {
      current = {};
    }
    const coneId = parseStringValue(line, "cone_id");
    if (coneId !== null) {
      current.cone_id = coneId;
      continue;
    }
    const u = parseNumberValue(line, "u");
    if (u !== null) {
      current.u = u;
      continue;
    }
    const v = parseNumberValue(line, "v");
    if (v !== null) {
      current.v = v;
    }
  }
  pushCurrent();
  return normalizeClickPayload(out);
}

function parseClickPayloadText(text) {
  const trimmed = text.trim();
  if (!trimmed) {
    return { left_camera: {}, right_camera: {} };
  }
  if (trimmed.startsWith("{")) {
    return normalizeClickPayload(JSON.parse(trimmed));
  }
  return parseClickPayloadYaml(trimmed);
}

function formatPoint(point) {
  if (!point) {
    return "-";
  }
  return `${point.u.toFixed(1)}, ${point.v.toFixed(1)}`;
}

function countMatchedPoints() {
  if (!state.coneLayout) {
    return 0;
  }
  let count = 0;
  for (const cone of state.coneLayout.cones) {
    const cid = cone.cone_id;
    if (state.points.left_camera[cid] && state.points.right_camera[cid]) {
      count += 1;
    }
  }
  return count;
}

function selectedCone() {
  if (!state.coneLayout || state.coneLayout.cones.length === 0) {
    return null;
  }
  const idx = Math.max(0, Math.min(state.selectedConeIndex, state.coneLayout.cones.length - 1));
  return state.coneLayout.cones[idx];
}

function renderConeTable() {
  el.coneTableBody.innerHTML = "";
  const layout = state.coneLayout;
  if (!layout) {
    el.selectedCone.textContent = "-";
    el.fieldDimensions.textContent = "-";
    el.matchedCount.textContent = "0";
    return;
  }

  el.fieldDimensions.textContent = `${layout.field.length_m} x ${layout.field.width_m} m`;
  el.matchedCount.textContent = String(countMatchedPoints());

  layout.cones.forEach((cone, idx) => {
    const leftPoint = state.points.left_camera[cone.cone_id];
    const rightPoint = state.points.right_camera[cone.cone_id];

    const tr = document.createElement("tr");
    if (idx === state.selectedConeIndex) {
      tr.classList.add("active");
      el.selectedCone.textContent = cone.cone_id;
    }
    tr.addEventListener("click", () => {
      state.selectedConeIndex = idx;
      renderAll();
    });

    const cells = [
      String(idx + 1),
      cone.cone_id,
      cone.x_m.toFixed(2),
      cone.y_m.toFixed(2),
      formatPoint(leftPoint),
      formatPoint(rightPoint),
    ];
    cells.forEach((val, cellIdx) => {
      const td = document.createElement("td");
      td.textContent = val;
      if (cellIdx === 4 || cellIdx === 5) {
        td.className = val === "-" ? "missing" : "ok";
      }
      tr.appendChild(td);
    });
    el.coneTableBody.appendChild(tr);
  });
}

function drawMarker(context, coneId, point, active) {
  context.beginPath();
  context.arc(point.u, point.v, active ? 8 : 6, 0, Math.PI * 2);
  context.fillStyle = active ? "#f7ff80" : "#84f5a4";
  context.fill();
  context.lineWidth = 2;
  context.strokeStyle = "rgba(6, 23, 15, 0.95)";
  context.stroke();
  context.font = "15px 'IBM Plex Mono', monospace";
  context.fillStyle = "#0b2319";
  context.fillText(coneId, point.u + 10, point.v - 10);
}

function drawCanvas(cameraKey) {
  const image = state.images[cameraKey];
  const canvas = cameraKey === "left" ? el.leftCanvas : el.rightCanvas;
  const context = cameraKey === "left" ? ctx.left : ctx.right;
  if (!image || !context) {
    return;
  }

  canvas.width = image.naturalWidth || image.width;
  canvas.height = image.naturalHeight || image.height;
  context.clearRect(0, 0, canvas.width, canvas.height);
  context.drawImage(image, 0, 0, canvas.width, canvas.height);

  if (!state.coneLayout) {
    return;
  }

  const selected = selectedCone();
  const cameraPoints = cameraKey === "left" ? state.points.left_camera : state.points.right_camera;
  for (const cone of state.coneLayout.cones) {
    const point = cameraPoints[cone.cone_id];
    if (!point) {
      continue;
    }
    drawMarker(context, cone.cone_id, point, selected && selected.cone_id === cone.cone_id);
  }
}

function renderAll() {
  renderConeTable();
  drawCanvas("left");
  drawCanvas("right");
}

function setPoint(cameraKey, u, v) {
  const cone = selectedCone();
  if (!cone) {
    logStatus("Load cone layout first.");
    return;
  }
  const cameraMap = cameraKey === "left" ? state.points.left_camera : state.points.right_camera;
  cameraMap[cone.cone_id] = {
    u: Number(u.toFixed(2)),
    v: Number(v.toFixed(2)),
  };
  logStatus(`Set ${cameraKey} point for ${cone.cone_id} to (${u.toFixed(1)}, ${v.toFixed(1)}).`);

  if (state.coneLayout && state.selectedConeIndex < state.coneLayout.cones.length - 1) {
    state.selectedConeIndex += 1;
  }
  renderAll();
}

function handleCanvasClick(cameraKey, event) {
  const canvas = cameraKey === "left" ? el.leftCanvas : el.rightCanvas;
  if (!state.coneLayout || !canvas.width || !canvas.height) {
    return;
  }
  const rect = canvas.getBoundingClientRect();
  const u = ((event.clientX - rect.left) * canvas.width) / rect.width;
  const v = ((event.clientY - rect.top) * canvas.height) / rect.height;
  setPoint(cameraKey, u, v);
}

function loadImageToCamera(file, cameraKey) {
  const url = URL.createObjectURL(file);
  const image = new Image();
  image.onload = () => {
    state.images[cameraKey] = image;
    renderAll();
    logStatus(`Loaded ${cameraKey} image (${image.width}x${image.height}).`);
    URL.revokeObjectURL(url);
  };
  image.onerror = () => logStatus(`Failed to load ${cameraKey} image.`);
  image.src = url;
}

function buildClickPayloadObject() {
  if (!state.coneLayout) {
    throw new Error("Cone layout is not loaded.");
  }
  const leftRows = [];
  const rightRows = [];
  for (const cone of state.coneLayout.cones) {
    const cid = cone.cone_id;
    if (state.points.left_camera[cid]) {
      leftRows.push({
        cone_id: cid,
        u: state.points.left_camera[cid].u,
        v: state.points.left_camera[cid].v,
      });
    }
    if (state.points.right_camera[cid]) {
      rightRows.push({
        cone_id: cid,
        u: state.points.right_camera[cid].u,
        v: state.points.right_camera[cid].v,
      });
    }
  }
  return {
    left_camera: leftRows,
    right_camera: rightRows,
  };
}

function createCalibrationYaml() {
  if (!state.coneLayout) {
    throw new Error("Cone layout is not loaded.");
  }

  const matched = [];
  for (const cone of state.coneLayout.cones) {
    const cid = cone.cone_id;
    const left = state.points.left_camera[cid];
    const right = state.points.right_camera[cid];
    if (left && right) {
      matched.push({
        cone_id: cid,
        x_m: cone.x_m,
        y_m: cone.y_m,
        left_u: left.u,
        left_v: left.v,
        right_u: right.u,
        right_v: right.v,
      });
    }
  }

  if (matched.length < 4) {
    throw new Error(`Need at least 4 matched cone points, got ${matched.length}.`);
  }

  const fmt = (n) => Number(n).toFixed(3);
  const lines = [];
  lines.push("field:");
  lines.push(`  length_m: ${fmt(state.coneLayout.field.length_m)}`);
  lines.push(`  width_m: ${fmt(state.coneLayout.field.width_m)}`);
  lines.push("");
  lines.push("left_camera:");
  lines.push("  image_points:");
  matched.forEach((row) => lines.push(`    - [${fmt(row.left_u)}, ${fmt(row.left_v)}]`));
  lines.push("  field_points_m:");
  matched.forEach((row) => lines.push(`    - [${fmt(row.x_m)}, ${fmt(row.y_m)}]`));
  lines.push("");
  lines.push("right_camera:");
  lines.push("  image_points:");
  matched.forEach((row) => lines.push(`    - [${fmt(row.right_u)}, ${fmt(row.right_v)}]`));
  lines.push("  field_points_m:");
  matched.forEach((row) => lines.push(`    - [${fmt(row.x_m)}, ${fmt(row.y_m)}]`));
  lines.push("");

  return lines.join("\n");
}

function downloadText(filename, content, mimeType) {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}

function clearCurrent(cameraKey) {
  const cone = selectedCone();
  if (!cone) {
    return;
  }
  const target = cameraKey === "left" ? state.points.left_camera : state.points.right_camera;
  delete target[cone.cone_id];
  renderAll();
}

function initialize() {
  el.leftCanvas.addEventListener("click", (e) => handleCanvasClick("left", e));
  el.rightCanvas.addEventListener("click", (e) => handleCanvasClick("right", e));

  el.coneLayoutFile.addEventListener("change", async () => {
    try {
      const file = el.coneLayoutFile.files && el.coneLayoutFile.files[0];
      if (!file) {
        return;
      }
      const text = await readFileText(file);
      state.coneLayout = parseConeLayoutYaml(text);
      state.selectedConeIndex = 0;
      state.points.left_camera = {};
      state.points.right_camera = {};
      logStatus(`Loaded cone layout with ${state.coneLayout.cones.length} cones.`);
      renderAll();
    } catch (err) {
      logStatus(`Cone layout error: ${err.message}`);
    }
  });

  el.clickPayloadFile.addEventListener("change", async () => {
    try {
      const file = el.clickPayloadFile.files && el.clickPayloadFile.files[0];
      if (!file) {
        return;
      }
      const text = await readFileText(file);
      state.points = parseClickPayloadText(text);
      logStatus("Loaded click payload.");
      renderAll();
    } catch (err) {
      logStatus(`Click payload error: ${err.message}`);
    }
  });

  el.leftImageFile.addEventListener("change", () => {
    const file = el.leftImageFile.files && el.leftImageFile.files[0];
    if (file) {
      loadImageToCamera(file, "left");
    }
  });
  el.rightImageFile.addEventListener("change", () => {
    const file = el.rightImageFile.files && el.rightImageFile.files[0];
    if (file) {
      loadImageToCamera(file, "right");
    }
  });

  el.btnPrevCone.addEventListener("click", () => {
    if (!state.coneLayout) {
      return;
    }
    state.selectedConeIndex = Math.max(0, state.selectedConeIndex - 1);
    renderAll();
  });
  el.btnNextCone.addEventListener("click", () => {
    if (!state.coneLayout) {
      return;
    }
    state.selectedConeIndex = Math.min(state.coneLayout.cones.length - 1, state.selectedConeIndex + 1);
    renderAll();
  });
  el.btnClearLeft.addEventListener("click", () => clearCurrent("left"));
  el.btnClearRight.addEventListener("click", () => clearCurrent("right"));
  el.btnClearAll.addEventListener("click", () => {
    state.points.left_camera = {};
    state.points.right_camera = {};
    renderAll();
    logStatus("Cleared all click points.");
  });

  el.btnExportClickJson.addEventListener("click", () => {
    try {
      const payload = buildClickPayloadObject();
      downloadText("calibration_click_points.json", JSON.stringify(payload, null, 2), "application/json");
      logStatus("Exported calibration_click_points.json");
    } catch (err) {
      logStatus(`Export failed: ${err.message}`);
    }
  });

  el.btnExportCalibrationYaml.addEventListener("click", () => {
    try {
      const yaml = createCalibrationYaml();
      downloadText("calibration_points.yaml", yaml, "application/x-yaml");
      logStatus("Exported calibration_points.yaml");
    } catch (err) {
      logStatus(`Calibration export failed: ${err.message}`);
    }
  });

  renderAll();
}

initialize();
