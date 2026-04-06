"use strict";

const state = {
  coneLayout: null,
  guidance: null,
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
  guidanceFile: document.getElementById("guidanceFile"),
  clickPayloadFile: document.getElementById("clickPayloadFile"),
  leftImageFile: document.getElementById("leftImageFile"),
  rightImageFile: document.getElementById("rightImageFile"),
  btnPrevCone: document.getElementById("btnPrevCone"),
  btnNextCone: document.getElementById("btnNextCone"),
  btnNextTarget: document.getElementById("btnNextTarget"),
  btnClearLeft: document.getElementById("btnClearLeft"),
  btnClearRight: document.getElementById("btnClearRight"),
  btnClearAll: document.getElementById("btnClearAll"),
  btnExportClickJson: document.getElementById("btnExportClickJson"),
  btnExportCalibrationYaml: document.getElementById("btnExportCalibrationYaml"),
  allowBadExport: document.getElementById("allowBadExport"),
  selectedCone: document.getElementById("selectedCone"),
  fieldDimensions: document.getElementById("fieldDimensions"),
  matchedCount: document.getElementById("matchedCount"),
  guidanceSummary: document.getElementById("guidanceSummary"),
  validationSummary: document.getElementById("validationSummary"),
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
  const out = { left_camera: {}, right_camera: {}, image_sizes: {} };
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
  if (obj.image_sizes && typeof obj.image_sizes === "object") {
    for (const cameraKey of ["left_camera", "right_camera"]) {
      const size = obj.image_sizes[cameraKey];
      if (!size || typeof size !== "object") {
        continue;
      }
      const widthPx = Number(size.width_px);
      const heightPx = Number(size.height_px);
      if (!Number.isFinite(widthPx) || !Number.isFinite(heightPx) || widthPx <= 0 || heightPx <= 0) {
        throw new Error(`image_sizes.${cameraKey} must contain positive width_px and height_px`);
      }
      out.image_sizes[cameraKey] = {
        width_px: Math.round(widthPx),
        height_px: Math.round(heightPx),
      };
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

function normalizePredictedUv(value) {
  if (!Array.isArray(value) || value.length !== 2) {
    return null;
  }
  const u = Number(value[0]);
  const v = Number(value[1]);
  if (!Number.isFinite(u) || !Number.isFinite(v)) {
    return null;
  }
  return [u, v];
}

function normalizeCameraGuidance(obj, defaults) {
  const source = obj && typeof obj === "object" ? obj : {};
  const predictedUv = normalizePredictedUv(source.predicted_uv);
  const visibilityRaw = String(source.visibility || (predictedUv ? "visible" : "unusable")).trim();
  const visibility = ["visible", "near_edge", "unusable"].includes(visibilityRaw)
    ? visibilityRaw
    : (predictedUv ? "visible" : "unusable");
  const warningRadius = Number(source.warning_radius_px);
  const badRadius = Number(source.bad_radius_px);
  const distanceToEdge = Number(source.distance_to_edge_px);
  return {
    predicted_uv: predictedUv,
    visibility,
    warning_radius_px: Number.isFinite(warningRadius) ? warningRadius : defaults.warning_radius_px,
    bad_radius_px: Number.isFinite(badRadius) ? badRadius : defaults.bad_radius_px,
    distance_to_edge_px: Number.isFinite(distanceToEdge) ? distanceToEdge : null,
  };
}

function normalizeGuidancePayload(obj) {
  if (!obj || typeof obj !== "object" || !Array.isArray(obj.cones)) {
    throw new Error("Guidance JSON must contain a cones array");
  }

  const defaultWarning = Number(obj.validation && obj.validation.warning_radius_px);
  const defaultBad = Number(obj.validation && obj.validation.bad_radius_px);
  const defaults = {
    warning_radius_px: Number.isFinite(defaultWarning) ? defaultWarning : 28,
    bad_radius_px: Number.isFinite(defaultBad)
      ? defaultBad
      : (Number.isFinite(defaultWarning) ? defaultWarning * 2 : 56),
  };

  const cones = obj.cones.map((row, idx) => {
    if (!row || typeof row !== "object") {
      throw new Error(`guidance.cones[${idx}] must be an object`);
    }
    const coneId = String(row.cone_id || "").trim();
    if (!coneId) {
      throw new Error(`guidance.cones[${idx}].cone_id is required`);
    }
    const field = Array.isArray(row.field_xy_m) ? row.field_xy_m : [row.x_m, row.y_m];
    const fieldX = Number(field[0]);
    const fieldY = Number(field[1]);
    if (!Number.isFinite(fieldX) || !Number.isFinite(fieldY)) {
      throw new Error(`guidance.cones[${idx}] must include field coordinates`);
    }
    const overallRaw = String(row.overall_status || "").trim();
    const overallStatus = ["seed", "recommended", "optional", "unusable"].includes(overallRaw)
      ? overallRaw
      : "optional";
    return {
      cone_id: coneId,
      field_xy_m: [fieldX, fieldY],
      overall_status: overallStatus,
      left_camera: normalizeCameraGuidance(row.left_camera, defaults),
      right_camera: normalizeCameraGuidance(row.right_camera, defaults),
    };
  });

  const recommendedOrder = Array.isArray(obj.recommended_click_order)
    ? obj.recommended_click_order.map((value) => String(value))
    : cones.filter((row) => row.overall_status === "recommended").map((row) => row.cone_id);

  return {
    version: Number(obj.version || 1),
    field: obj.field || null,
    seed: obj.seed || null,
    validation: defaults,
    recommended_click_order: recommendedOrder,
    cones,
  };
}

function parseGuidancePayloadText(text) {
  const trimmed = text.trim();
  if (!trimmed) {
    throw new Error("Guidance JSON file is empty");
  }
  return normalizeGuidancePayload(JSON.parse(trimmed));
}

function layoutCones() {
  return state.coneLayout ? state.coneLayout.cones : [];
}

function cameraPointMap(cameraKey) {
  return cameraKey === "left" ? state.points.left_camera : state.points.right_camera;
}

function cameraFieldName(cameraKey) {
  return cameraKey === "left" ? "left_camera" : "right_camera";
}

function selectedCone() {
  const cones = layoutCones();
  if (cones.length === 0) {
    return null;
  }
  const idx = Math.max(0, Math.min(state.selectedConeIndex, cones.length - 1));
  return cones[idx];
}

function findConeIndexById(coneId) {
  const cones = layoutCones();
  return cones.findIndex((cone) => cone.cone_id === coneId);
}

function guidanceForCone(coneId) {
  if (!state.guidance) {
    return null;
  }
  return state.guidance.cones.find((cone) => cone.cone_id === coneId) || null;
}

function cameraGuidanceForCone(coneId, cameraKey) {
  const guide = guidanceForCone(coneId);
  if (!guide) {
    return null;
  }
  return guide[cameraFieldName(cameraKey)] || null;
}

function formatPoint(point) {
  if (!point) {
    return "-";
  }
  return `${point.u.toFixed(1)}, ${point.v.toFixed(1)}`;
}

function countMatchedPoints() {
  const cones = layoutCones();
  let count = 0;
  for (const cone of cones) {
    const cid = cone.cone_id;
    if (state.points.left_camera[cid] && state.points.right_camera[cid]) {
      count += 1;
    }
  }
  return count;
}

function isConeComplete(coneId) {
  return Boolean(state.points.left_camera[coneId] && state.points.right_camera[coneId]);
}

function isConeBlocked(coneId) {
  const guide = guidanceForCone(coneId);
  return Boolean(guide && guide.overall_status === "unusable");
}

function recommendedConeIds() {
  const cones = layoutCones();
  const validIds = new Set(cones.map((cone) => cone.cone_id));
  if (!state.guidance) {
    return [];
  }
  return state.guidance.recommended_click_order.filter((coneId) => validIds.has(coneId));
}

function findBestStartingIndex() {
  const cones = layoutCones();
  if (cones.length === 0) {
    return 0;
  }

  for (const coneId of recommendedConeIds()) {
    if (!isConeComplete(coneId)) {
      return findConeIndexById(coneId);
    }
  }

  for (let idx = 0; idx < cones.length; idx += 1) {
    const coneId = cones[idx].cone_id;
    if (!isConeBlocked(coneId) && !isConeComplete(coneId)) {
      return idx;
    }
  }

  return 0;
}

function findNextTargetIndex(fromIndex) {
  const cones = layoutCones();
  if (cones.length === 0) {
    return 0;
  }

  const currentCone = cones[Math.max(0, Math.min(fromIndex, cones.length - 1))];
  const currentId = currentCone ? currentCone.cone_id : "";
  const recommended = recommendedConeIds();
  if (recommended.length > 0) {
    const currentRecommendedIdx = recommended.indexOf(currentId);
    for (let step = 1; step <= recommended.length; step += 1) {
      const candidateId = recommended[(Math.max(currentRecommendedIdx, -1) + step) % recommended.length];
      if (!isConeComplete(candidateId)) {
        const idx = findConeIndexById(candidateId);
        if (idx >= 0) {
          return idx;
        }
      }
    }
  }

  for (let step = 1; step <= cones.length; step += 1) {
    const idx = (fromIndex + step + cones.length) % cones.length;
    const candidateId = cones[idx].cone_id;
    if (!isConeBlocked(candidateId) && !isConeComplete(candidateId)) {
      return idx;
    }
  }

  for (let step = 1; step <= cones.length; step += 1) {
    const idx = (fromIndex + step + cones.length) % cones.length;
    const candidateId = cones[idx].cone_id;
    if (!isConeBlocked(candidateId)) {
      return idx;
    }
  }

  return fromIndex;
}

function stepCone(delta) {
  const cones = layoutCones();
  if (cones.length === 0) {
    return;
  }
  state.selectedConeIndex = (state.selectedConeIndex + delta + cones.length) % cones.length;
  renderAll();
}

function jumpToNextTarget() {
  if (!state.coneLayout) {
    return;
  }
  state.selectedConeIndex = findNextTargetIndex(state.selectedConeIndex);
  renderAll();
}

function validationDistance(point, predictedUv) {
  const dx = point.u - predictedUv[0];
  const dy = point.v - predictedUv[1];
  return Math.sqrt(dx * dx + dy * dy);
}

function evaluateCameraClick(coneId, cameraKey) {
  const point = cameraPointMap(cameraKey)[coneId];
  const guide = cameraGuidanceForCone(coneId, cameraKey);

  if (!point) {
    return { status: "missing", label: "-", short_label: "-", distance_px: null };
  }

  if (!guide || !guide.predicted_uv) {
    return { status: "manual", label: "manual", short_label: "manual", distance_px: null };
  }

  if (guide.visibility === "unusable") {
    return { status: "bad", label: "bad blocked", short_label: "bad", distance_px: null };
  }

  const dist = validationDistance(point, guide.predicted_uv);
  if (dist <= guide.warning_radius_px) {
    return {
      status: "good",
      label: `good ${dist.toFixed(1)}px`,
      short_label: `good ${dist.toFixed(1)}px`,
      distance_px: dist,
    };
  }
  if (dist <= guide.bad_radius_px) {
    return {
      status: "warning",
      label: `warn ${dist.toFixed(1)}px`,
      short_label: `warn ${dist.toFixed(1)}px`,
      distance_px: dist,
    };
  }
  return {
    status: "bad",
    label: `bad ${dist.toFixed(1)}px`,
    short_label: `bad ${dist.toFixed(1)}px`,
    distance_px: dist,
  };
}

function aggregateValidationForCone(coneId) {
  const left = evaluateCameraClick(coneId, "left");
  const right = evaluateCameraClick(coneId, "right");
  const statuses = [left.status, right.status];
  let overall = "none";
  if (statuses.includes("bad")) {
    overall = "bad";
  } else if (statuses.includes("warning")) {
    overall = "warning";
  } else if (statuses.includes("good")) {
    overall = "good";
  } else if (statuses.includes("manual")) {
    overall = "manual";
  }
  return {
    status: overall,
    left,
    right,
    label:
      left.status === "missing" && right.status === "missing"
        ? "-"
        : `L ${left.short_label} | R ${right.short_label}`,
  };
}

function formatGuideStatus(coneId) {
  const guide = guidanceForCone(coneId);
  if (!guide) {
    return { text: "manual", class_name: "" };
  }
  switch (guide.overall_status) {
    case "seed":
      return { text: "seed", class_name: "guide-seed" };
    case "recommended":
      return { text: "recommended", class_name: "guide-recommended" };
    case "unusable":
      return { text: "outside usable view", class_name: "guide-unusable" };
    default: {
      const leftVisibility = guide.left_camera.visibility;
      const rightVisibility = guide.right_camera.visibility;
      if (leftVisibility === "near_edge" || rightVisibility === "near_edge") {
        return { text: "near edge", class_name: "guide-optional" };
      }
      return { text: "optional", class_name: "guide-optional" };
    }
  }
}

function updateStatusSummary() {
  const cones = layoutCones();
  if (cones.length === 0) {
    el.selectedCone.textContent = "-";
    el.fieldDimensions.textContent = "-";
    el.matchedCount.textContent = "0";
    el.guidanceSummary.textContent = "None";
    el.validationSummary.textContent = "-";
    return;
  }

  const selected = selectedCone();
  el.selectedCone.textContent = selected ? selected.cone_id : "-";
  el.fieldDimensions.textContent = `${state.coneLayout.field.length_m} x ${state.coneLayout.field.width_m} m`;
  el.matchedCount.textContent = String(countMatchedPoints());

  if (!state.guidance) {
    el.guidanceSummary.textContent = "None";
  } else {
    const counts = { seed: 0, recommended: 0, optional: 0, unusable: 0 };
    for (const cone of state.guidance.cones) {
      counts[cone.overall_status] = (counts[cone.overall_status] || 0) + 1;
    }
    el.guidanceSummary.textContent = `${counts.recommended} targets / ${counts.seed} seed / ${counts.unusable} blocked`;
  }

  if (!state.guidance) {
    el.validationSummary.textContent = "-";
  } else {
    let bad = 0;
    let warning = 0;
    for (const cone of cones) {
      const aggregate = aggregateValidationForCone(cone.cone_id);
      if (aggregate.status === "bad") {
        bad += 1;
      } else if (aggregate.status === "warning") {
        warning += 1;
      }
    }
    el.validationSummary.textContent = `bad ${bad} / warn ${warning}`;
  }
}

function renderConeTable() {
  el.coneTableBody.innerHTML = "";
  const cones = layoutCones();
  updateStatusSummary();
  if (cones.length === 0) {
    return;
  }

  cones.forEach((cone, idx) => {
    const cid = cone.cone_id;
    const leftPoint = state.points.left_camera[cid];
    const rightPoint = state.points.right_camera[cid];
    const guide = formatGuideStatus(cid);
    const validation = aggregateValidationForCone(cid);

    const tr = document.createElement("tr");
    if (idx === state.selectedConeIndex) {
      tr.classList.add("active");
    }
    const rawGuide = guidanceForCone(cid);
    if (rawGuide && rawGuide.overall_status === "recommended" && !isConeComplete(cid)) {
      tr.classList.add("suggested");
    }
    if (rawGuide && rawGuide.overall_status === "seed") {
      tr.classList.add("seeded");
    }
    if (rawGuide && rawGuide.overall_status === "unusable") {
      tr.classList.add("blocked");
    }
    tr.addEventListener("click", () => {
      state.selectedConeIndex = idx;
      renderAll();
    });

    const cells = [
      String(idx + 1),
      cid,
      cone.x_m.toFixed(2),
      cone.y_m.toFixed(2),
      formatPoint(leftPoint),
      formatPoint(rightPoint),
      guide.text,
      validation.label,
    ];

    cells.forEach((val, cellIdx) => {
      const td = document.createElement("td");
      td.textContent = val;
      if (cellIdx === 4 || cellIdx === 5) {
        td.className = val === "-" ? "missing" : "ok";
      }
      if (cellIdx === 6 && guide.class_name) {
        td.classList.add(guide.class_name);
      }
      if (cellIdx === 7) {
        if (validation.status === "good") {
          td.classList.add("validation-good");
        } else if (validation.status === "warning") {
          td.classList.add("validation-warning");
        } else if (validation.status === "bad") {
          td.classList.add("validation-bad");
        }
      }
      tr.appendChild(td);
    });
    el.coneTableBody.appendChild(tr);
  });
}

function markerColor(status, active) {
  if (active) {
    return "#f7ff80";
  }
  if (status === "warning") {
    return "#ffd166";
  }
  if (status === "bad") {
    return "#ff7f6f";
  }
  return "#84f5a4";
}

function drawMarker(context, coneId, point, active, validationStatus) {
  context.save();
  context.beginPath();
  context.arc(point.u, point.v, active ? 8 : 6, 0, Math.PI * 2);
  context.fillStyle = markerColor(validationStatus, active);
  context.fill();
  context.lineWidth = 2;
  context.strokeStyle = "rgba(6, 23, 15, 0.95)";
  context.stroke();
  context.font = "15px 'IBM Plex Mono', monospace";
  context.fillStyle = "#0b2319";
  context.fillText(coneId, point.u + 10, point.v - 10);
  context.restore();
}

function guidanceColor(overallStatus) {
  if (overallStatus === "seed") {
    return "#7ee3ff";
  }
  if (overallStatus === "recommended") {
    return "#ff7f6f";
  }
  if (overallStatus === "unusable") {
    return "#ff7f6f";
  }
  return "#ffd166";
}

function drawPredictedMarker(context, coneId, coneGuide, cameraGuide, active) {
  if (!cameraGuide.predicted_uv || cameraGuide.visibility === "unusable") {
    return;
  }

  const [u, v] = cameraGuide.predicted_uv;
  const color = guidanceColor(coneGuide.overall_status);
  const labelSuffix =
    coneGuide.overall_status === "seed"
      ? "seed"
      : coneGuide.overall_status === "recommended"
        ? "target"
        : cameraGuide.visibility === "near_edge"
          ? "edge"
          : "";

  context.save();
  context.strokeStyle = color;
  context.lineWidth = active ? 3 : 2;
  context.beginPath();
  context.moveTo(u - 9, v);
  context.lineTo(u + 9, v);
  context.moveTo(u, v - 9);
  context.lineTo(u, v + 9);
  context.stroke();

  if (active) {
    context.setLineDash([6, 4]);
    context.beginPath();
    context.arc(u, v, cameraGuide.warning_radius_px, 0, Math.PI * 2);
    context.stroke();
    context.setLineDash([]);
  }

  if (coneGuide.overall_status !== "optional" || active) {
    context.font = "14px 'IBM Plex Mono', monospace";
    context.fillStyle = color;
    const label = labelSuffix ? `${coneId} ${labelSuffix}` : coneId;
    context.fillText(label, u + 12, v - 12);
  }
  context.restore();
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

  const cones = layoutCones();
  if (cones.length === 0) {
    return;
  }

  const selected = selectedCone();

  if (state.guidance) {
    for (const cone of cones) {
      const guide = guidanceForCone(cone.cone_id);
      if (!guide) {
        continue;
      }
      const cameraGuide = cameraGuidanceForCone(cone.cone_id, cameraKey);
      if (!cameraGuide) {
        continue;
      }
      drawPredictedMarker(
        context,
        cone.cone_id,
        guide,
        cameraGuide,
        Boolean(selected && selected.cone_id === cone.cone_id),
      );
    }
  }

  const pointMap = cameraPointMap(cameraKey);
  for (const cone of cones) {
    const point = pointMap[cone.cone_id];
    if (!point) {
      continue;
    }
    const validation = evaluateCameraClick(cone.cone_id, cameraKey);
    drawMarker(
      context,
      cone.cone_id,
      point,
      Boolean(selected && selected.cone_id === cone.cone_id),
      validation.status,
    );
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

  const currentIndex = state.selectedConeIndex;
  const cameraMap = cameraPointMap(cameraKey);
  cameraMap[cone.cone_id] = {
    u: Number(u.toFixed(2)),
    v: Number(v.toFixed(2)),
  };

  const validation = evaluateCameraClick(cone.cone_id, cameraKey);
  const validationNote =
    validation.status === "missing" || validation.status === "manual"
      ? ""
      : ` [${validation.label}]`;
  logStatus(`Set ${cameraKey} point for ${cone.cone_id} to (${u.toFixed(1)}, ${v.toFixed(1)}).${validationNote}`);

  if (isConeComplete(cone.cone_id)) {
    if (state.guidance) {
      state.selectedConeIndex = findNextTargetIndex(currentIndex);
    } else if (state.coneLayout && currentIndex < state.coneLayout.cones.length - 1) {
      state.selectedConeIndex = currentIndex + 1;
    }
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
    image_sizes: {
      left_camera: {
        width_px: el.leftCanvas.width,
        height_px: el.leftCanvas.height,
      },
      right_camera: {
        width_px: el.rightCanvas.width,
        height_px: el.rightCanvas.height,
      },
    },
    left_camera: leftRows,
    right_camera: rightRows,
  };
}

function collectSuspiciousCones() {
  const out = [];
  if (!state.guidance || !state.coneLayout) {
    return out;
  }

  for (const cone of state.coneLayout.cones) {
    const cid = cone.cone_id;
    const guide = guidanceForCone(cid);
    if (!guide || guide.overall_status === "seed") {
      continue;
    }
    const left = evaluateCameraClick(cid, "left");
    const right = evaluateCameraClick(cid, "right");
    if (left.status === "bad" || right.status === "bad") {
      out.push({
        cone_id: cid,
        left_status: left.status,
        right_status: right.status,
      });
    }
  }
  return out;
}

function createCalibrationYaml() {
  if (!state.coneLayout) {
    throw new Error("Cone layout is not loaded.");
  }

  const suspicious = collectSuspiciousCones();
  if (suspicious.length > 0 && !el.allowBadExport.checked) {
    const coneIds = suspicious.map((row) => row.cone_id).join(", ");
    throw new Error(
      `Suspicious guided clicks detected for ${coneIds}. Review the clicks or enable the export override checkbox.`,
    );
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
  lines.push("  image_size_px:");
  lines.push(`    width_px: ${Math.round(el.leftCanvas.width)}`);
  lines.push(`    height_px: ${Math.round(el.leftCanvas.height)}`);
  lines.push("  cone_ids:");
  matched.forEach((row) => lines.push(`    - ${row.cone_id}`));
  lines.push("  image_points:");
  matched.forEach((row) => lines.push(`    - [${fmt(row.left_u)}, ${fmt(row.left_v)}]`));
  lines.push("  field_points_m:");
  matched.forEach((row) => lines.push(`    - [${fmt(row.x_m)}, ${fmt(row.y_m)}]`));
  lines.push("");
  lines.push("right_camera:");
  lines.push("  image_size_px:");
  lines.push(`    width_px: ${Math.round(el.rightCanvas.width)}`);
  lines.push(`    height_px: ${Math.round(el.rightCanvas.height)}`);
  lines.push("  cone_ids:");
  matched.forEach((row) => lines.push(`    - ${row.cone_id}`));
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
  const target = cameraPointMap(cameraKey);
  delete target[cone.cone_id];
  renderAll();
}

function resetSelectionToBestStart() {
  if (!state.coneLayout) {
    return;
  }
  state.selectedConeIndex = findBestStartingIndex();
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
      state.points.left_camera = {};
      state.points.right_camera = {};
      resetSelectionToBestStart();
      logStatus(`Loaded cone layout with ${state.coneLayout.cones.length} cones.`);
      renderAll();
    } catch (err) {
      logStatus(`Cone layout error: ${err.message}`);
    }
  });

  el.guidanceFile.addEventListener("change", async () => {
    try {
      const file = el.guidanceFile.files && el.guidanceFile.files[0];
      if (!file) {
        return;
      }
      const text = await readFileText(file);
      state.guidance = parseGuidancePayloadText(text);
      if (state.coneLayout) {
        resetSelectionToBestStart();
      }
      logStatus(`Loaded guidance JSON with ${state.guidance.recommended_click_order.length} recommended targets.`);
      renderAll();
    } catch (err) {
      logStatus(`Guidance error: ${err.message}`);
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
      if (state.coneLayout) {
        resetSelectionToBestStart();
      }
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

  el.btnPrevCone.addEventListener("click", () => stepCone(-1));
  el.btnNextCone.addEventListener("click", () => stepCone(1));
  el.btnNextTarget.addEventListener("click", () => jumpToNextTarget());
  el.btnClearLeft.addEventListener("click", () => clearCurrent("left"));
  el.btnClearRight.addEventListener("click", () => clearCurrent("right"));
  el.btnClearAll.addEventListener("click", () => {
    state.points.left_camera = {};
    state.points.right_camera = {};
    resetSelectionToBestStart();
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
