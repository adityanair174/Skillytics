#!/usr/bin/env bash
set -euo pipefail

# Compare canonical runtime outputs for 8pt vs 10pt calibration on the same smoke clips.
# Safe to run from repo root.

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

PYTHON_BIN="${PYTHON_BIN:-$REPO_ROOT/.vision/bin/python}"
if [[ ! -x "$PYTHON_BIN" ]]; then
  if command -v python3 >/dev/null 2>&1; then
    PYTHON_BIN="$(command -v python3)"
  elif command -v python >/dev/null 2>&1; then
    PYTHON_BIN="$(command -v python)"
  else
    echo "ERROR: No usable Python interpreter found. Set PYTHON_BIN or create $REPO_ROOT/.vision." >&2
    exit 1
  fi
fi

LEFT_VIDEO="$REPO_ROOT/data/test_clips/cam0_30s_smoke.mp4"
RIGHT_VIDEO="$REPO_ROOT/data/test_clips/cam1_30s_smoke.mp4"
FIELD_SPEC="$REPO_ROOT/product_pipeline/calibration/field_37_25x27_75.yaml"
CAL_8PT="$REPO_ROOT/product_pipeline/calibration/calibration_undistorted_8pt.yaml"
CAL_10PT="$REPO_ROOT/product_pipeline/calibration/calibration_points.yaml"

OUT_ROOT="$REPO_ROOT/output/calibration_runtime_compare"
OUT_8PT="$OUT_ROOT/8pt"
OUT_10PT="$OUT_ROOT/10pt"

for p in "$LEFT_VIDEO" "$RIGHT_VIDEO" "$FIELD_SPEC" "$CAL_8PT" "$CAL_10PT"; do
  if [[ ! -f "$p" ]]; then
    echo "ERROR: Missing required input: $p" >&2
    exit 2
  fi
done

mkdir -p "$OUT_ROOT"
rm -rf "$OUT_8PT" "$OUT_10PT"

echo "Running 8pt baseline (fast smoke mode via mock detection)..."
PYTHONPATH="$REPO_ROOT/product_pipeline/src${PYTHONPATH:+:$PYTHONPATH}" \
"$PYTHON_BIN" -m product_pipeline.run_game \
  --left-video "$LEFT_VIDEO" \
  --right-video "$RIGHT_VIDEO" \
  --calibration-points "$CAL_8PT" \
  --field-spec "$FIELD_SPEC" \
  --right-offset-frames 0 \
  --detection-mode mock \
  --skip-team-detection \
  --output-dir "$OUT_8PT"

echo "Running 10pt candidate (fast smoke mode via mock detection)..."
PYTHONPATH="$REPO_ROOT/product_pipeline/src${PYTHONPATH:+:$PYTHONPATH}" \
"$PYTHON_BIN" -m product_pipeline.run_game \
  --left-video "$LEFT_VIDEO" \
  --right-video "$RIGHT_VIDEO" \
  --calibration-points "$CAL_10PT" \
  --field-spec "$FIELD_SPEC" \
  --right-offset-frames 0 \
  --detection-mode mock \
  --skip-team-detection \
  --output-dir "$OUT_10PT"

echo
printf 'Artifacts summary (8pt vs 10pt)\n'
"$PYTHON_BIN" - "$OUT_8PT" "$OUT_10PT" <<'PY'
import json
import os
import sys
from pathlib import Path

runs = [("8pt", Path(sys.argv[1])), ("10pt", Path(sys.argv[2]))]

for label, out_dir in runs:
    manifest_path = out_dir / "run_manifest.json"
    print(f"\n[{label}] {out_dir}")
    print(f"- run_manifest.json: {'yes' if manifest_path.exists() else 'no'}")
    if not manifest_path.exists():
        continue
    m = json.loads(manifest_path.read_text(encoding="utf-8"))

    outputs = m.get("outputs", {}) or {}
    def has_output(key):
        p = outputs.get(key)
        if not p:
            return "no"
        full = out_dir / Path(p).name if not os.path.isabs(p) else Path(p)
        return "yes" if full.exists() else "missing"

    print("- field map/minimap artifacts:")
    for k in [
        "field_map_timeline_json",
        "field_map_timeline_polished_json",
        "field_map_overlay_mp4",
        "field_map_overlay_debug_mp4",
    ]:
        print(f"  - {k}: {has_output(k)}")

    ps = m.get("projection_support", {}) or {}
    if ps:
        print("- projection support stats:")
        print(f"  - exact_pct: {ps.get('exact_pct')}")
        print(f"  - degraded_pct: {ps.get('degraded_pct')}")
        print(f"  - unsupported_pct: {ps.get('unsupported_pct')}")
        print(f"  - risk_flags: {ps.get('risk_flags')}")
    else:
        print("- projection support stats: not present")

    dq = m.get("distance_quality", {}) or {}
    if dq:
        print("- distance/calibration quality:")
        for k in [
            "calibration_gate_passed",
            "left_reprojection_rmse_m",
            "right_reprojection_rmse_m",
            "matched_point_count",
            "fusion_mode",
            "analytics_projection_quality",
        ]:
            print(f"  - {k}: {dq.get(k)}")
    else:
        print("- distance/calibration quality: not present")

print("\nDone.")
PY
