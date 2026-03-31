#!/usr/bin/env bash
set -euo pipefail

API_BASE_URL="${API_BASE_URL:-http://localhost:8080}"
JOB_ID="${JOB_ID:-}"
OUT_JSON="${OUT_JSON:-/tmp/product_pipeline_presign.json}"

LEFT_VIDEO_FILENAME="${LEFT_VIDEO_FILENAME:-left.mp4}"
RIGHT_VIDEO_FILENAME="${RIGHT_VIDEO_FILENAME:-right.mp4}"
CALIBRATION_POINTS_FILENAME="${CALIBRATION_POINTS_FILENAME:-calibration_points.yaml}"
FIELD_SPEC_FILENAME="${FIELD_SPEC_FILENAME:-field_spec.yaml}"

LEFT_VIDEO_CONTENT_TYPE="${LEFT_VIDEO_CONTENT_TYPE:-video/mp4}"
RIGHT_VIDEO_CONTENT_TYPE="${RIGHT_VIDEO_CONTENT_TYPE:-video/mp4}"
CALIBRATION_POINTS_CONTENT_TYPE="${CALIBRATION_POINTS_CONTENT_TYPE:-application/x-yaml}"
FIELD_SPEC_CONTENT_TYPE="${FIELD_SPEC_CONTENT_TYPE:-application/x-yaml}"

REQUEST_JSON="$(python - <<'PY'
import json
import os

payload = {
    "left_video_filename": os.environ["LEFT_VIDEO_FILENAME"],
    "right_video_filename": os.environ["RIGHT_VIDEO_FILENAME"],
    "calibration_points_filename": os.environ["CALIBRATION_POINTS_FILENAME"],
    "field_spec_filename": os.environ["FIELD_SPEC_FILENAME"],
    "left_video_content_type": os.environ["LEFT_VIDEO_CONTENT_TYPE"],
    "right_video_content_type": os.environ["RIGHT_VIDEO_CONTENT_TYPE"],
    "calibration_points_content_type": os.environ["CALIBRATION_POINTS_CONTENT_TYPE"],
    "field_spec_content_type": os.environ["FIELD_SPEC_CONTENT_TYPE"],
}
job_id = os.environ.get("JOB_ID", "").strip()
if job_id:
    payload["job_id"] = job_id
print(json.dumps(payload))
PY
)"

mkdir -p "$(dirname "$OUT_JSON")"
curl -sS -X POST "${API_BASE_URL%/}/v1/jobs/presign-uploads" \
  -H "Content-Type: application/json" \
  -d "$REQUEST_JSON" | tee "$OUT_JSON"
echo
echo "Saved presign response to: $OUT_JSON"
