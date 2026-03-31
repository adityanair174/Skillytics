#!/usr/bin/env bash
set -euo pipefail

PRESIGN_JSON="${PRESIGN_JSON:-/tmp/product_pipeline_presign.json}"
CREATE_PAYLOAD_JSON="${CREATE_PAYLOAD_JSON:-/tmp/product_pipeline_create_payload.json}"
RIGHT_OFFSET_FRAMES="${RIGHT_OFFSET_FRAMES:-0}"
SETTINGS_JSON_PATH="${SETTINGS_JSON_PATH:-}"
OUTPUT_S3_URI_OVERRIDE="${OUTPUT_S3_URI_OVERRIDE:-}"

LEFT_VIDEO_PATH="${LEFT_VIDEO_PATH:-}"
RIGHT_VIDEO_PATH="${RIGHT_VIDEO_PATH:-}"
CALIBRATION_POINTS_PATH="${CALIBRATION_POINTS_PATH:-}"
FIELD_SPEC_PATH="${FIELD_SPEC_PATH:-}"

if [[ -z "$LEFT_VIDEO_PATH" || -z "$RIGHT_VIDEO_PATH" || -z "$CALIBRATION_POINTS_PATH" || -z "$FIELD_SPEC_PATH" ]]; then
  echo "LEFT_VIDEO_PATH, RIGHT_VIDEO_PATH, CALIBRATION_POINTS_PATH, FIELD_SPEC_PATH are required."
  exit 1
fi

for path in "$PRESIGN_JSON" "$LEFT_VIDEO_PATH" "$RIGHT_VIDEO_PATH" "$CALIBRATION_POINTS_PATH" "$FIELD_SPEC_PATH"; do
  if [[ ! -f "$path" ]]; then
    echo "Missing required file: $path"
    exit 1
  fi
done

upload_one() {
  local label="$1"
  local file_path="$2"

  local target_json
  target_json="$(python - "$PRESIGN_JSON" "$label" <<'PY'
import json
import sys

presign_path = sys.argv[1]
label = sys.argv[2]
with open(presign_path, "r", encoding="utf-8") as f:
    data = json.load(f)
target = data["upload_targets"][label]
print(json.dumps(target))
PY
)"

  local upload_url content_type
  upload_url="$(printf "%s" "$target_json" | python -c 'import json,sys; print(json.load(sys.stdin)["upload_url"])')"
  content_type="$(printf "%s" "$target_json" | python -c 'import json,sys; print(json.load(sys.stdin)["content_type"])')"

  curl -sS -X PUT "$upload_url" -H "Content-Type: $content_type" --upload-file "$file_path" >/dev/null
  echo "Uploaded $label from $file_path"
}

upload_one "left_video" "$LEFT_VIDEO_PATH"
upload_one "right_video" "$RIGHT_VIDEO_PATH"
upload_one "calibration_points" "$CALIBRATION_POINTS_PATH"
upload_one "field_spec" "$FIELD_SPEC_PATH"

mkdir -p "$(dirname "$CREATE_PAYLOAD_JSON")"
python - "$PRESIGN_JSON" "$CREATE_PAYLOAD_JSON" "$RIGHT_OFFSET_FRAMES" "$SETTINGS_JSON_PATH" "$OUTPUT_S3_URI_OVERRIDE" <<'PY'
import json
import os
import sys

presign_path = sys.argv[1]
create_out = sys.argv[2]
right_offset_frames = int(sys.argv[3])
settings_path = sys.argv[4].strip()
output_uri_override = sys.argv[5].strip()

with open(presign_path, "r", encoding="utf-8") as f:
    data = json.load(f)

payload = data["suggested_create_job_payload"]
payload["input"]["right_offset_frames"] = right_offset_frames

if settings_path:
    with open(settings_path, "r", encoding="utf-8") as sf:
        payload["settings"] = json.load(sf)
else:
    payload["settings"] = {}

if output_uri_override:
    payload["output_s3_uri"] = output_uri_override

with open(create_out, "w", encoding="utf-8") as f:
    json.dump(payload, f, indent=2)

print(json.dumps({"create_payload_json": create_out, "job_id": payload.get("job_id")}, indent=2))
PY

echo "Saved create-job payload to: $CREATE_PAYLOAD_JSON"
