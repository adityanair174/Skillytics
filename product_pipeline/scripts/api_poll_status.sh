#!/usr/bin/env bash
set -euo pipefail

API_BASE_URL="${API_BASE_URL:-http://localhost:8080}"
JOB_ID="${JOB_ID:-}"
OUTPUT_S3_URI="${OUTPUT_S3_URI:-}"
CREATE_JOB_RESPONSE_JSON="${CREATE_JOB_RESPONSE_JSON:-}"

POLL_INTERVAL_SECONDS="${POLL_INTERVAL_SECONDS:-5}"
MAX_POLLS="${MAX_POLLS:-120}"
OUT_JSON="${OUT_JSON:-/tmp/product_pipeline_job_status.json}"

if [[ -z "$JOB_ID" && -n "$CREATE_JOB_RESPONSE_JSON" ]]; then
  if [[ ! -f "$CREATE_JOB_RESPONSE_JSON" ]]; then
    echo "CREATE_JOB_RESPONSE_JSON not found: $CREATE_JOB_RESPONSE_JSON"
    exit 1
  fi
  JOB_ID="$(python - "$CREATE_JOB_RESPONSE_JSON" <<'PY'
import json
import sys
with open(sys.argv[1], "r", encoding="utf-8") as f:
    data = json.load(f)
print(str(data.get("job_id", "")).strip())
PY
)"
  if [[ -z "$OUTPUT_S3_URI" ]]; then
    OUTPUT_S3_URI="$(python - "$CREATE_JOB_RESPONSE_JSON" <<'PY'
import json
import sys
with open(sys.argv[1], "r", encoding="utf-8") as f:
    data = json.load(f)
print(str(data.get("output_s3_uri", "")).strip())
PY
)"
  fi
fi

if [[ -z "$JOB_ID" ]]; then
  echo "JOB_ID is required (or pass CREATE_JOB_RESPONSE_JSON)."
  exit 1
fi

mkdir -p "$(dirname "$OUT_JSON")"
tmp_resp="$(mktemp)"

for ((i=1; i<=MAX_POLLS; i++)); do
  query="include_download_urls=true"
  if [[ -n "$OUTPUT_S3_URI" ]]; then
    encoded_output="$(python - "$OUTPUT_S3_URI" <<'PY'
import sys
import urllib.parse
print(urllib.parse.quote(sys.argv[1], safe=""))
PY
)"
    query="${query}&output_s3_uri=${encoded_output}"
  fi

  url="${API_BASE_URL%/}/v1/jobs/${JOB_ID}?${query}"
  code="$(curl -sS -o "$tmp_resp" -w "%{http_code}" "$url" || true)"
  if [[ "$code" == "200" ]]; then
    cp "$tmp_resp" "$OUT_JSON"
    status="$(python - "$tmp_resp" <<'PY'
import json
import sys
with open(sys.argv[1], "r", encoding="utf-8") as f:
    data = json.load(f)
print(str(data.get("status", "UNKNOWN")))
PY
)"
    echo "Poll ${i}/${MAX_POLLS}: status=${status}"
    if [[ "$status" == "SUCCEEDED" || "$status" == "FAILED" ]]; then
      rm -f "$tmp_resp"
      cat "$OUT_JSON"
      echo
      echo "Saved final job status to: $OUT_JSON"
      exit 0
    fi
  elif [[ "$code" == "404" ]]; then
    echo "Poll ${i}/${MAX_POLLS}: status record not found yet."
  else
    echo "Poll ${i}/${MAX_POLLS}: unexpected HTTP ${code}"
    cat "$tmp_resp"
    echo
  fi
  sleep "$POLL_INTERVAL_SECONDS"
done

rm -f "$tmp_resp"
echo "Timed out waiting for terminal status for job_id=${JOB_ID}"
exit 1
