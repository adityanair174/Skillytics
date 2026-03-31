#!/usr/bin/env bash
set -euo pipefail

API_BASE_URL="${API_BASE_URL:-http://localhost:8080}"
CREATE_PAYLOAD_JSON="${CREATE_PAYLOAD_JSON:-/tmp/product_pipeline_create_payload.json}"
OUT_JSON="${OUT_JSON:-/tmp/product_pipeline_create_job_response.json}"

if [[ ! -f "$CREATE_PAYLOAD_JSON" ]]; then
  echo "Missing create payload file: $CREATE_PAYLOAD_JSON"
  exit 1
fi

mkdir -p "$(dirname "$OUT_JSON")"
curl -sS -X POST "${API_BASE_URL%/}/v1/jobs" \
  -H "Content-Type: application/json" \
  -d @"$CREATE_PAYLOAD_JSON" | tee "$OUT_JSON"
echo
echo "Saved create-job response to: $OUT_JSON"
