#!/usr/bin/env bash
# Where the pilot stands: the machine, the ingest's view of the match, each slice, the finish job.
set -uo pipefail
source "$(dirname "$0")/env.sh"
ID=$(cat "$PILOT/instance_id" 2>/dev/null || true)
[ -n "$ID" ] && aws ec2 describe-instances --instance-ids "$ID" --query 'Reservations[0].Instances[0].[InstanceId,State.Name,LaunchTime]' --output text
MATCH=${MATCH:-2025-07-05_16-52-17_qf1}
BASE="matches/$GROUND_ID/$MATCH"
aws s3 cp --quiet "s3://$BUCKET/$BASE/ingest_status.json" - 2>/dev/null | python3 -c 'import json,sys; s=json.load(sys.stdin); print("ingest:", s.get("status"), s.get("job_id") or "", s.get("warnings") or "")' 2>/dev/null || echo "ingest: no status yet"
aws s3 cp --quiet "s3://$BUCKET/$BASE/live/state.json" - 2>/dev/null | python3 -c 'import json,sys; s=json.load(sys.stdin); print("slices queued:", len(s["slices"]), "final_total:", s.get("final_total"))' 2>/dev/null || echo "live state: none yet"
echo "slices done: $(aws s3 ls "s3://$BUCKET/$BASE/live/slices/" --recursive 2>/dev/null | grep -c '/done.json$')"
aws s3 cp --quiet "s3://$BUCKET/jobs/${GROUND_ID}_$MATCH/job_status.json" - 2>/dev/null | python3 -c 'import json,sys; s=json.load(sys.stdin); print("finish:", s.get("status"))' 2>/dev/null || echo "finish: not started"
