#!/usr/bin/env bash
# Where the pilot stands: the machine, the ingest's view of the match, each slice, the finish job.
set -uo pipefail
source "$(dirname "$0")/env.sh"
IDS=$(cat "$PILOT/instance_ids" 2>/dev/null || true)
[ -n "$IDS" ] && aws ec2 describe-instances --instance-ids $IDS --query 'Reservations[].Instances[].[InstanceId,InstanceType,State.Name,LaunchTime]' --output text
BASE="matches/$GROUND_ID/$MATCH"
aws s3 cp --quiet "s3://$BUCKET/$BASE/ingest_status.json" - 2>/dev/null | python3 -c 'import json,sys; s=json.load(sys.stdin); print("ingest:", s.get("status"), s.get("job_id") or "", s.get("warnings") or "")' 2>/dev/null || echo "ingest: no status yet"
aws s3 cp --quiet "s3://$BUCKET/$BASE/live/state.json" - 2>/dev/null | python3 -c 'import json,sys; s=json.load(sys.stdin); print("slices queued:", len(s["slices"]), "final_total:", s.get("final_total"))' 2>/dev/null || echo "live state: none yet"
echo "slices done: $(aws s3 ls "s3://$BUCKET/$BASE/live/slices/" --recursive 2>/dev/null | grep -c '/done.json$')"
aws s3 ls "s3://$BUCKET/$BASE/live/finish_queued.json" >/dev/null 2>&1 && echo "finish: queued"
aws s3 cp --quiet "s3://$BUCKET/jobs/${GROUND_ID}_$MATCH/job_status.json" - 2>/dev/null | python3 -c 'import json,sys; s=json.load(sys.stdin); print("finish:", s.get("status"), s.get("attempt") or "", (s.get("error") or "")[-200:])' 2>/dev/null || echo "finish: not started"
