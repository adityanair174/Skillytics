#!/bin/bash
# Switch a pilot machine off (it is then terminated) once it has nothing left to do for the match.
# 1_setup.sh copies this to s3://<bucket>/deploy/autostop.sh; every machine runs it from boot.
#   autostop.sh <mode> <bucket> <region> <match base> <finish job prefix>
# A GPU machine (mode both or worker) is done once the finish is queued (every slice is done: the
# finish runs on the finish machine) or the match stalls. The finish machine is done once the finish
# succeeds or fails for the last time. Before switching off, each machine copies its containers'
# logs to s3://<bucket>/deploy/pilot-logs/.
MODE=$1; B=$2; R=$3; BASE=$4; JOB=$5
field() {  # field <key> <json key>: prints the JSON value, or nothing
  aws s3 cp --region "$R" --quiet "s3://$B/$1" - 2>/dev/null | python3 -c "import json,sys; print(json.load(sys.stdin).get('$2') or '')" 2>/dev/null
}
while true; do
  done_reason=""
  if [ "$(field "$BASE/ingest_status.json" stalled)" = "True" ]; then
    done_reason="the match stalled"
  elif [ "$MODE" = "finish" ]; then
    st=$(field "$JOB/job_status.json" status)
    [ "$st" = "SUCCEEDED" ] && done_reason="finish SUCCEEDED"
    [ "$st" = "FAILED" ] && [ "$(field "$JOB/job_status.json" gave_up)" = "True" ] && done_reason="finish FAILED on its last attempt"
  elif aws s3 ls --region "$R" "s3://$B/$BASE/live/finish_queued.json" >/dev/null 2>&1; then
    done_reason="every slice is done and the finish is queued"
  fi
  if [ -n "$done_reason" ]; then
    sleep 120
    for c in worker ingest; do
      docker inspect $c >/dev/null 2>&1 || continue
      docker logs $c > /tmp/$c.log 2>&1
      aws s3 cp --region "$R" --quiet /tmp/$c.log "s3://$B/deploy/pilot-logs/$(hostname)-$c.log"
    done
    echo "$(date -u) $MODE: $done_reason: shutting down" | aws s3 cp --region "$R" --quiet - "s3://$B/deploy/pilot-logs/$(hostname)-autostop.txt"
    shutdown -h now
  fi
  sleep 60
done
