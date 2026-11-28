#!/bin/bash
# Switch a cloud machine off (it is then terminated) once it has nothing left to do.
# 1_setup.sh copies this to s3://<bucket>/deploy/autostop.sh; every machine runs it from boot.
#   autostop.sh <mode> <bucket> <region> <match base> <finish job prefix> \
#     [<group> <idle minutes> <max hours> <queue url>...]
# A machine started by hand (2_launch.sh) watches one match. A GPU machine (mode both or worker) is
# done once the finish is queued (every slice is done: the finish runs on the finish machine) or the
# match stalls. The finish machine is done once the finish succeeds or fails for the last time.
# A machine started by the scaler (deploy/aws/autoscale) watches no match, so it serves any match at
# any ground. A slice worker (mode slice) is done once its job_worker has exited by itself (no slice
# for <idle minutes>). The match machine (mode match) is done once every queue given has had nothing
# waiting or running for <idle minutes> checks in a row (one a minute): the slices still running
# count, so it is there when the last one queues the finish. Both are done <max hours> less 10 min
# after boot (user_data.sh switches the machine off at <max hours>), and boot-failed is done at once.
# Before switching off, each machine copies its boot log (each step timed) and its containers' logs to
# s3://<bucket>/deploy/pilot-logs/<UTC date>/. A machine of the scaler's leaves its group, one fewer
# wanted, so the group does not start another in its place.
MODE=$1; B=$2; R=$3; BASE=$4; JOB=$5; GROUP=${6:-}; IDLE_MINUTES=${7:-15}; MAX_HOURS=${8:-9}
shift $(($# < 8 ? $# : 8)); QUEUES=("$@")
INTERVAL=${AUTOSTOP_INTERVAL_S:-60}; UPTIME_FILE=${AUTOSTOP_UPTIME_FILE:-/proc/uptime}
field() {  # field <key> <json key>: prints the JSON value, or nothing
  aws s3 cp --region "$R" --quiet "s3://$B/$1" - 2>/dev/null | python3 -c "import json,sys; print(json.load(sys.stdin).get('$2') or '')" 2>/dev/null
}
queues_idle() {  # true only when every queue reads 0 waiting and 0 running (a failed read is not idle)
  local q counts
  for q in "${QUEUES[@]}"; do
    counts=$(aws sqs get-queue-attributes --region "$R" --queue-url "$q" \
      --attribute-names ApproximateNumberOfMessages ApproximateNumberOfMessagesNotVisible \
      --query 'Attributes.[ApproximateNumberOfMessages,ApproximateNumberOfMessagesNotVisible]' --output text) || return 1
    [ "$(echo $counts)" = "0 0" ] || return 1
  done
  [ "${#QUEUES[@]}" -gt 0 ]
}
instance_id() {
  local token
  token=$(curl -s -X PUT http://169.254.169.254/latest/api/token -H "X-aws-ec2-metadata-token-ttl-seconds: 300")
  curl -s -H "X-aws-ec2-metadata-token: $token" http://169.254.169.254/latest/meta-data/instance-id
}
leave() {  # leave <reason>: copy the logs, then leave the group (or switch off)
  local logs tmp=${TMPDIR:-/tmp} c
  logs="s3://$B/deploy/pilot-logs/$(date -u +%Y-%m-%d)/$(hostname)"
  for c in worker ingest; do
    docker inspect $c >/dev/null 2>&1 || continue
    docker logs $c > "$tmp/$c.log" 2>&1
    aws s3 cp --region "$R" --quiet "$tmp/$c.log" "$logs-$c.log"
  done
  aws s3 cp --region "$R" --quiet /var/log/skillytics-boot.log "$logs-boot.log"
  echo "$(date -u) $MODE: $1: shutting down" | aws s3 cp --region "$R" --quiet - "$logs-autostop.txt"
  if [ -n "$GROUP" ] && aws autoscaling terminate-instance-in-auto-scaling-group --region "$R" \
      --instance-id "$(instance_id)" --should-decrement-desired-capacity >/dev/null; then
    exit 0
  fi
  shutdown -h now
  exit 0
}
idle=0
while true; do
  done_reason=""
  up=$(cut -d. -f1 "$UPTIME_FILE")
  case "$MODE" in
    boot-failed)
      done_reason="the boot failed (deploy/pilot-logs has its log)" ;;
    slice|match)
      if [ "$up" -ge $((MAX_HOURS * 3600 - 600)) ]; then
        done_reason="up ${MAX_HOURS} h less 10 min"
      elif [ "$MODE" = slice ]; then
        [ "$(docker inspect -f '{{.State.Status}} {{.State.ExitCode}}' worker 2>/dev/null)" = "exited 0" ] &&
          done_reason="no slice for $IDLE_MINUTES min"
      else
        if queues_idle; then idle=$((idle + 1)); else idle=0; fi
        [ "$idle" -ge "$IDLE_MINUTES" ] && done_reason="every queue empty for $idle checks"
      fi ;;
    *)
      if [ "$(field "$BASE/ingest_status.json" stalled)" = "True" ]; then
        done_reason="the match stalled"
      elif [ "$MODE" = "finish" ]; then
        st=$(field "$JOB/job_status.json" status)
        [ "$st" = "SUCCEEDED" ] && done_reason="finish SUCCEEDED"
        [ "$st" = "FAILED" ] && [ "$(field "$JOB/job_status.json" gave_up)" = "True" ] && done_reason="finish FAILED on its last attempt"
      elif aws s3 ls --region "$R" "s3://$B/$BASE/live/finish_queued.json" >/dev/null 2>&1; then
        done_reason="every slice is done and the finish is queued"
      fi
      # The machine watching one match waits 2 min, as before, once it is done.
      [ -n "$done_reason" ] && sleep $((INTERVAL * 2)) ;;
  esac
  [ -n "$done_reason" ] && leave "$done_reason"
  sleep "$INTERVAL"
done
