#!/usr/bin/env bash
# Where the pilot stands: the scaler and its machines, the queues, the ingest's view of MATCH, each
# slice, the finish job.
set -uo pipefail
source "$(dirname "$0")/env.sh"
echo "scaler: $(aws events describe-rule --name "$SCALER" --query State --output text 2>/dev/null || echo 'not deployed')"
TAG=code-$(shasum -a 256 "$PILOT/code.tar.gz" 2>/dev/null | cut -c1-16)
echo "image $TAG (the code last uploaded): $(aws ecr describe-images --repository-name "$IMAGE_REPO" --image-ids imageTag="$TAG" \
  --query 'imageDetails[0].imagePushedAt' --output text 2>/dev/null || echo 'not built: machines build it at boot')"
aws autoscaling describe-auto-scaling-groups --auto-scaling-group-names "$SLICE_GROUP" "$MATCH_GROUP" \
  --query "AutoScalingGroups[].[AutoScalingGroupName,DesiredCapacity,MaxSize,join(',', Instances[].join(':', [InstanceId,LifecycleState]))]" \
  --output text 2>/dev/null | awk '{print "group", $1, "wanted", $2, "of max", $3, $4}'
for g in "$SLICE_GROUP" "$MATCH_GROUP"; do  # the last start or leave, and why (a quota or capacity refusal shows here)
  aws autoscaling describe-scaling-activities --auto-scaling-group-name "$g" --max-items 1 \
    --query 'Activities[].[StartTime,StatusCode,Description,StatusMessage]' --output text 2>/dev/null | sed "s/^/  $g last: /"
done
for q in GroundIngestQueueUrl PipelineJobsQueueUrl FinishJobsQueueUrl; do
  echo "$q waiting/running: $(aws sqs get-queue-attributes --queue-url "$(stack_output $q)" \
    --attribute-names ApproximateNumberOfMessages ApproximateNumberOfMessagesNotVisible \
    --query 'Attributes.[ApproximateNumberOfMessages,ApproximateNumberOfMessagesNotVisible]' --output text)"
done
IDS=$(cat "$PILOT/instance_ids" 2>/dev/null || true)
[ -n "$IDS" ] && aws ec2 describe-instances --instance-ids $IDS --query 'Reservations[].Instances[].[InstanceId,InstanceType,State.Name,LaunchTime]' --output text
BASE="matches/$GROUND_ID/$MATCH"
echo "match $MATCH:"
aws s3 cp --quiet "s3://$BUCKET/$BASE/ingest_status.json" - 2>/dev/null | python3 -c 'import json,sys; s=json.load(sys.stdin); print("ingest:", s.get("status"), s.get("job_id") or "", s.get("warnings") or "")' 2>/dev/null || echo "ingest: no status yet"
aws s3 cp --quiet "s3://$BUCKET/$BASE/live/state.json" - 2>/dev/null | python3 -c 'import json,sys; s=json.load(sys.stdin); print("slices queued:", len(s["slices"]), "final_total:", s.get("final_total"))' 2>/dev/null || echo "live state: none yet"
echo "slices done: $(aws s3 ls "s3://$BUCKET/$BASE/live/slices/" --recursive 2>/dev/null | grep -c '/done.json$')"
aws s3 ls "s3://$BUCKET/$BASE/live/finish_queued.json" >/dev/null 2>&1 && echo "finish: queued"
aws s3 cp --quiet "s3://$BUCKET/jobs/${GROUND_ID}_$MATCH/job_status.json" - 2>/dev/null | python3 -c 'import json,sys; s=json.load(sys.stdin); print("finish:", s.get("status"), s.get("attempt") or "", (s.get("error") or "")[-200:])' 2>/dev/null || echo "finish: not started"
