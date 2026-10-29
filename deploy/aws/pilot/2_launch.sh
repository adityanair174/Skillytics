#!/usr/bin/env bash
# Step 2 (run by Aditya): start the one T4. CHARGES START HERE: about $0.58/hour on demand, plus a
# few cents for its disk. It builds the image (~15 min), then waits for work. It switches itself off
# after MAX_HOURS; 4_teardown.sh ends it sooner. `2_launch.sh worker` adds a GPU worker without the
# ingest (the account allows 8 vCPUs since 2026-10-30: two T4s at once).
MODE=both; [ "${1:-}" = "worker" ] && MODE=worker
set -euo pipefail
source "$(dirname "$0")/env.sh"
AMI=$(aws ssm get-parameter --name /aws/service/deeplearning/ami/x86_64/base-oss-nvidia-driver-gpu-ubuntu-22.04/latest/ami-id --query Parameter.Value --output text)
DATA=$(sed -e "s#__BUCKET__#$BUCKET#" -e "s#__REGION__#$AWS_REGION#" -e "s#__INGEST_Q__#$(stack_output GroundIngestQueueUrl)#" \
  -e "s#__JOBS_Q__#$(stack_output PipelineJobsQueueUrl)#" -e "s#__MAX_HOURS__#$MAX_HOURS#" -e "s#__MODE__#$MODE#" "$(dirname "$0")/user_data.sh")
ID=$(aws ec2 run-instances --image-id "$AMI" --instance-type "$INSTANCE_TYPE" --count 1 \
  --iam-instance-profile Name="$ROLE" --instance-initiated-shutdown-behavior terminate \
  --metadata-options HttpTokens=required,HttpPutResponseHopLimit=2 \
  --block-device-mappings '[{"DeviceName":"/dev/sda1","Ebs":{"VolumeSize":150,"VolumeType":"gp3","DeleteOnTermination":true}}]' \
  --tag-specifications "ResourceType=instance,Tags=[{Key=Name,Value=skillytics-pilot-t4-$MODE},{Key=project,Value=skillytics}]" \
  --user-data "$DATA" --query 'Instances[0].InstanceId' --output text)
[ "$MODE" = both ] && echo "$ID" > "$PILOT/instance_id"
echo "$ID" >> "$PILOT/instance_ids"
echo "Started $ID ($INSTANCE_TYPE, AMI $AMI). It is building; Claude will check it and upload QF-1."
