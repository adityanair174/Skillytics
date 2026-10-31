#!/usr/bin/env bash
# Manual fallback (run by Aditya): start a machine for one MATCH. CHARGES START HERE. Since 1_setup.sh
# deploys the scaler (deploy/aws/autoscale), uploads start their machines by themselves; this is for a
# run with the scaler paused (4_teardown.sh). The machine builds the image (~15 min), then waits for
# work, and switches itself off when it has nothing left to do (autostop.sh) or after MAX_HOURS;
# 4_teardown.sh ends it sooner.
#   2_launch.sh          the first T4 (g4dn.xlarge, ~$0.58/hour): the ingest and a GPU worker for slices
#   2_launch.sh worker   another T4 for slices, without the ingest (the account allows two T4s at once)
#   2_launch.sh finish   the finish machine (r7i.xlarge, 32 GiB, no GPU, ~$0.27/hour): the finish
#                        holds the whole match in memory, more than a T4 machine's 16 GB can spare
MODE=both; [ "${1:-}" = "worker" ] && MODE=worker; [ "${1:-}" = "finish" ] && MODE=finish
set -euo pipefail
source "$(dirname "$0")/env.sh"
TYPE=$INSTANCE_TYPE; [ "$MODE" = finish ] && TYPE=$FINISH_INSTANCE_TYPE
FINISH_Q=$(stack_output FinishJobsQueueUrl)
case "$FINISH_Q" in https://*) ;; *) echo "The stack has no finish queue yet: run 1_setup.sh first (it updates the stack)."; exit 1 ;; esac
# The scaler's match machine runs the ingest; a second ingest would also write each match's state.
if [ "$MODE" = both ] && [ -z "${FORCE:-}" ] && \
    [ "$(aws events describe-rule --name "$SCALER" --query State --output text 2>/dev/null)" = ENABLED ]; then
  echo "The scaler is on: uploads start their own machines, and its match machine runs the ingest."
  echo "Start 'worker' or 'finish' only, pause the scaler first (4_teardown.sh), or set FORCE=1."
  exit 1
fi
# The deep-learning AMI on every machine: Docker is installed, and the NVIDIA driver on the T4s.
AMI=$(aws ssm get-parameter --name /aws/service/deeplearning/ami/x86_64/base-oss-nvidia-driver-gpu-ubuntu-22.04/latest/ami-id --query Parameter.Value --output text)
DATA=$(sed -e "s#__BUCKET__#$BUCKET#" -e "s#__REGION__#$AWS_REGION#" -e "s#__INGEST_Q__#$(stack_output GroundIngestQueueUrl)#" \
  -e "s#__JOBS_Q__#$(stack_output PipelineJobsQueueUrl)#" -e "s#__FINISH_Q__#$FINISH_Q#" \
  -e "s#__MAX_HOURS__#$MAX_HOURS#" -e "s#__MODE__#$MODE#" -e "s#__MATCH_BASE__#matches/$GROUND_ID/$MATCH#" \
  -e "s#__FINISH_JOB__#jobs/${GROUND_ID}_$MATCH#" -e "s#__ASG__##" -e "s#__IDLE_MINUTES__#0#" "$(dirname "$0")/user_data.sh")
ID=$(aws ec2 run-instances --image-id "$AMI" --instance-type "$TYPE" --count 1 \
  --iam-instance-profile Name="$ROLE" --instance-initiated-shutdown-behavior terminate \
  --metadata-options HttpTokens=required,HttpPutResponseHopLimit=2 \
  --block-device-mappings '[{"DeviceName":"/dev/sda1","Ebs":{"VolumeSize":150,"VolumeType":"gp3","DeleteOnTermination":true}}]' \
  --tag-specifications "ResourceType=instance,Tags=[{Key=Name,Value=skillytics-pilot-$MODE},{Key=project,Value=skillytics}]" \
  --user-data "$DATA" --query 'Instances[0].InstanceId' --output text)
[ "$MODE" = both ] && echo "$ID" > "$PILOT/instance_id"
[ "$MODE" = finish ] && echo "$ID" > "$PILOT/finish_instance_id"
echo "$ID" >> "$PILOT/instance_ids"
echo "Started $ID ($TYPE, $MODE, AMI $AMI). It is building (~15 min)."
