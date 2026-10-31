#!/usr/bin/env bash
# Step 4 (run by Aditya): end every machine. CHARGES STOP HERE. It pauses the scaler first, so no
# upload starts a machine until 1_setup.sh turns it on again; work still in the queues waits there.
# The bucket, queues and alarms stay (cents a month); results in S3 stay too.
set -euo pipefail
source "$(dirname "$0")/env.sh"
aws events disable-rule --name "$SCALER" 2>/dev/null && echo "scaler paused" || echo "no scaler (stack $COMPUTE_STACK not deployed)"
for g in "$SLICE_GROUP" "$MATCH_GROUP"; do
  aws autoscaling update-auto-scaling-group --auto-scaling-group-name "$g" --desired-capacity 0 2>/dev/null || continue
  # Scale-in protection keeps a group from ending its machines, not EC2: end them directly. With the
  # count at 0 the group does not replace them.
  IDS=$(aws autoscaling describe-auto-scaling-groups --auto-scaling-group-names "$g" \
    --query 'AutoScalingGroups[0].Instances[].InstanceId' --output text)
  [ -n "$IDS" ] && [ "$IDS" != None ] && aws ec2 terminate-instances --instance-ids $IDS \
    --query 'TerminatingInstances[].[InstanceId,CurrentState.Name]' --output text
  echo "$g: 0 wanted"
done
# Machines started by hand (2_launch.sh).
IDS=$(cat "$PILOT/instance_ids" 2>/dev/null || cat "$PILOT/instance_id" 2>/dev/null || true)
[ -n "$IDS" ] && aws ec2 terminate-instances --instance-ids $IDS --query 'TerminatingInstances[].[InstanceId,CurrentState.Name]' --output text
exit 0
