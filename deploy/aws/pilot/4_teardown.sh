#!/usr/bin/env bash
# Step 4 (run by Aditya): end the GPU machine. CHARGES STOP HERE. The bucket, queues and alarms stay
# (cents a month); results in S3 stay too.
set -euo pipefail
source "$(dirname "$0")/env.sh"
IDS=$(cat "$PILOT/instance_ids" 2>/dev/null || cat "$PILOT/instance_id")
aws ec2 terminate-instances --instance-ids $IDS --query 'TerminatingInstances[].[InstanceId,CurrentState.Name]' --output text
