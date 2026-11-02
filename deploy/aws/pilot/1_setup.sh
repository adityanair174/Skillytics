#!/usr/bin/env bash
# Step 1 (run by Aditya): create (or update) the storage, queues and permissions, upload the code and
# models, publish the QF-era ground profile, and turn on the machines that start themselves (the
# scaler, deploy/aws/autoscale). From the end of this script an upload starts machines: CHARGES START
# with the next match, and stop as the machines leave by themselves; 4_teardown.sh pauses the scaler.
# Standing cost: about $0.40 a month for the four alarms (the scaler's runs are in the free tiers).
set -euo pipefail
source "$(dirname "$0")/env.sh"

echo "== 1/5 storage, queues, alarms and the worker policy (CloudFormation, ~2 min)"
# Creates the stack, or updates it to this template (2026-10-30: the finish queue); no change, no-op.
aws cloudformation deploy --stack-name "$STACK" \
  --template-file "$REPO/deploy/ground/aws/ground-uplink.cloudformation.yaml" \
  --capabilities CAPABILITY_NAMED_IAM --no-fail-on-empty-changeset \
  --parameter-overrides BucketName="$BUCKET" GroundId="$RIG_GROUND_ID" \
  --tags project=skillytics
WORKER_POLICY=$(stack_output WorkerPolicyArn)
echo "   stack ready; worker policy $WORKER_POLICY"

echo "== 2/5 the machines' role (worker policy + Session Manager, no SSH keys or open ports)"
if ! aws iam get-role --role-name "$ROLE" >/dev/null 2>&1; then
  aws iam create-role --role-name "$ROLE" --tags Key=project,Value=skillytics \
    --assume-role-policy-document '{"Version":"2012-10-17","Statement":[{"Effect":"Allow","Principal":{"Service":"ec2.amazonaws.com"},"Action":"sts:AssumeRole"}]}' >/dev/null
  aws iam attach-role-policy --role-name "$ROLE" --policy-arn "$WORKER_POLICY"
  aws iam attach-role-policy --role-name "$ROLE" --policy-arn arn:aws:iam::aws:policy/AmazonSSMManagedInstanceCore
  aws iam create-instance-profile --instance-profile-name "$ROLE" >/dev/null
  aws iam add-role-to-instance-profile --instance-profile-name "$ROLE" --role-name "$ROLE"
fi
echo "   role ready"

echo "== 3/5 code, models and boot scripts to s3://$BUCKET/deploy/"
( cd "$REPO" && git archive --format=tar.gz -o "$PILOT/code.tar.gz" HEAD product_pipeline deploy )
aws s3 cp --quiet "$PILOT/code.tar.gz" "s3://$BUCKET/deploy/code.tar.gz"
for m in ball-rfdetr-base-phase2i.pth osnet-ibn-x1-0-msmt17.pth rf-detr-large-2026.pth; do
  aws s3 cp --quiet "$MODELS/$m" "s3://$BUCKET/deploy/models/$m"
done
# The scaler's machines boot from these copies (2_launch.sh sends user_data.sh itself).
aws s3 cp --quiet "$(dirname "$0")/autostop.sh" "s3://$BUCKET/deploy/autostop.sh"
aws s3 cp --quiet "$(dirname "$0")/user_data.sh" "s3://$BUCKET/deploy/user_data.sh"
echo "   uploaded (code at $(cd "$REPO" && git rev-parse --short HEAD))"

echo "== 4/5 the ground profile for $GROUND_ID (QF-era calibration, live processing)"
PYTHONPATH="$REPO/product_pipeline/src" "${PYTHON:-/Users/adityanair/Dev/skillytics/.vision/bin/python}" -m product_pipeline.ground_ingest \
  publish-ground "$PILOT/ground_$GROUND_ID.yaml" --bucket "$BUCKET" \
  --field-spec "$REPO/product_pipeline/calibration/field_37_25x27_75.yaml" \
  --processing live --repo-root "$REPO" --region "$AWS_REGION" \
  --settings-json '{"compute_profile": "gpu", "identity_mode": "reid", "ball_weights": "/models/ball-rfdetr-base-phase2i.pth", "undistort_mode": "fisheye", "fisheye_balance": 0.0, "period_breaks_s": "auto", "team_seeds": "auto"}' \
  > "$PILOT/ground_profile.json"
echo "   published"

echo "== 5/5 the machines that start themselves (stack $COMPUTE_STACK: two Auto Scaling groups and the scaler, ~3 min)"
# `package` zips the scaler's folder to S3 and points the template at it (a new zip on every change).
aws cloudformation package --template-file "$REPO/deploy/aws/autoscale/compute.cloudformation.yaml" \
  --s3-bucket "$BUCKET" --s3-prefix deploy/cfn --output-template-file "$PILOT/compute.packaged.yaml" >/dev/null
aws cloudformation deploy --stack-name "$COMPUTE_STACK" --template-file "$PILOT/compute.packaged.yaml" \
  --capabilities CAPABILITY_NAMED_IAM --no-fail-on-empty-changeset \
  --parameter-overrides BucketName="$BUCKET" WorkerRoleName="$ROLE" \
    IngestQueueUrl="$(stack_output GroundIngestQueueUrl)" JobsQueueUrl="$(stack_output PipelineJobsQueueUrl)" \
    FinishQueueUrl="$(stack_output FinishJobsQueueUrl)" SliceInstanceType="$INSTANCE_TYPE" \
    MatchInstanceType="$FINISH_INSTANCE_TYPE" MaxSliceWorkers="$MAX_SLICE_WORKERS" MaxHours="$MAX_HOURS" \
  --tags project=skillytics
# A group must never move a running machine to another zone (AZRebalance ends the old one).
for g in "$SLICE_GROUP" "$MATCH_GROUP"; do
  aws autoscaling suspend-processes --auto-scaling-group-name "$g" --scaling-processes AZRebalance
done
aws events enable-rule --name "$SCALER"
echo "   the scaler is on. Messages waiting and running in each queue (above 0 starts machines within a minute):"
for q in GroundIngestQueueUrl PipelineJobsQueueUrl FinishJobsQueueUrl; do
  echo "   $q: $(aws sqs get-queue-attributes --queue-url "$(stack_output $q)" \
    --attribute-names ApproximateNumberOfMessages ApproximateNumberOfMessagesNotVisible \
    --query 'Attributes.[ApproximateNumberOfMessages,ApproximateNumberOfMessagesNotVisible]' --output text)"
done
echo "   next: an upload (3_upload.sh), then status.sh"
