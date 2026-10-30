#!/usr/bin/env bash
# Step 1 (run by Aditya): create (or update) the storage, queues and permissions, upload the code and
# models, and publish the QF-era ground profile. Nothing here runs a machine; the stack's three alarms
# cost about $0.30 a month while it exists.
set -euo pipefail
source "$(dirname "$0")/env.sh"

echo "== 1/4 storage, queues, alarms and the worker policy (CloudFormation, ~2 min)"
# Creates the stack, or updates it to this template (2026-10-30: the finish queue); no change, no-op.
aws cloudformation deploy --stack-name "$STACK" \
  --template-file "$REPO/deploy/ground/aws/ground-uplink.cloudformation.yaml" \
  --capabilities CAPABILITY_NAMED_IAM --no-fail-on-empty-changeset \
  --parameter-overrides BucketName="$BUCKET" GroundId="$RIG_GROUND_ID" \
  --tags project=skillytics
WORKER_POLICY=$(stack_output WorkerPolicyArn)
echo "   stack ready; worker policy $WORKER_POLICY"

echo "== 2/4 the GPU machine's role (worker policy + Session Manager, no SSH keys or open ports)"
if ! aws iam get-role --role-name "$ROLE" >/dev/null 2>&1; then
  aws iam create-role --role-name "$ROLE" --tags Key=project,Value=skillytics \
    --assume-role-policy-document '{"Version":"2012-10-17","Statement":[{"Effect":"Allow","Principal":{"Service":"ec2.amazonaws.com"},"Action":"sts:AssumeRole"}]}' >/dev/null
  aws iam attach-role-policy --role-name "$ROLE" --policy-arn "$WORKER_POLICY"
  aws iam attach-role-policy --role-name "$ROLE" --policy-arn arn:aws:iam::aws:policy/AmazonSSMManagedInstanceCore
  aws iam create-instance-profile --instance-profile-name "$ROLE" >/dev/null
  aws iam add-role-to-instance-profile --instance-profile-name "$ROLE" --role-name "$ROLE"
fi
echo "   role ready"

echo "== 3/4 code and models to s3://$BUCKET/deploy/"
( cd "$REPO" && git archive --format=tar.gz -o "$PILOT/code.tar.gz" HEAD product_pipeline deploy )
aws s3 cp --quiet "$PILOT/code.tar.gz" "s3://$BUCKET/deploy/code.tar.gz"
for m in ball-rfdetr-base-phase2i.pth osnet-ibn-x1-0-msmt17.pth rf-detr-large-2026.pth; do
  aws s3 cp --quiet "$MODELS/$m" "s3://$BUCKET/deploy/models/$m"
done
aws s3 cp --quiet "$(dirname "$0")/autostop.sh" "s3://$BUCKET/deploy/autostop.sh"
echo "   uploaded (code at $(cd "$REPO" && git rev-parse --short HEAD))"

echo "== 4/4 the ground profile for $GROUND_ID (QF-era calibration, live processing)"
PYTHONPATH="$REPO/product_pipeline/src" "${PYTHON:-/Users/adityanair/Dev/skillytics/.vision/bin/python}" -m product_pipeline.ground_ingest \
  publish-ground "$PILOT/ground_$GROUND_ID.yaml" --bucket "$BUCKET" \
  --field-spec "$REPO/product_pipeline/calibration/field_37_25x27_75.yaml" \
  --processing live --repo-root "$REPO" --region "$AWS_REGION" \
  --settings-json '{"compute_profile": "gpu", "identity_mode": "reid", "ball_weights": "/models/ball-rfdetr-base-phase2i.pth", "undistort_mode": "fisheye", "fisheye_balance": 0.0, "period_breaks_s": "auto", "team_seeds": "auto"}' \
  > "$PILOT/ground_profile.json"
echo "   published; next: bash $(dirname "$0")/2_launch.sh"
