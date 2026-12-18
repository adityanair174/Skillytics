#!/usr/bin/env bash
# Step 1 (run by Aditya): create (or update) the storage, queues and permissions, upload the code and
# models, publish the ground profiles (the real rig and the QF-era replay ground), build the worker
# image for this code (CodeBuild to ECR),
# and turn on the machines that start themselves (the scaler, deploy/aws/autoscale). From the end of
# this script an upload starts machines: CHARGES START with the next match, and stop as the machines
# leave by themselves; 4_teardown.sh pauses the scaler.
# Standing cost: about $0.40 a month for the four alarms (the scaler's runs are in the free tiers) and
# about $0.55 a month for the images in ECR. Each image build: $0.01 a minute, ~$0.05-0.20.
set -euo pipefail
source "$(dirname "$0")/env.sh"

echo "== 1/6 storage, queues, alarms and the worker policy (CloudFormation, ~2 min)"
# Creates the stack, or updates it to this template (2026-10-30: the finish queue); no change, no-op.
aws cloudformation deploy --stack-name "$STACK" \
  --template-file "$REPO/deploy/ground/aws/ground-uplink.cloudformation.yaml" \
  --capabilities CAPABILITY_NAMED_IAM --no-fail-on-empty-changeset \
  --parameter-overrides BucketName="$BUCKET" GroundId="$RIG_GROUND_ID" \
  --tags project=skillytics
WORKER_POLICY=$(stack_output WorkerPolicyArn)
echo "   stack ready; worker policy $WORKER_POLICY"

echo "== 2/6 the machines' role (worker policy + Session Manager, no SSH keys or open ports)"
if ! aws iam get-role --role-name "$ROLE" >/dev/null 2>&1; then
  aws iam create-role --role-name "$ROLE" --tags Key=project,Value=skillytics \
    --assume-role-policy-document '{"Version":"2012-10-17","Statement":[{"Effect":"Allow","Principal":{"Service":"ec2.amazonaws.com"},"Action":"sts:AssumeRole"}]}' >/dev/null
  aws iam attach-role-policy --role-name "$ROLE" --policy-arn "$WORKER_POLICY"
  aws iam attach-role-policy --role-name "$ROLE" --policy-arn arn:aws:iam::aws:policy/AmazonSSMManagedInstanceCore
  aws iam create-instance-profile --instance-profile-name "$ROLE" >/dev/null
  aws iam add-role-to-instance-profile --instance-profile-name "$ROLE" --role-name "$ROLE"
fi
echo "   role ready"

echo "== 3/6 code, models and boot scripts to s3://$BUCKET/deploy/"
# Only what the image is built from: its tag is this file's hash (step 6), so other edits keep the image.
( cd "$REPO" && git archive --format=tar.gz -o "$PILOT/code.tar.gz" HEAD product_pipeline deploy/gpu )
aws s3 cp --quiet "$PILOT/code.tar.gz" "s3://$BUCKET/deploy/code.tar.gz"
for m in ball-rfdetr-base-phase2i.pth osnet-ibn-x1-0-msmt17.pth rf-detr-large-2026.pth; do
  aws s3 cp --quiet "$MODELS/$m" "s3://$BUCKET/deploy/models/$m"
done
if [ -f "$MODELS/ball-proposer-v2.pt" ]; then
  aws s3 cp --quiet "$MODELS/ball-proposer-v2.pt" "s3://$BUCKET/deploy/models/ball-proposer-v2.pt"
fi
# The scaler's machines boot from these copies (2_launch.sh sends user_data.sh itself).
aws s3 cp --quiet "$(dirname "$0")/autostop.sh" "s3://$BUCKET/deploy/autostop.sh"
aws s3 cp --quiet "$(dirname "$0")/user_data.sh" "s3://$BUCKET/deploy/user_data.sh"
echo "   uploaded (code at $(cd "$REPO" && git rev-parse --short HEAD))"

echo "== 4/6 the ground profiles: $RIG_GROUND_ID (the real rig, Marking-3) and prokick-qf (QF-era replays), live processing"
# The same settings for both. The new identity merge stays off (not validated).
SETTINGS_JSON='{"compute_profile": "gpu", "identity_mode": "reid", "ball_weights": "/models/ball-rfdetr-base-phase2i.pth", "undistort_mode": "fisheye", "fisheye_balance": 0.0, "period_breaks_s": "auto", "team_seeds": "auto"}'
# The ball proposer (product_pipeline/BALL_PROPOSER_2026_11.md) is off unless its ground is named here, comma
# separated: `BALL_PROPOSER=prokick-qf bash deploy/aws/pilot/1_setup.sh` tries it on the QF replays and leaves the
# real rig as it was. Paths are the worker's: the image holds the configs in /app/configs, and every machine
# copies s3://$BUCKET/deploy/models/ (above) to /models.
BALL_PROPOSER=${BALL_PROPOSER:-}
PROPOSER_SETTINGS='"ball_config": "/app/configs/ball_track_v2.hybrid_moderate.finer_tiling_4x8.exit_gate.static_spots.field_of_play.proposer.json", "ball_proposer": "/models/ball-proposer-v2.pt"'
# The stuck-camera ball retry (product_pipeline/BALL_STUCK_RETRY_2026_12.md: a slice camera that sat on a spare ball
# is tracked again with the still-lock rule) runs on the grounds named here, comma separated; `none` for no ground.
# On for both pilot grounds since its whole-match check passed on QF-2 (12 Dec 2026); to switch it off:
# `BALL_STUCK_RETRY=none bash deploy/aws/pilot/1_setup.sh`.
BALL_STUCK_RETRY=${BALL_STUCK_RETRY:-$RIG_GROUND_ID,prokick-qf}
# Ball tracker V3 (ball_v3/: tracks each slice's ball as a whole, with the motion proposer) runs on the grounds named
# here, comma separated; `none` for no ground, which keeps V2. On for both pilot grounds by the owner's decision of
# 18 Dec 2026, taken against its gates: on the labelled clips R1 and R3 failed, and on QF-2's labelled window team
# touches came out 23.4% low (evidence/benchmarks/ball-v3-2026-12/WHOLE_MATCH_CHECK.md). The stuck-camera retry still
# judges each slice and, for a stuck camera, runs V2's still-lock pass. To go back to V2:
# `BALL_TRACKER_V3=none bash deploy/aws/pilot/1_setup.sh`. A ground runs V3 or the V2 proposer (BALL_PROPOSER), not both.
BALL_TRACKER_V3=${BALL_TRACKER_V3:-$RIG_GROUND_ID,prokick-qf}
V3_SETTINGS='"ball_tracker": "v3", "ball_proposer": "/models/ball-proposer-v2.pt"'
publish_ground() {  # $1: the ground id, $2: its registry entry
  local settings=$SETTINGS_JSON
  case ",$BALL_TRACKER_V3," in
    *",$1,"*)
      case ",$BALL_PROPOSER," in
        *",$1,"*) echo "$1 is named in both BALL_TRACKER_V3 and BALL_PROPOSER: name it in one" >&2; exit 1 ;;
      esac
      [ -f "$MODELS/ball-proposer-v2.pt" ] || { echo "BALL_TRACKER_V3 names $1 but $MODELS/ball-proposer-v2.pt is missing" >&2; exit 1; }
      settings="${settings%\}}, $V3_SETTINGS}"
      echo "   $1: ball tracker V3" ;;
    *) echo "   $1: ball tracker V2" ;;
  esac
  case ",$BALL_PROPOSER," in
    *",$1,"*)
      [ -f "$MODELS/ball-proposer-v2.pt" ] || { echo "BALL_PROPOSER names $1 but $MODELS/ball-proposer-v2.pt is missing" >&2; exit 1; }
      settings="${settings%\}}, $PROPOSER_SETTINGS}"
      echo "   $1: ball proposer ON" ;;
  esac
  case ",$BALL_STUCK_RETRY," in
    *",$1,"*)
      settings="${settings%\}}, \"ball_stuck_retry\": \"on\"}"
      echo "   $1: stuck-camera ball retry ON" ;;
    *) echo "   $1: stuck-camera ball retry off" ;;
  esac
  PYTHONPATH="$REPO/product_pipeline/src" "${PYTHON:-/Users/adityanair/Dev/skillytics/.vision/bin/python}" -m product_pipeline.ground_ingest \
    publish-ground "$2" --bucket "$BUCKET" \
    --field-spec "$REPO/product_pipeline/calibration/field_37_25x27_75.yaml" \
    --processing live --repo-root "$REPO" --region "$AWS_REGION" \
    --settings-json "$settings" \
    > "$PILOT/ground_profile_$1.json"
  echo "   published $1"
}
# The real rig: the tracked registry entry (app publishing stays off until its consent block is filled in).
publish_ground "$RIG_GROUND_ID" "$REPO/product_pipeline/calibration/grounds/$RIG_GROUND_ID.yaml"
# The QF-era pose: a pilot-only entry (not committed), for the QF-1/QF-2 replays and the smoke test.
if [ -f "$PILOT/ground_prokick-qf.yaml" ]; then
  publish_ground prokick-qf "$PILOT/ground_prokick-qf.yaml"
else
  echo "   no $PILOT/ground_prokick-qf.yaml: the QF-era replay ground keeps its last published profile"
fi

echo "== 5/6 the machines that start themselves (stack $COMPUTE_STACK: two Auto Scaling groups, the scaler and the image build, ~3 min)"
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

echo "== 6/6 the worker image for this code (CodeBuild to ECR $IMAGE_REPO: first build ~20 min, a code change ~5)"
# A machine pulls the image tagged with the hash of the code.tar.gz it downloads, or builds it at boot
# (~15 min) when there is none: a failed build here only slows the boots down.
TAG=code-$(shasum -a 256 "$PILOT/code.tar.gz" | cut -c1-16)
if aws ecr describe-images --repository-name "$IMAGE_REPO" --image-ids imageTag="$TAG" >/dev/null 2>&1; then
  echo "   $TAG is already built"
else
  STATUS=NOT_STARTED
  BUILD=$(aws codebuild start-build --project-name "$IMAGE_BUILD" \
    --environment-variables-override name=IMAGE_TAG,value="$TAG",type=PLAINTEXT --query build.id --output text) &&
    STATUS=IN_PROGRESS && echo "   building $TAG ($BUILD)"
  while [ "$STATUS" = IN_PROGRESS ]; do
    sleep 30
    STATUS=$(aws codebuild batch-get-builds --ids "$BUILD" --query 'builds[0].buildStatus' --output text) || STATUS=UNKNOWN
  done
  if [ "$STATUS" = SUCCEEDED ]; then
    echo "   built $TAG"
  else
    echo "   WARNING: the image build ended $STATUS (log group /aws/codebuild/$IMAGE_BUILD). Machines build"
    echo "   the image at boot (~15 min each) until a build succeeds: run 1_setup.sh again."
  fi
fi
aws events enable-rule --name "$SCALER"
echo "   the scaler is on. Messages waiting and running in each queue (above 0 starts machines within a minute):"
for q in GroundIngestQueueUrl PipelineJobsQueueUrl FinishJobsQueueUrl; do
  echo "   $q: $(aws sqs get-queue-attributes --queue-url "$(stack_output $q)" \
    --attribute-names ApproximateNumberOfMessages ApproximateNumberOfMessagesNotVisible \
    --query 'Attributes.[ApproximateNumberOfMessages,ApproximateNumberOfMessagesNotVisible]' --output text)"
done
echo "   next: an upload (3_upload.sh), then status.sh"
