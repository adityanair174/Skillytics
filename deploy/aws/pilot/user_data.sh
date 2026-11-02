#!/bin/bash
# Runs once on a cloud machine at boot: fetch code and models, pull (or build) the image, start its
# containers.
# Started by hand (2_launch.sh), with MATCH set:
#   both: the ingest and one GPU worker (slices); worker: a GPU worker only; finish: a CPU worker on the
#   finish queue (no GPU: the finish runs no model).
# Started by the scaler (deploy/aws/autoscale, from 1_setup.sh's copy in S3), for any match:
#   slice: a GPU worker that exits after IDLE_MINUTES without a slice; match: the ingest and a CPU
#   worker on the finish queue.
# The machine switches itself off after MAX_HOURS (and is then terminated), or sooner once it has
# nothing left to do (autostop.sh); a machine of the scaler's whose boot fails leaves at once.
set -euxo pipefail
exec > >(tee -a /var/log/skillytics-boot.log) 2>&1
PS4='+ $(date -u +%H:%M:%S) '  # each traced step with its time: how long the boot took, and where
BUCKET=__BUCKET__; REGION=__REGION__; INGEST_Q=__INGEST_Q__; JOBS_Q=__JOBS_Q__; FINISH_Q=__FINISH_Q__
MAX_HOURS=__MAX_HOURS__; MODE=__MODE__; MATCH_BASE=__MATCH_BASE__; FINISH_JOB=__FINISH_JOB__
ASG=__ASG__; IDLE_MINUTES=__IDLE_MINUTES__
shutdown -h +$((MAX_HOURS * 60)) "skillytics pilot cost cap" || true
mkdir -p /opt/skillytics/models /opt/skillytics/code /data
command -v aws >/dev/null || snap install aws-cli --classic || (apt-get update && apt-get install -y awscli)
AUTOSTOP=(/opt/skillytics/autostop.sh "$MODE" "$BUCKET" "$REGION" "$MATCH_BASE" "$FINISH_JOB" "$ASG" "$IDLE_MINUTES"
  "$MAX_HOURS" "$INGEST_Q" "$JOBS_Q" "$FINISH_Q")
HAVE_AUTOSTOP=0
aws s3 cp --region $REGION s3://$BUCKET/deploy/autostop.sh /opt/skillytics/autostop.sh && chmod +x /opt/skillytics/autostop.sh && HAVE_AUTOSTOP=1
# The scaler would start machine after machine for the waiting work: a failed boot leaves its group at once.
if [ -n "$ASG" ] && [ "$HAVE_AUTOSTOP" = 1 ]; then
  trap 'AUTOSTOP[1]=boot-failed; "${AUTOSTOP[@]}"' ERR
fi
aws s3 cp --region $REGION s3://$BUCKET/deploy/code.tar.gz /opt/skillytics/code.tar.gz
tar -xzf /opt/skillytics/code.tar.gz -C /opt/skillytics/code
aws s3 cp --region $REGION --recursive s3://$BUCKET/deploy/models/ /opt/skillytics/models/
cd /opt/skillytics/code
# The same image everywhere (one FFmpeg, one set of libraries); without --gpus it runs on the CPU.
# 1_setup.sh has CodeBuild build it once per code version (deploy/aws/autoscale), tagged with the hash
# of code.tar.gz: pull that image (~2-3 min), or build it here (~15 min) when there is none.
pull_image() {  # pull_image <code.tar.gz>: tag the image built from exactly this code skillytics-gpu
  local registry tag
  tag=code-$(sha256sum "$1" | cut -c1-16)
  registry=$(aws sts get-caller-identity --region $REGION --query Account --output text).dkr.ecr.$REGION.amazonaws.com &&
    aws ecr get-login-password --region $REGION | docker login --username AWS --password-stdin "$registry" &&
    docker pull "$registry/skillytics-gpu:$tag" && docker tag "$registry/skillytics-gpu:$tag" skillytics-gpu
}
pull_image /opt/skillytics/code.tar.gz || docker build -f deploy/gpu/Dockerfile -t skillytics-gpu product_pipeline
COMMON="--network host -v /opt/skillytics/models:/models -v /data:/data -e AWS_REGION=$REGION -e AWS_DEFAULT_REGION=$REGION"
# Only one machine runs the ingest (both, or the scaler's single match machine): it is the single
# writer of each match's live state.
if [ "$MODE" = "both" ] || [ "$MODE" = "match" ]; then
  docker run -d --name ingest $COMMON --restart unless-stopped --entrypoint python skillytics-gpu -m product_pipeline.ground_ingest run \
    --queue-url "$INGEST_Q" --pipeline-queue-url "$JOBS_Q" --finish-queue-url "$FINISH_Q" \
    --region $REGION --work-root /data/ingest --join-workers 1
fi
WORKER="--entrypoint python skillytics-gpu -m product_pipeline.job_worker --region $REGION --work-root /data/jobs --visibility-timeout-seconds 900"
case "$MODE" in
  finish|match)
    docker run -d --name worker $COMMON --restart unless-stopped $WORKER --queue-url "$FINISH_Q" ;;
  slice)
    # Its clean exit after IDLE_MINUTES without a slice is not restarted: autostop.sh then takes the
    # machine out of its group.
    docker run -d --name worker --gpus all $COMMON --restart on-failure $WORKER --queue-url "$JOBS_Q" \
      --exit-when-idle-seconds $((IDLE_MINUTES * 60)) ;;
  *)
    docker run -d --name worker --gpus all $COMMON --restart unless-stopped $WORKER --queue-url "$JOBS_Q" ;;
esac
trap - ERR
# Switch off (and so terminate) once this machine has nothing left to do.
if [ "$HAVE_AUTOSTOP" = 1 ]; then
  nohup setsid "${AUTOSTOP[@]}" > /var/log/skillytics-autostop.log 2>&1 < /dev/null &
fi
echo "skillytics pilot ready" > /var/log/skillytics-ready
