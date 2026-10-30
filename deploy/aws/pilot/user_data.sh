#!/bin/bash
# Runs once on a pilot machine at boot: fetch code and models, build the image, start its containers.
# MODE both: the ingest and one GPU worker (slices); worker: a GPU worker only; finish: a CPU worker
# on the finish queue (no GPU: the finish runs no model). The machine switches itself off after
# MAX_HOURS (and is then terminated), or sooner once it has nothing left to do (autostop.sh).
set -euxo pipefail
exec > >(tee -a /var/log/skillytics-boot.log) 2>&1
BUCKET=__BUCKET__; REGION=__REGION__; INGEST_Q=__INGEST_Q__; JOBS_Q=__JOBS_Q__; FINISH_Q=__FINISH_Q__
MAX_HOURS=__MAX_HOURS__; MODE=__MODE__; MATCH_BASE=__MATCH_BASE__; FINISH_JOB=__FINISH_JOB__
shutdown -h +$((MAX_HOURS * 60)) "skillytics pilot cost cap" || true
mkdir -p /opt/skillytics/models /opt/skillytics/code /data
command -v aws >/dev/null || snap install aws-cli --classic || (apt-get update && apt-get install -y awscli)
aws s3 cp --region $REGION s3://$BUCKET/deploy/code.tar.gz /opt/skillytics/code.tar.gz
tar -xzf /opt/skillytics/code.tar.gz -C /opt/skillytics/code
aws s3 cp --region $REGION --recursive s3://$BUCKET/deploy/models/ /opt/skillytics/models/
cd /opt/skillytics/code
# The same image everywhere (one FFmpeg, one set of libraries); without --gpus it runs on the CPU.
docker build -f deploy/gpu/Dockerfile -t skillytics-gpu product_pipeline
COMMON="--network host -v /opt/skillytics/models:/models -v /data:/data -e AWS_REGION=$REGION -e AWS_DEFAULT_REGION=$REGION --restart unless-stopped"
# Only the first machine runs the ingest: it is the single writer of each match's live state.
if [ "$MODE" = "both" ]; then
  docker run -d --name ingest $COMMON --entrypoint python skillytics-gpu -m product_pipeline.ground_ingest run \
    --queue-url "$INGEST_Q" --pipeline-queue-url "$JOBS_Q" --finish-queue-url "$FINISH_Q" \
    --region $REGION --work-root /data/ingest --join-workers 1
fi
if [ "$MODE" = "finish" ]; then
  docker run -d --name worker $COMMON --entrypoint python skillytics-gpu -m product_pipeline.job_worker \
    --queue-url "$FINISH_Q" --region $REGION --work-root /data/jobs --visibility-timeout-seconds 900
else
  docker run -d --name worker --gpus all $COMMON --entrypoint python skillytics-gpu -m product_pipeline.job_worker \
    --queue-url "$JOBS_Q" --region $REGION --work-root /data/jobs --visibility-timeout-seconds 900
fi
# Switch off (and so terminate) once this machine has nothing left to do for the match.
if aws s3 cp --region $REGION s3://$BUCKET/deploy/autostop.sh /opt/skillytics/autostop.sh; then
  chmod +x /opt/skillytics/autostop.sh
  nohup setsid /opt/skillytics/autostop.sh "$MODE" "$BUCKET" "$REGION" "$MATCH_BASE" "$FINISH_JOB" \
    > /var/log/skillytics-autostop.log 2>&1 < /dev/null &
fi
echo "skillytics pilot ready" > /var/log/skillytics-ready
