#!/bin/bash
# Runs once on the GPU machine at boot: fetch code and models, build the image, start the ingest and
# one GPU worker. The machine switches itself off after MAX_HOURS (and is then terminated).
set -euxo pipefail
exec > >(tee -a /var/log/skillytics-boot.log) 2>&1
BUCKET=__BUCKET__; REGION=__REGION__; INGEST_Q=__INGEST_Q__; JOBS_Q=__JOBS_Q__; MAX_HOURS=__MAX_HOURS__; MODE=__MODE__
shutdown -h +$((MAX_HOURS * 60)) "skillytics pilot cost cap" || true
mkdir -p /opt/skillytics/models /opt/skillytics/code /data
command -v aws >/dev/null || snap install aws-cli --classic || (apt-get update && apt-get install -y awscli)
aws s3 cp --region $REGION s3://$BUCKET/deploy/code.tar.gz /opt/skillytics/code.tar.gz
tar -xzf /opt/skillytics/code.tar.gz -C /opt/skillytics/code
aws s3 cp --region $REGION --recursive s3://$BUCKET/deploy/models/ /opt/skillytics/models/
cd /opt/skillytics/code
docker build -f deploy/gpu/Dockerfile -t skillytics-gpu product_pipeline
COMMON="--network host -v /opt/skillytics/models:/models -v /data:/data -e AWS_REGION=$REGION -e AWS_DEFAULT_REGION=$REGION --restart unless-stopped"
# Only the first machine runs the ingest: it is the single writer of each match's live state.
if [ "$MODE" = "both" ]; then
  docker run -d --name ingest $COMMON --entrypoint python skillytics-gpu -m product_pipeline.ground_ingest run \
    --queue-url "$INGEST_Q" --pipeline-queue-url "$JOBS_Q" --region $REGION --work-root /data/ingest --join-workers 1
fi
docker run -d --name worker --gpus all $COMMON --entrypoint python skillytics-gpu -m product_pipeline.job_worker \
  --queue-url "$JOBS_Q" --region $REGION --work-root /data/jobs --visibility-timeout-seconds 900
# Switch off (and so terminate) once the match's finish job ends or it stalls.
if aws s3 cp --region $REGION s3://$BUCKET/deploy/autostop.sh /opt/skillytics/autostop.sh; then
  chmod +x /opt/skillytics/autostop.sh
  nohup setsid /opt/skillytics/autostop.sh > /var/log/skillytics-autostop.log 2>&1 < /dev/null &
fi
echo "skillytics pilot ready" > /var/log/skillytics-ready
