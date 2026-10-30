#!/usr/bin/env bash
# Step 3: send the spool match to S3 with the rig's own uplink (segments as they would arrive from
# the Pi, the manifest last). Each segment starts live processing in the cloud.
set -euo pipefail
source "$(dirname "$0")/env.sh"
SKILLYTICS_BUCKET="$BUCKET" SKILLYTICS_GROUND_ID="$GROUND_ID" SKILLYTICS_SPOOL="$PILOT/spool" \
  PYTHONPATH="$REPO/deploy/ground" "${PYTHON:-/Users/adityanair/Dev/skillytics/.vision/bin/python}" -m skillytics_ground.uplink once
