#!/bin/bash
# QF-2 finish, like for like: $1 = slices dir, $2 = label (base | retry). Same code (branch feature/ball-stuck-retry
# 12c17b1) and the pilot profile's finish settings; only the slices differ.
set -euo pipefail
cd /Users/adityanair/Dev/skillytics/.worktrees/stuck-retry
PY=/Users/adityanair/Dev/skillytics/.vision/bin/python
export PYTHONPATH=product_pipeline/src
$PY -m product_pipeline.gpu.match_chunks merge --chunks-dir "$1" --output-dir /Users/adityanair/Dev/skillytics/output/stuck_retry_qf2_2026_12_12/bundle_$2 > /Users/adityanair/Dev/skillytics/output/stuck_retry_qf2_2026_12_12/merge_$2.json
$PY -m product_pipeline.run_game --left-video /Users/adityanair/Dev/skillytics/output/aws_pilot/finish_qf2/inputs/left.mp4 --right-video /Users/adityanair/Dev/skillytics/output/aws_pilot/finish_qf2/inputs/right.mp4 --right-offset-frames -1 \
  --calibration-points /Users/adityanair/Dev/skillytics/output/aws_pilot/finish_qf2/inputs/calibration_points.yaml --field-spec /Users/adityanair/Dev/skillytics/output/aws_pilot/finish_qf2/inputs/field_spec.yaml --camera-intrinsics /Users/adityanair/Dev/skillytics/output/aws_pilot/finish_qf2/inputs/camera_intrinsics.json \
  --undistort-mode fisheye --fisheye-balance 0.0 --identity-mode reid --session-type match --team-seeds auto \
  --period-breaks auto --videos none --compute-profile standard \
  --reuse-detections-from /Users/adityanair/Dev/skillytics/output/stuck_retry_qf2_2026_12_12/bundle_$2 --output-dir /Users/adityanair/Dev/skillytics/output/stuck_retry_qf2_2026_12_12/out_$2
