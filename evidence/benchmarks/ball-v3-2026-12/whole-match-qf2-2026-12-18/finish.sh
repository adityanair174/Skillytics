#!/bin/bash
# QF-2 finish for the V3 whole-match check, like for like: $1 = slices dir, $2 = label (v2retry | v3 | smoke).
# The same code for every label (the feature/ball-v3 worktree) and the pilot profile's finish settings, as the
# stuck-retry check's finish.sh (evidence/benchmarks/stuck-retry-qf2-whole-match-2026-12-12/); only the slices differ.
set -euo pipefail
ROOT=/Users/adityanair/Dev/skillytics
HERE=$ROOT/output/ball_v3_2026_12/whole_match
RUN=$ROOT/output/aws_pilot/finish_qf2
cd $ROOT/.worktrees/ball-v3
PY=$ROOT/.vision/bin/python
export PYTHONPATH=product_pipeline/src DYLD_LIBRARY_PATH=/opt/homebrew/opt/expat/lib
[ -e "$HERE/bundle_$2" ] && { echo "$HERE/bundle_$2 exists: pick a new label" >&2; exit 1; }
$PY -m product_pipeline.gpu.match_chunks merge --chunks-dir "$1" --output-dir $HERE/bundle_$2 > $HERE/merge_$2.json
$PY -m product_pipeline.run_game --left-video $RUN/inputs/left.mp4 --right-video $RUN/inputs/right.mp4 --right-offset-frames -1 \
  --calibration-points $RUN/inputs/calibration_points.yaml --field-spec $RUN/inputs/field_spec.yaml --camera-intrinsics $RUN/inputs/camera_intrinsics.json \
  --undistort-mode fisheye --fisheye-balance 0.0 --identity-mode reid --session-type match --team-seeds auto \
  --period-breaks auto --videos none --compute-profile standard \
  --reuse-detections-from $HERE/bundle_$2 --output-dir $HERE/out_$2
$PY -m product_pipeline.research.evaluate_touch_labels --pack-dir $ROOT/data_output/ball_events_gt/qf2_touches_v3 \
  --run-dir $HERE/out_$2 --out-json $HERE/touch_score_$2.json > /dev/null
echo "finished $2"
