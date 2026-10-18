#!/bin/zsh
# Mac runs for the confirm guard (BALL_WARMUP_SPOTS_2026_10.md, "The confirm guard"). Usage:
#   confirm_guard.sh qf1|anchor <camera> <out-dir> [ball_sweep_budget track args]
# From the worktree holding the confirm-guard commits (wonderful-archimedes-1dc3fb); production ball config.
cd /Users/adityanair/Dev/skillytics/.claude/worktrees/wonderful-archimedes-1dc3fb
R=/Users/adityanair/Dev/skillytics/output/ball_warmup_spots_2026_10
GAME=$1; CAMERA=$2; OUT=$3; shift 3
if [ $GAME = qf1 ]; then
  Q="$HOME/Desktop/Footy-videos-Adi/Game Data/Pro Kick - Tournament/QF-1"
  CAL=(--left-video "$Q/cam0_2025-07-05_16-52-17.mp4" --right-video "$Q/cam1_2025-07-05_16-52-17.mp4"
       --calibration-points $R/calibration_qf_era_camera_model.yaml --camera-intrinsics $R/camera_intrinsics_qf_era.json)
else  # anchor_jan19's source: Jan-19 Game-1
  G="$HOME/Desktop/Footy-videos-Adi/Game Data/Tournament-ProKick-26th Jan-2026-1/Game-1"
  CAL=(--left-video "$G/cam0_2026-01-19_18-59-13.mp4" --right-video "$G/cam1_2026-01-19_18-59-13.mp4"
       --calibration-points product_pipeline/calibration/calibration_game4_pose_recovered.yaml
       --camera-intrinsics product_pipeline/calibration/camera_intrinsics_fisheye_checkerboard_runtime.json)
fi
CAL+=(--field-spec product_pipeline/calibration/field_37_25x27_75.yaml --undistort-mode fisheye --fisheye-balance 0.0)
DYLD_LIBRARY_PATH=/opt/homebrew/opt/expat/lib PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONPATH=product_pipeline/src \
caffeinate -i /Users/adityanair/Dev/skillytics/.vision/bin/python -m product_pipeline.research.ball_sweep_budget track \
  --camera $CAMERA "${CAL[@]}" --weights /Users/adityanair/Dev/skillytics/models/ball-rfdetr-base-phase2i.pth "$@" --output-dir $OUT
