#!/bin/zsh
# Candidate on paired_benchmark_v2 with the confirm guard: the production config, each clip handed the static spots
# the global-tile survey learned over the 960 source frames before it (../pb_v2_seeds_global/<clip>.json), provisional
# over the clip's first 120 frames (watched; released if their sightings wander past 6 px, confirmed if not).
# The baseline is the run of record, copied (baseline/PROVENANCE.md). Usage: run_candidate.sh <clip>...
# Re-run with no clip at the end to score all ten (nothing is tracked again).
cd /Users/adityanair/Dev/skillytics/.claude/worktrees/wonderful-archimedes-1dc3fb
R=/Users/adityanair/Dev/skillytics/output/ball_warmup_spots_2026_10
CONFIG=product_pipeline/configs/ball_track_v2.hybrid_moderate.finer_tiling_4x8.exit_gate.static_spots.field_of_play.json
export DYLD_LIBRARY_PATH=/opt/homebrew/opt/expat/lib PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONPATH=product_pipeline/src
caffeinate -i /Users/adityanair/Dev/skillytics/.vision/bin/python -m product_pipeline.research.ab_ball_track_v2_paired_benchmark \
  --baseline-config $CONFIG --candidate-config $CONFIG \
  --weights /Users/adityanair/Dev/skillytics/models/ball-rfdetr-base-phase2i.pth \
  --field-of-play-masks /Users/adityanair/Dev/skillytics/data_output/ball_track_v2_runs/field_of_play_masks_2026_10_12 \
  --candidate-static-spots $R/pb_v2_seeds_global --candidate-confirm-frames 120 \
  --output-root $R/pb_v2_ab_confirm ${@/#/--clip=}
