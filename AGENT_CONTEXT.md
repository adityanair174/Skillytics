# Skillytics Agent Context

Skillytics is a football analytics product for amateur 5/6/7-a-side players.

The current technical pipeline is:

capture → sync → undistort → stitch/align → detect → track → calibrate → project to minimap → smooth → calculate metrics → generate player-facing output.

The current goal is to build a reliable pilot, not a perfect professional analytics system.

## Current priorities

1. Stabilize camera calibration and minimap projection.
2. Improve player tracking reliability.
3. Improve ball tracking continuity.
4. Generate usable heatmaps, distance, and speed metrics.
5. Keep processing time practical for post-match delivery.

## Known stack

- Python
- OpenCV
- Picamera2
- Raspberry Pi 5
- IMX708 / Arducam cameras
- YOLOX
- RF-DETR experiments
- ByteTrack / OC-SORT
- Roboflow
- COCO annotations
- Homography-based minimap projection

## Rules for agents

- Do not delete data, videos, annotations, model weights, or experiment outputs.
- Do not rewrite working scripts without approval.
- Prefer adding debug scripts and experiment folders.
- Always document what was run and what changed.
- Visual CV outputs should include debug images/videos whenever possible.