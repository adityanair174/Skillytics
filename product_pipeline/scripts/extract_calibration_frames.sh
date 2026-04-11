#!/usr/bin/env bash
set -euo pipefail

LEFT_VIDEO=""
RIGHT_VIDEO=""
FRAME_INDEX="0"
OUT_DIR=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --left-video)
      LEFT_VIDEO="${2:-}"
      shift 2
      ;;
    --right-video)
      RIGHT_VIDEO="${2:-}"
      shift 2
      ;;
    --frame-index)
      FRAME_INDEX="${2:-0}"
      shift 2
      ;;
    --out-dir)
      OUT_DIR="${2:-}"
      shift 2
      ;;
    *)
      echo "Unknown argument: $1"
      exit 1
      ;;
  esac
done

if [[ -z "$LEFT_VIDEO" || -z "$RIGHT_VIDEO" || -z "$OUT_DIR" ]]; then
  echo "Usage:"
  echo "  $0 --left-video /abs/path/left.mp4 --right-video /abs/path/right.mp4 --frame-index 300 --out-dir /abs/path/out"
  exit 1
fi

if ! [[ "$FRAME_INDEX" =~ ^[0-9]+$ ]]; then
  echo "--frame-index must be a non-negative integer"
  exit 1
fi

mkdir -p "$OUT_DIR"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PRODUCT_PIPELINE_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
WORKSPACE_ROOT="$(cd "$PRODUCT_PIPELINE_ROOT/.." && pwd)"

PYTHON_BIN="${PYTHON_BIN:-}"
if [[ -z "$PYTHON_BIN" ]]; then
  if [[ -n "${VIRTUAL_ENV:-}" && -x "${VIRTUAL_ENV}/bin/python" ]]; then
    PYTHON_BIN="${VIRTUAL_ENV}/bin/python"
  elif [[ -x "$WORKSPACE_ROOT/.vision/bin/python" ]]; then
    PYTHON_BIN="$WORKSPACE_ROOT/.vision/bin/python"
  else
    PYTHON_BIN="$(command -v python3)"
  fi
fi

"$PYTHON_BIN" - "$LEFT_VIDEO" "$RIGHT_VIDEO" "$FRAME_INDEX" "$OUT_DIR" <<'PY'
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2


def extract(video_path: Path, frame_index: int, out_path: Path) -> dict:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        raise RuntimeError(f"Failed to read frame {frame_index} from {video_path}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(out_path), frame):
        raise RuntimeError(f"Failed to write image: {out_path}")
    return {
        "video_path": str(video_path),
        "frame_index": int(frame_index),
        "width_px": int(frame.shape[1]),
        "height_px": int(frame.shape[0]),
        "image_path": str(out_path),
    }


left_video = Path(sys.argv[1]).expanduser().resolve()
right_video = Path(sys.argv[2]).expanduser().resolve()
frame_index = int(sys.argv[3])
out_dir = Path(sys.argv[4]).expanduser().resolve()

left_png = out_dir / f"left_frame_{frame_index:06d}.png"
right_png = out_dir / f"right_frame_{frame_index:06d}.png"

left_meta = extract(left_video, frame_index, left_png)
right_meta = extract(right_video, frame_index, right_png)

manifest = {
    "left_camera": left_meta,
    "right_camera": right_meta,
}
(out_dir / "calibration_frames_manifest.json").write_text(
    json.dumps(manifest, indent=2),
    encoding="utf-8",
)
print(json.dumps(manifest, indent=2))
PY
