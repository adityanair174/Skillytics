from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Optional

from product_pipeline.detect_track import VideoDetectorTracker


def cache_player_detection_candidates(
    *,
    video_path: Path,
    camera_id: str,
    out_json: Path,
    model_name: str = "rfdetr-large",
    detection_threshold: float = 0.35,
    class_filter: List[str] | None = None,
    detection_mode: str = "model",
) -> dict:
    detector = VideoDetectorTracker(
        model_name=model_name,
        detection_threshold=float(detection_threshold),
        class_filter=class_filter or ["person"],
        tracker_activation_threshold=0.5,
        tracker_high_conf_threshold=0.5,
        tracker_lost_buffer=90,
        detection_mode=detection_mode,
    )
    payload = detector.process_video_candidates(video_path, camera_id)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Cache raw player detector candidate boxes for retracking.")
    parser.add_argument("--video", type=Path, required=True, help="Input camera video.")
    parser.add_argument("--camera-id", required=True, choices=["left", "right", "cam0", "cam1"])
    parser.add_argument("--out-json", type=Path, required=True, help="Output candidate detection JSON.")
    parser.add_argument("--model-name", default="rfdetr-large")
    parser.add_argument("--detection-threshold", type=float, default=0.35)
    parser.add_argument("--class-filter", default="person", help="Comma-separated class names.")
    parser.add_argument("--detection-mode", choices=["model", "mock"], default="model")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    class_filter = [part.strip() for part in str(args.class_filter).split(",") if part.strip()]
    payload = cache_player_detection_candidates(
        video_path=args.video,
        camera_id=args.camera_id,
        out_json=args.out_json,
        model_name=args.model_name,
        detection_threshold=float(args.detection_threshold),
        class_filter=class_filter,
        detection_mode=args.detection_mode,
    )
    detection_count = sum(len(frame.get("detections", [])) for frame in payload.get("frames", []))
    print("== Cache Player Detection Candidates ==")
    print(f"video={args.video}")
    print(f"out={args.out_json}")
    print(f"frames={len(payload.get('frames', []))} detections={detection_count}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
