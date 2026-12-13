"""Cache ball tracker V3's Stage 1 candidates for a clip (ball_v3/candidates.py), so the solver can be built
and tuned without running the detector again.

    python -m product_pipeline.research.ball_v3_candidates --input-video clip.mp4 --clip-id qf1_cam0 \
        --weights models/ball-rfdetr-base-phase2i.pth --proposer models/ball-proposer-v2.pt \
        --config-json product_pipeline/configs/<production ball config>.json \
        [--field-of-play-mask mask.npz] --out out/qf1_cam0.candidates.json.gz

The detector is built as `research/run_ball_track_v2` builds it (same weights, model, profile), so the
candidates are what V2's searches would see in the same crops.
"""

from __future__ import annotations

import argparse
import gzip
import json
import time
from pathlib import Path
from typing import List, Optional

import cv2

from ..ball_track_manager_v2 import RFDETRRoiBallDetector
from ..ball_tracking import load_ball_track_config
from ..ball_v3.candidates import CANDIDATES_VERSION, CandidateGenerator, CandidateSettings, settings_json
from ..compute_profile import STANDARD, resolve_compute_profile
from ..field_of_play import load_field_of_play_mask


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input-video", type=Path, required=True)
    p.add_argument("--clip-id", required=True)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--model-name", default="rfdetr-base")
    p.add_argument("--proposer", type=Path, default=None, help="motion proposer weights; none = sweeps only")
    p.add_argument("--config-json", type=Path, required=True, help="V2 ball config: tile geometry and size gates")
    p.add_argument("--field-of-play-mask", type=Path, default=None)
    p.add_argument("--compute-profile", default=STANDARD.name if hasattr(STANDARD, "name") else "standard")
    p.add_argument("--start-frame", type=int, default=0)
    p.add_argument("--max-frames", type=int, default=None)
    p.add_argument("--out", type=Path, required=True)
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    config = load_ball_track_config(args.config_json)
    profile = resolve_compute_profile(args.compute_profile)
    cap = cv2.VideoCapture(str(args.input_video))
    if not cap.isOpened():
        raise SystemExit(f"cannot open {args.input_video}")
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    detector = RFDETRRoiBallDetector(
        model_name=args.model_name,
        pretrain_weights=str(args.weights),
        gpu_inference=profile.gpu_inference,
        half_precision=profile.half_precision,
        batch_size=profile.ball_tile_batch,
        engine=profile.ball_engine,
    )
    proposer = None
    if args.proposer is not None:
        import torch

        from ..ball_proposer import BallProposer

        device = "cuda" if profile.gpu_inference else ("mps" if torch.backends.mps.is_available() else "cpu")
        proposer = BallProposer(args.proposer, width, height, device=device, half_precision=profile.half_precision)
    mask = load_field_of_play_mask(args.field_of_play_mask) if args.field_of_play_mask else None
    settings = CandidateSettings()
    gen = CandidateGenerator(detector, config, width, height, proposer=proposer, field_of_play=mask, settings=settings)
    if args.start_frame:
        cap.set(cv2.CAP_PROP_POS_FRAMES, args.start_frame)
    end = total if args.max_frames is None else min(total, args.start_frame + args.max_frames)
    frames, crops_by_kind, started = [], {}, time.time()
    for index in range(args.start_frame, end):
        ok, frame = cap.read()
        if not ok:
            break
        fc = gen.step(frame, index)
        frames.append(fc.to_json())
        for crop in fc.crops:
            crops_by_kind[crop[5]] = crops_by_kind.get(crop[5], 0) + 1
        if (index - args.start_frame) % 100 == 0:
            print(f"{args.clip_id} frame {index}/{end} {time.time() - started:.0f}s", flush=True)
    record = {
        "version": CANDIDATES_VERSION,
        "clip_id": args.clip_id,
        "video": str(args.input_video),
        "fps": fps,
        "width": width,
        "height": height,
        "weights": str(args.weights),
        "proposer": str(args.proposer) if args.proposer else None,
        "config_json": str(args.config_json),
        "field_of_play_mask": str(args.field_of_play_mask) if args.field_of_play_mask else None,
        "settings": settings_json(settings),
        "crops_by_kind": crops_by_kind,
        "wall_s": round(time.time() - started, 1),
        "frames": frames,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.out, "wt", encoding="utf-8") as f:
        json.dump(record, f)
    n = max(1, len(frames))
    print(
        f"{args.clip_id}: {len(frames)} frames, {sum(crops_by_kind.values()) / n:.1f} crops/frame {crops_by_kind}, "
        f"{sum(len(fr['c']) for fr in frames) / n:.2f} candidates/frame, {record['wall_s']}s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
