"""Time the ball detector's calls and the proposer network on this GPU (R6 of the ball V3 pre-registration).

The cost method (``ball_proposer_cost``, ``ball_sweep_budget.T4_CALL_MS``) prices every detector call at the T4
time of the trace that runs it, but its table has measured traces of 1, 8, 16, 24 and 32 images only. With the
proposer on, the GPU profile also builds 2- and 4-image traces (``PROPOSER_SMALL_TILE_BATCHES``), and most of V3's
calls hold 1-6 crops. This times calls of 1 to 32 crops exactly as V3 makes them (``detect_batch`` of the detector
``make_ball_detector`` builds for V3, wall time around the whole call, as V2's ``--log-sweeps`` records it) on real
frames of one clip, and the proposer per frame (`BallProposer`, its input built on the GPU, and the
pre-2026-12-13 CPU path `BallProposerReference`, with a check that both give the same heatmaps). ``ball_v3_window_decision`` prices both trackers with it.

    PYTHONPATH=product_pipeline/src python -m product_pipeline.research.ball_v3_t4_timing \\
      --weights ball-rfdetr-base-phase2i.pth --proposer ball-proposer-v2.pt --clip clips/qf2_w1_right.mp4 \\
      --out t4_timing.json
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

SIZES = (1, 2, 3, 4, 5, 6, 7, 8, 16, 24, 32)
# V3's crops on the benchmark (candidates_v1, qf1_cam0): proposal and sweep crops about 267 px at 2.0x, carry
# crops about 270 px at 2.6x. The model resizes every crop to its own input size, so the side matters little.
CROP_PX = 267
UPSCALE = 2.0


def crop_boxes(rng: np.random.Generator, n: int, width: int, height: int, side: int = CROP_PX) -> List[np.ndarray]:
    xs = rng.integers(0, max(1, width - side), size=n)
    ys = rng.integers(0, max(1, height - side), size=n)
    return [np.array([x, y, x + side, y + side], dtype=np.float32) for x, y in zip(xs, ys)]


def summarise(samples_ms: Sequence[float]) -> Dict[str, float]:
    ordered = sorted(samples_ms)
    return {
        "median_ms": round(statistics.median(ordered), 2),
        "mean_ms": round(statistics.fmean(ordered), 2),
        "p10_ms": round(ordered[len(ordered) // 10], 2),
        "p90_ms": round(ordered[(9 * len(ordered)) // 10], 2),
        "reps": len(ordered),
    }


def read_frames(clip: Path, count: int, skip: int = 300) -> List[np.ndarray]:
    import cv2

    cap = cv2.VideoCapture(str(clip))
    cap.set(cv2.CAP_PROP_POS_FRAMES, skip)
    frames = []
    while len(frames) < count:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    if not frames:
        raise RuntimeError(f"no frames read from {clip}")
    return frames


def time_detector(
    detector: Any, frames: Sequence[np.ndarray], sizes: Sequence[int], reps: int, warmup: int, threshold: float
) -> Dict[str, Dict[str, float]]:
    height, width = frames[0].shape[:2]
    rng = np.random.default_rng(12)
    out: Dict[str, Dict[str, float]] = {}
    for n in sizes:
        samples = []
        count = max(10, reps if n <= 8 else reps // 2)
        for i in range(warmup + count):
            frame = frames[i % len(frames)]
            boxes = crop_boxes(rng, n, width, height)
            started = time.perf_counter()
            detector.detect_batch(frame, boxes, UPSCALE, threshold)
            if i >= warmup:
                samples.append((time.perf_counter() - started) * 1000.0)
        out[str(n)] = summarise(samples)
        print(f"{n:>2} crops: {out[str(n)]['median_ms']:.1f} ms median", flush=True)
    return out


def time_proposer(proposer: Any, frames: Sequence[np.ndarray], warmup: int, top_k: int) -> Dict[str, float]:
    samples = []
    for i, frame in enumerate(frames):
        started = time.perf_counter()
        proposer.push(frame, i)
        proposer.propose(top_k=top_k, min_score=0.0)
        if i >= warmup:
            samples.append((time.perf_counter() - started) * 1000.0)
    return summarise(samples)


def proposer_breakdown(proposer: Any, frames: Sequence[np.ndarray], warmup: int, top_k: int) -> Dict[str, Any]:
    """Median ms a frame of each step of the proposer, the device synchronised around each: push (resize and
    upload), the input stack, the network, and the rest (heatmap download and peak finding)."""
    import torch

    from ..ball_proposer import STRIDE, peaks

    cuda = str(getattr(proposer, "device", "")).startswith("cuda")

    def sync() -> None:
        if cuda:
            torch.cuda.synchronize()

    parts: Dict[str, List[float]] = {"push": [], "stack": [], "network": [], "download_and_peaks": []}
    for i, frame in enumerate(frames):
        sync()
        t0 = time.perf_counter()
        proposer.push(frame, i)
        sync()
        t1 = time.perf_counter()
        if len(proposer._frames) < 2 * proposer.frame_step + 1:
            continue
        x = proposer.current_input()
        sync()
        t2 = time.perf_counter()
        with torch.no_grad():
            out = torch.sigmoid(proposer.net(x).float())
        sync()
        t3 = time.perf_counter()
        peaks(out[0, 0].cpu().numpy(), top_k, 0.0, proposer.min_separation_px * proposer.scale / STRIDE)
        t4 = time.perf_counter()
        if i >= warmup:
            for name, a, b in (
                ("push", t0, t1),
                ("stack", t1, t2),
                ("network", t2, t3),
                ("download_and_peaks", t3, t4),
            ):
                parts[name].append((b - a) * 1000.0)
    return {name: summarise(samples) for name, samples in parts.items()}


def proposer_identity(new: Any, reference: Any, frames: Sequence[np.ndarray], top_k: int) -> Dict[str, Any]:
    """The proposer (input built on the GPU) against the pre-2026-12-13 CPU path on the same frames: how many
    frames give the network the same input bit for bit, the largest heatmap difference and how many frames
    give the same proposals."""
    import torch

    worst, same, same_input, compared = 0.0, 0, 0, 0
    for i, frame in enumerate(frames):
        new.push(frame, i)
        reference.push(frame, i)
        a, b = new.propose(top_k=top_k, min_score=0.0), reference.propose(top_k=top_k, min_score=0.0)
        if a is None or b is None:
            continue
        worst = max(worst, float(np.max(np.abs(new.heatmap() - reference.heatmap()))))
        same += int(a == b)
        same_input += int(torch.equal(new.current_input(), reference.current_input()))
        compared += 1
    return {"frames": compared, "max_abs_heatmap_diff": worst, "same_proposals": same, "same_input": same_input}


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--proposer", type=Path, required=True)
    p.add_argument("--clip", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--compute-profile", default="gpu")
    p.add_argument("--reps", type=int, default=80)
    p.add_argument("--warmup", type=int, default=8)
    p.add_argument("--frames", type=int, default=240)
    p.add_argument("--sizes", default=",".join(str(s) for s in SIZES))
    args = p.parse_args(argv)

    import torch

    from ..ball_proposer import BallProposer, BallProposerReference
    from ..ball_tracking import load_ball_track_config, make_ball_detector
    from ..compute_profile import resolve_compute_profile

    profile = resolve_compute_profile(args.compute_profile)
    config = load_ball_track_config()
    detector = make_ball_detector("rfdetr-base", args.weights, profile, proposer_enabled=True)
    frames = read_frames(args.clip, args.frames)
    height, width = frames[0].shape[:2]
    sizes = [int(s) for s in args.sizes.split(",") if s]
    detect = time_detector(detector, frames, sizes, args.reps, args.warmup, float(config.raw_threshold))
    device = "cuda" if profile.gpu_inference else ("mps" if torch.backends.mps.is_available() else "cpu")
    proposers = {}
    for name, cls in (("proposer_per_frame", BallProposer), ("proposer_reference_per_frame", BallProposerReference)):
        proposer = cls(args.proposer, width, height, device=device, half_precision=profile.half_precision)
        proposers[name] = time_proposer(proposer, frames, warmup=min(30, len(frames) // 4), top_k=18)
        print(f"{name}: {proposers[name]['median_ms']:.1f} ms a frame median", flush=True)
    breakdown = proposer_breakdown(
        BallProposer(args.proposer, width, height, device=device, half_precision=profile.half_precision),
        frames,
        warmup=min(30, len(frames) // 4),
        top_k=18,
    )
    print("proposer breakdown:", {k: round(v["median_ms"], 2) for k, v in breakdown.items()}, flush=True)
    identity = proposer_identity(
        BallProposer(args.proposer, width, height, device=device, half_precision=profile.half_precision),
        BallProposerReference(args.proposer, width, height, device=device, half_precision=profile.half_precision),
        frames[:60],
        top_k=18,
    )
    print(f"proposer identity: {identity}", flush=True)
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"
    record = {
        "gpu": gpu,
        "compute_profile": args.compute_profile,
        "clip": str(args.clip),
        "crop_px": CROP_PX,
        "upscale": UPSCALE,
        "detect_batch": detect,
        **proposers,
        "proposer_breakdown": breakdown,
        "proposer_identity": identity,
        "traces": sorted(getattr(detector, "_tile_models", {}) or {}),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(record, indent=1), encoding="utf-8")
    print(f"wrote {args.out} ({gpu})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
