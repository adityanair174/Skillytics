"""How long after the final whistle live split processing delivers, by number of T4 GPUs.

Drives the real `plan_slices` (product_pipeline/gpu/live_slices.py) with 60-s segments, runs the
queued slices on N GPU workers, oldest first, and the finish once every slice is done. Assumptions,
from the QF-1 run (1080p at 30 fps on 10 T4s, product_pipeline/MATCH_CHUNKS_2026_10_13.md):

- each segment lands about 1 min after it closes (an upload faster than both cameras together);
- a full slice (2.5 min plus its warm-ups) takes 20-30 min, uniformly: QF-1's took 24-37 min, and
  the 2026-10-15 ball speed-ups make ball tracking, 80% of a slice, about a quarter faster. Shorter
  slices take their share per frame (ball 80%, the rest 20%);
- the finish takes about 15 min for a 60-min match (no review videos);
- the GPU workers are already running when the match starts.

The match length is drawn from 57.5-62.5 min: where the slice grid falls against the whistle moves
the last full slice by up to 2.5 min.

    .vision/bin/python deploy/gpu/live_after_whistle.py
"""

import argparse
import heapq
import random
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "product_pipeline" / "src"))
from product_pipeline.gpu.live_slices import LivePlan, plan_slices  # noqa: E402
from product_pipeline.gpu.match_chunks import BALL_WARMUP_FRAMES, PLAYER_WARMUP_FRAMES  # noqa: E402

FPS = 30.0
SEGMENT_FRAMES = 1800  # 60 s


def share_of_full_slice(chunk, plan):
    """A slice's work as a share of a full one's: ball tracking 80%, the rest 20%, per frame."""
    frames = chunk.end - chunk.start
    ball = frames + chunk.start - chunk.ball_from
    player = frames + chunk.start - chunk.player_from
    full = plan.slice_frames
    return 0.8 * ball / (full + BALL_WARMUP_FRAMES) + 0.2 * player / (full + PLAYER_WARMUP_FRAMES)


def queued_slices(match_min, upload_min, plan):
    """(minute queued, slice) as the ingest queues them, and the minute the manifest lands."""
    total = int(round(match_min * 60 * FPS))
    out, index, start = [], 0, 0
    for closes in range(SEGMENT_FRAMES, total + SEGMENT_FRAMES, SEGMENT_FRAMES):
        available = min(closes, total)
        for chunk, _final in plan_slices(index, start, available, None, plan):
            out.append((available / FPS / 60 + upload_min, chunk))
            index, start = chunk.index + 1, chunk.end
    manifest = total / FPS / 60 + upload_min
    for chunk, _final in plan_slices(index, start, total, total, plan):
        out.append((manifest, chunk))
    return out, manifest


def minutes_after_whistle(match_min, gpus, slice_min, finish_min, upload_min, rng, plan):
    slices, manifest = queued_slices(match_min, upload_min, plan)
    free = [0.0] * (gpus or len(slices))
    last_done = manifest
    for queued, chunk in slices:
        done = max(heapq.heappop(free), queued) + rng.uniform(*slice_min) * share_of_full_slice(chunk, plan)
        heapq.heappush(free, done)
        last_done = max(last_done, done)
    return last_done + finish_min - match_min


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--slice-min", default="20,30", help="a full slice's time on a T4, low,high")
    parser.add_argument("--finish-min", type=float, default=15.0)
    parser.add_argument("--upload-min", type=float, default=1.0)
    parser.add_argument("--gpus", default="0,12,10,9,8", help="0: as many as there are slices")
    parser.add_argument("--trials", type=int, default=4000)
    args = parser.parse_args()
    slice_min = tuple(float(x) for x in args.slice_min.split(","))
    plan = LivePlan()
    print(f"full slice {slice_min[0]:g}-{slice_min[1]:g} min: minutes after the final whistle, median / P95")
    for gpus in (int(x) for x in args.gpus.split(",")):
        rng = random.Random(11)
        runs = sorted(
            minutes_after_whistle(rng.uniform(57.5, 62.5), gpus, slice_min, args.finish_min, args.upload_min, rng, plan)
            for _ in range(args.trials)
        )
        label = f"{gpus} T4s" if gpus else "unlimited"
        print(f"  {label:>9}: {statistics.median(runs):4.1f} / {runs[int(0.95 * len(runs))]:4.1f}")


if __name__ == "__main__":
    main()
