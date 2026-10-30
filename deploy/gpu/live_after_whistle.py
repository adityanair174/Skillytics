"""How long after the final whistle live split processing delivers, by number of T4 GPUs.

Drives the real `plan_slices` (product_pipeline/gpu/live_slices.py) with 60-s segments, runs the
queued slices on N GPU workers, oldest first, and the finish once every slice is done. Assumptions,
from the QF-1 run (1080p at 30 fps on 10 T4s, product_pipeline/MATCH_CHUNKS_2026_10_13.md):

- each segment lands about 1 min after it closes (an upload faster than both cameras together);
- a 4,440-frame slice (2.5 min at 30 fps) plus its warm-ups takes 20-30 min, uniformly: QF-1's
  took 24-37 min, and the 2026-10-15 ball speed-ups make ball tracking, 80% of a slice, about a
  quarter faster. Other slices take their share per frame (ball 80%, the rest 20%);
- the finish takes about 15 min for a 60-min match (no review videos);
- the GPU workers are already running when the match starts.

The match length is drawn from 57.5-62.5 min (wider when a slice covers more than 5 min of match):
where the slice grid falls against the whistle moves the last full slice by up to a slice.

`--fps` sets the recording's frame rate: segments are 60 s of it, and LivePlan's frame counts cover
more of the match at a lower rate. `--slice-min` is still the time of 4,440 frames, at the format's
cost per frame. `--plan-in-seconds` keeps the slice, tail and tail window at their 30-fps durations
instead of their frame counts. `--warmup-cost` prices a ball warm-up frame against a slice's own
(2.2 on QF-1); 1 counts them alike, as before. The Pi's 12 MP at 15 fps, the low estimate of
product_pipeline/LIVE_12MP_COSTING_2026_10_17.md:

    .vision/bin/python deploy/gpu/live_after_whistle.py
    .vision/bin/python deploy/gpu/live_after_whistle.py --fps 15 --slice-min 26.8,37.9 --warmup-cost 2.2
"""

import argparse
import heapq
import random
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "product_pipeline" / "src"))
from product_pipeline.gpu.live_slices import LivePlan, plan_slices  # noqa: E402
from product_pipeline.gpu.match_chunks import (  # noqa: E402
    BALL_WARMUP_FRAMES,
    CHUNK_ALIGN_FRAMES,
    PLAYER_WARMUP_FRAMES,
)

QF1_FPS = 30.0
SEGMENT_S = 60
REFERENCE_SLICE_FRAMES = LivePlan().slice_frames  # the slice --slice-min is measured on (QF-1)


def share_of_reference_slice(chunk, warmup_cost=1.0):
    """A slice's work as a share of a 4,440-frame one's: ball tracking 80%, the rest 20%, per frame.

    `warmup_cost` is a ball warm-up frame's cost against one of the slice's own frames: the warm-up
    starts cold, and on QF-1 its 960 frames cost 2.2 times the later ones per frame
    (BALL_SWEEP_BUDGET_2026_10.md). 1 counts every frame alike."""
    frames = chunk.end - chunk.start
    ball = frames + warmup_cost * (chunk.start - chunk.ball_from)
    player = frames + chunk.start - chunk.player_from
    full = REFERENCE_SLICE_FRAMES
    return 0.8 * ball / (full + warmup_cost * BALL_WARMUP_FRAMES) + 0.2 * player / (full + PLAYER_WARMUP_FRAMES)


def plan_in_seconds(fps):
    """LivePlan with each length kept at its 30-fps duration, in whole chunk alignments at `fps`."""

    def frames(qf1_frames):
        aligned = round(qf1_frames / QF1_FPS * fps / CHUNK_ALIGN_FRAMES) * CHUNK_ALIGN_FRAMES
        return max(CHUNK_ALIGN_FRAMES, int(aligned))

    qf1 = LivePlan()
    return LivePlan(
        slice_frames=frames(qf1.slice_frames),
        tail_frames=frames(qf1.tail_frames),
        tail_window_frames=frames(qf1.tail_window_frames),
    )


def queued_slices(match_min, upload_min, plan, fps):
    """(minute queued, slice) as the ingest queues them, and the minute the manifest lands."""
    segment_frames = int(round(SEGMENT_S * fps))
    total = int(round(match_min * 60 * fps))
    out, index, start = [], 0, 0
    for closes in range(segment_frames, total + segment_frames, segment_frames):
        available = min(closes, total)
        for chunk, _final in plan_slices(index, start, available, None, plan):
            out.append((available / fps / 60 + upload_min, chunk))
            index, start = chunk.index + 1, chunk.end
    manifest = total / fps / 60 + upload_min
    for chunk, _final in plan_slices(index, start, total, total, plan):
        out.append((manifest, chunk))
    return out, manifest


def minutes_after_whistle(match_min, gpus, slice_min, finish_min, upload_min, rng, plan, fps, warmup_cost=1.0):
    """Minutes from the whistle to results, and the T4 minutes of work (slices and finish)."""
    slices, manifest = queued_slices(match_min, upload_min, plan, fps)
    free = [0.0] * (gpus or len(slices))
    last_done, work = manifest, finish_min
    for queued, chunk in slices:
        took = rng.uniform(*slice_min) * share_of_reference_slice(chunk, warmup_cost)
        done = max(heapq.heappop(free), queued) + took
        heapq.heappush(free, done)
        last_done, work = max(last_done, done), work + took
    return last_done + finish_min - match_min, work


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--slice-min", default="20,30", help="4,440 frames' time on a T4, low,high")
    parser.add_argument("--finish-min", type=float, default=15.0)
    parser.add_argument("--upload-min", type=float, default=1.0)
    parser.add_argument("--gpus", default="0,12,10,9,8", help="0: as many as there are slices")
    parser.add_argument("--fps", type=float, default=QF1_FPS, help="the recording's frame rate")
    parser.add_argument("--plan-in-seconds", action="store_true", help="LivePlan lengths at their 30-fps durations")
    parser.add_argument("--warmup-cost", type=float, default=1.0, help="a ball warm-up frame's cost, own frame = 1")
    parser.add_argument("--trials", type=int, default=4000)
    args = parser.parse_args()
    slice_min = tuple(float(x) for x in args.slice_min.split(","))
    plan = plan_in_seconds(args.fps) if args.plan_in_seconds else LivePlan()
    # The draw must span a whole slice of match time, so that the grid's phase is sampled evenly.
    half_span = max(2.5, plan.slice_frames / args.fps / 60 / 2)
    print(
        f"{args.fps:g} fps, slices of {plan.slice_frames} frames ({plan.slice_frames / args.fps / 60:.2f} min), "
        f"tail {plan.tail_frames} ({plan.tail_frames / args.fps:.0f} s) within the last {plan.tail_window_frames}; "
        f"4,440 frames {slice_min[0]:g}-{slice_min[1]:g} min: minutes after the final whistle, median / P95"
    )
    for gpus in (int(x) for x in args.gpus.split(",")):
        rng = random.Random(11)
        results = [
            minutes_after_whistle(
                rng.uniform(60 - half_span, 60 + half_span),
                gpus,
                slice_min,
                args.finish_min,
                args.upload_min,
                rng,
                plan,
                args.fps,
                args.warmup_cost,
            )
            for _ in range(args.trials)
        ]
        runs = sorted(after for after, _work in results)
        label = f"{gpus} T4s" if gpus else "unlimited"
        print(f"  {label:>9}: {statistics.median(runs):4.1f} / {runs[int(0.95 * len(runs))]:4.1f}")
    # The same draws for every row, so the work does not depend on the number of GPUs.
    hours = statistics.mean(work for _after, work in results) / 60
    print(f"  T4-hours of work per match (slices and finish), mean: {hours:.1f}")


if __name__ == "__main__":
    main()
