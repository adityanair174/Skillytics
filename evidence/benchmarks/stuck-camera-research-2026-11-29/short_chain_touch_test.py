"""Does dropping short ball chains hurt touches? Re-fuse the QF-1/QF-2 window results (today's settings and the
still-lock fix) with an extra per-camera filter after the product post-filter, redo the touch stage, and score the
five labelled windows. Research only: nothing in the product changes. Bundles are written to a scratch folder and
removed after scoring (about 23 s a match and variant).

    PYTHONPATH=product_pipeline/src .vision/bin/python \
      evidence/benchmarks/stuck-camera-research-2026-11-29/short_chain_touch_test.py <scratch dir> \
      output/ball_events_evidence_2026_11_29/short_chain_touch_test.json
"""

import json
import math
import pickle
import shutil
import sys
import time
from pathlib import Path

from product_pipeline.research import refuse_ball
from product_pipeline.research.still_lock_decision import MATCHES, WINDOW_STARTS, kept_in_windows
from product_pipeline.research.touch_harness import build_run_cache, headline, production_touches, score_windows
from product_pipeline.touch_detection import load_touch_model

REPO = Path("/Users/adityanair/Dev/skillytics")
RESULTS = REPO / "data_output/ball_track_v2_gt/still_lock_test_colab/results_split_2026_11_28/combined"
CACHES = REPO / "output/ball_events_evidence_2026_11_28/harness_cache"
WORK = Path(sys.argv[1])
OUT = Path(sys.argv[2])
GAP, SPEED = 5, 60.0
product_filter = refuse_ball.filter_product_ball_tracks


def centre(row):
    c = row.get("raw_center_px") or row.get("center_px")
    return (float(c[0]), float(c[1])) if c else None


def with_short_chains_dropped(n_min):
    def run(track, *args, **kwargs):
        filtered, report = product_filter(track, *args, **kwargs)
        rows = [
            (int(f.get("frame_index", i)), i)
            for i, f in enumerate(filtered["frames"])
            if f.get("ball_detected") and centre(f)
        ]
        rows.sort()
        chains, cur, prev = [], [], None
        for frame, i in rows:
            c = centre(filtered["frames"][i])
            if prev is not None and (frame - prev[0] > GAP or math.dist(c, prev[1]) > SPEED * (frame - prev[0])):
                chains.append(cur)
                cur = []
            cur.append(i)
            prev = (frame, c)
        if cur:
            chains.append(cur)
        dropped = 0
        for chain in chains:
            if len(chain) < n_min:
                for i in chain:
                    row = filtered["frames"][i]
                    row["ball_detected_before_post_filter"] = True
                    row["post_filter_original_source"] = row.get("source")
                    row["post_filter_rejection_reason"] = "short_chain"
                    row["ball_detected"] = False
                    row["source"] = "rejected_short_chain"
                    dropped += 1
        report = dict(report)
        report["short_chain"] = {"min_frames": n_min, "chains": len(chains), "dropped_frames": dropped}
        return filtered, report

    return run


def main():
    model = load_touch_model()
    out = json.loads(OUT.read_text()) if OUT.exists() else {}
    for n_min in (0, 5, 10, 15):
        for folder in ("base", "split"):
            key = f"{folder}_n{n_min}"
            if key in out:
                continue
            refuse_ball.filter_product_ball_tracks = with_short_chains_dropped(n_min) if n_min else product_filter
            entry = {"windows": {}, "kept": {}, "bundle": {}}
            for match, (run, packs) in MATCHES.items():
                t0 = time.time()
                bundle = WORK / f"{match}_{key}"
                if bundle.exists():
                    shutil.rmtree(bundle)
                info = refuse_ball.write_bundle(REPO / run, bundle, RESULTS / folder, match)
                cache = build_run_cache(bundle, model)
                labels = [pickle.load((CACHES / f"labels_{(REPO / run).name}_{p}.pkl").open("rb")) for p in packs]
                scratch = WORK / f"scratch_{match}_{key}"
                for name, score in score_windows(cache, labels, production_touches(cache, model), scratch).items():
                    entry["windows"][name] = headline(score)
                windows = {name: (s, s + 9000) for s, name in WINDOW_STARTS.items() if name.startswith(match)}
                for camera in ("left", "right"):
                    for name, count in kept_in_windows(bundle, camera, windows).items():
                        entry["kept"][f"{name}:{camera}"] = count
                timeline = json.loads((bundle / "ball_timeline.json").read_text())
                for s, name in WINDOW_STARTS.items():
                    if name.startswith(match):
                        entry["bundle"][f"{name}:fused_ball_frames"] = sum(
                            1
                            for f in timeline
                            if f.get("ball_detected") and s <= int(f["aligned_frame_index"]) < s + 9000
                        )
                manifest = json.loads((bundle / "run_manifest.json").read_text())
                entry["bundle"][f"{match}:short_chain"] = {
                    cam: rep.get("short_chain")
                    for cam, rep in manifest["ball_tracking"]["post_filter"]["cameras"].items()
                }
                entry["bundle"][match] = info
                shutil.rmtree(bundle)
                shutil.rmtree(scratch, ignore_errors=True)
                print(key, match, f"{time.time() - t0:.0f}s", info, flush=True)
            out[key] = entry
            OUT.write_text(json.dumps(out, indent=1))
    print("done")


if __name__ == "__main__":
    main()
