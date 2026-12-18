"""Ball V3 round 3: the eligible 45-s starts per game, by round 2's rule (PREREGISTRATION.md, "Round 2") plus round
3's addition: at least 30 s from every round-2 span. Prints every used span and every eligible start on the 15-s grid.

    python3 evidence/benchmarks/ball-v3-2026-12/round3_spans.py

Used spans are in source-video frames (30 fps). Sources: the proposer's training data (dataset_spec_v2.json: mined
human labels, pseudo-labelled clips and QF-1 slices), the old benchmark (paired_benchmark_v2; the Pro Kick Game1
start found by frame matching: 2251), the tuning clips, the touch windows (data_output/ball_events_gt/*/pack.json),
the stuck windows with their warm-up (still_lock_test_colab and ball_v3_test_colab/extra plan.json), and round 2's
clips including the replaced night_13m30.
"""

import json
from pathlib import Path

FPS, CLIP, MARGIN, GRID = 30, 1350, 900, 450
DATA = Path("/Users/adityanair/Dev/skillytics")
SPEC = DATA / ".worktrees/ball-v3/evidence/benchmarks/ball-proposer-2026-11/dataset_spec_v2.json"
LABELS = DATA / "data_output/ball_track_v2_gt/ball_detector_diverse_mining_v1/ball_labels.json"

GAMES = {  # game: (frames, mined-label clip prefix or None)
    "jan19_g1": (48987, None),
    "jan19_g2": (47435, None),
    "prokick_game1": (34252, None),
    "qf1": (43969, None),
    "night": (88377, "night_game"),
    "prokick_game2": (32552, "pro_kick_tournament_game2"),  # the alternative for QF-1's slot
}
USED = {
    "jan19_g1": [("old benchmark anchor_jan19 105-150 s", 3150, 4500)],
    "jan19_g2": [("old benchmark jan19_g2", 1050, 2400), ("proposer pseudo-labels 420-510 s", 12600, 15300)],
    "prokick_game1": [("old benchmark prokick_game1", 2251, 3601)],
    "qf1": [
        ("old benchmark qf1", 2251, 3600),
        ("touch + stuck window w1 (warm-up from 3600)", 3600, 14400),
        ("touch + stuck window w2 (warm-up from 27000)", 27000, 37800),
        ("round 2 qf1_13m", 23400, 24750),
    ],
    "prokick_game2": [("round 2 prokick_game2", 18000, 19350)],
    "night": [
        ("old benchmark night", 16200, 17550),
        ("round 2 night_13m30 (replaced)", 24300, 25650),
        ("round 2 night_16m45", 30150, 31500),
    ],
}


def proposer_spans():
    spec = json.loads(SPEC.read_text())
    out = {"qf1": []}
    for s in spec["sources"]:
        if s["kind"] == "pseudo" and "QF-1" in s["video"] and "left" in s["ball_json"]:
            track = json.loads(Path(s["ball_json"]).read_text())
            last = max(int(fr["frame_index"]) for fr in track["frames"])
            out["qf1"].append((f"proposer QF-1 {s['ball_json'].split('/')[-2]}", int(s["first_frame"]), last + 1))
    labels = json.loads(LABELS.read_text())["labels"]
    for game, (_n, prefix) in GAMES.items():
        if prefix:
            out.setdefault(game, [])
            for v in labels.values():
                if v["clip_id"].startswith(prefix):
                    f = int(v["frame_index"])
                    out[game].append((f"proposer mined label {v['clip_id'][-4:]}", f, f + 1))
    return out


def main() -> None:
    prop = proposer_spans()
    result = {}
    for game, (n, _p) in GAMES.items():
        spans = sorted(USED[game] + prop.get(game, []), key=lambda s: s[1])
        ok = [
            s
            for s in range(0, n - CLIP + 1, GRID)
            if all(s + CLIP <= a - MARGIN or s >= b + MARGIN for _w, a, b in spans)
        ]
        late = [s for s in ok if s >= 600 * FPS]
        result[game] = {"eligible_from_10min": late, "eligible_before_10min": [s for s in ok if s < 600 * FPS]}
        print(f"== {game} ({n} frames, {n / FPS / 60:.1f} min)")
        for w, a, b in spans:
            print(f"   used {a / FPS / 60:5.1f}-{b / FPS / 60:5.1f} min  {w}")
        mmss = lambda f: f"{f // FPS // 60}:{f // FPS % 60:02d}"  # noqa: E731
        print("   eligible at/after 10:00:", [mmss(s) for s in late] or "none")
        print("   eligible before 10:00:", [mmss(s) for s in result[game]["eligible_before_10min"]] or "none")
    print(json.dumps({g: {k: v[:3] for k, v in r.items()} for g, r in result.items()}))


if __name__ == "__main__":
    main()
