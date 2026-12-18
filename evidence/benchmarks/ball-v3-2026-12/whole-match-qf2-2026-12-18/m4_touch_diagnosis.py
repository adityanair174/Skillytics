"""Which labelled touches (QF-2 w1) does V3 miss that V2 + retry finds, and does V3 have the ball there?"""

import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, "/Users/adityanair/Dev/skillytics/.worktrees/ball-v3/product_pipeline/src")
from product_pipeline.research.build_touch_label_pack import run_alignment
from product_pipeline.research.evaluate_touch_labels import _run_team, match_in_time

PACK = Path("/Users/adityanair/Dev/skillytics/data_output/ball_events_gt/qf2_touches_v3")
W = Path("/Users/adityanair/Dev/skillytics/output/ball_v3_2026_12/whole_match")
pack = json.loads((PACK / "pack.json").read_text())
labels = json.loads((PACK / "labels.json").read_text())
runs = {}
for name in ("v2retry", "v3"):
    out = W / f"out_{name}"
    man = json.loads((out / "run_manifest.json").read_text())
    al = run_alignment(man)
    shift = int(pack["alignment"]["left_start_frame"]) - al["left_start_frame"]
    an = json.loads((out / "game_analytics.json").read_text())
    team_of = {
        int(r["global_player_id"]): r.get("team_id") for r in json.loads((out / "player_metrics.json").read_text())
    }
    w = pack["windows"][0]
    start, end = w["start_aligned"] + shift, w["end_aligned"] + shift
    gt = sorted(
        (
            dict(e, f=e["aligned_frame"] + shift)
            for e in labels["events"]
            if e["window"] == "w1" and e["kind"] == "touch"
        ),
        key=lambda e: e["f"],
    )
    rt = sorted(
        (t for t in an["touch_events"] if start <= int(t["aligned_frame_index"]) < end and not t.get("dead_ball")),
        key=lambda t: int(t["aligned_frame_index"]),
    )
    pairs = match_in_time([e["f"] for e in gt], [int(t["aligned_frame_index"]) for t in rt], 15)
    tl = json.loads((out / "ball_timeline.json").read_text())
    fused = {int(f["aligned_frame_index"]) for f in tl if f.get("ball_detected")}
    cams = {}
    for cam in ("left", "right"):
        cams[cam] = {
            int(f["frame_index"])
            for f in json.loads((out / f"ball_tracks_{cam}.json").read_text())["frames"]
            if f.get("ball_detected")
        }
    allt = {
        "dead": sum(
            1 for t in an["touch_events"] if start <= int(t["aligned_frame_index"]) < end and t.get("dead_ball")
        )
    }
    runs[name] = dict(
        gt=gt, rt=rt, pairs=dict(pairs), fused=fused, cams=cams, team_of=team_of, shift=shift, al=al, extra=allt
    )
    print(
        name,
        "shift",
        shift,
        "run touches",
        len(rt),
        "by team",
        Counter(_run_team(t, team_of) for t in rt),
        "dead-ball touches",
        allt["dead"],
    )
gt = runs["v2retry"]["gt"]
v2m, v3m = set(runs["v2retry"]["pairs"]), set(runs["v3"]["pairs"])
only2, only3 = sorted(v2m - v3m), sorted(v3m - v2m)
print("labelled", len(gt), "matched v2", len(v2m), "v3", len(v3m), "only v2", len(only2), "only v3", len(only3))
print(
    "labelled team of only-v2:",
    Counter(gt[i]["team"] for i in only2),
    " only-v3:",
    Counter(gt[i]["team"] for i in only3),
)


def cover(name, f, r=15):
    R = runs[name]
    fr = range(f - r, f + r + 1)
    return (
        sum(x in R["fused"] for x in fr),
        sum((x + R["al"]["left_start_frame"]) in R["cams"]["left"] for x in fr),
        sum((x + R["al"]["right_start_frame"]) in R["cams"]["right"] for x in fr),
    )


rows = []
for i in only2:
    f = gt[i]["f"]
    rows.append(
        (f, gt[i]["team"], round(f / 30 - runs["v2retry"]["shift"] / 30, 1), cover("v2retry", f), cover("v3", f))
    )
print("only-v2 touches: frame, team, window s, (fused, left, right) frames with ball in +-15 for V2 | V3")
for r in rows:
    print(" ", r)
lost = sum(1 for r in rows if r[4][0] < 10)
print("V3 had the fused ball on fewer than 10 of the 31 frames around", lost, "of", len(rows))
# where V3's run touches went missing: per minute counts by team
for name in ("v2retry", "v3"):
    R = runs[name]
    c = Counter(
        (int(t["aligned_frame_index"]) - R["shift"]) // 1800 for t in R["rt"] if _run_team(t, R["team_of"]) == "team_b"
    )
    print(name, "team_b run touches per window minute", [c.get(m, 0) for m in range(5)])
c = Counter((e["f"] - runs["v3"]["shift"]) // 1800 for e in gt if e["team"] == "A")
print("labelled A per minute", [c.get(m, 0) for m in range(5)])
