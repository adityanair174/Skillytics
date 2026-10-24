"""Stitched ball outputs and ball time of two chunked QF-1 runs (match_chunks merge bundles + chunk metas)."""
import json, math, sys
from pathlib import Path

base, cand = Path(sys.argv[1]), Path(sys.argv[2])
HEAD = 960  # frames after each boundary where a warm-up can still show


def load(run):
    metas = sorted((json.loads(p.read_text()) for p in run.glob("chunks/chunk_*/chunk.json")), key=lambda m: m["chunk"]["index"])
    bundle = {c: json.loads((run / "bundle" / f"ball_tracks_{c}_raw.json").read_text()) for c in ("left", "right")}
    report = json.loads((run / "bundle" / "match_chunks.json").read_text())
    return metas, bundle, report


mb, bb, rb = load(base)
mc, bc, rc = load(cand)
starts = [m["chunk"]["start"] for m in mb][1:]
out = {"boundaries": starts, "per_camera": {}, "ball_time_s": {}, "chunks": []}
for name, metas in (("baseline", mb), ("candidate", mc)):
    out["ball_time_s"][name] = {
        "sum_over_chunks": round(sum(m["timings_s"]["ball_tracking"] for m in metas), 1),
        "per_chunk": [round(m["timings_s"]["ball_tracking"], 1) for m in metas],
    }
for cam in ("left", "right"):
    fa = {f["frame_index"]: f for f in bb[cam]["frames"]}
    fb = {f["frame_index"]: f for f in bc[cam]["frames"]}
    assert fa.keys() == fb.keys()
    head = {k for k in fa if any(s <= k < s + HEAD for s in starts)}
    rows = {}
    for part, keys in (("all", set(fa)), ("chunk_heads", head), ("rest", set(fa) - head)):
        sa = {k for k in keys if fa[k].get("ball_detected")}
        sb = {k for k in keys if fb[k].get("ball_detected")}
        both = sa & sb
        apart = sorted(k for k in both if math.dist(fa[k]["center_px"], fb[k]["center_px"]) > 2.0)
        rows[part] = {
            "frames": len(keys), "shown_baseline": len(sa), "shown_candidate": len(sb),
            "same_place": len(both) - len(apart), "apart": len(apart),
            "only_baseline": len(sa - sb), "only_candidate": len(sb - sa),
            "dropped_static_baseline": sum(1 for k in keys if "dropped_on_static_spot_px" in fa[k]),
            "dropped_static_candidate": sum(1 for k in keys if "dropped_on_static_spot_px" in fb[k]),
        }
    diff = sorted(k for k in fa if bool(fa[k].get("ball_detected")) != bool(fb[k].get("ball_detected"))
                  or (fa[k].get("ball_detected") and math.dist(fa[k]["center_px"], fb[k]["center_px"]) > 2.0))
    runs, prev = [], None
    for k in diff:
        if prev is not None and k == prev + 1:
            runs[-1][1] = k
        else:
            runs.append([k, k])
        prev = k
    rows["differing_stretches"] = [{"from": a, "to": b, "frames": b - a + 1,
                                     "baseline": [fa[k].get("center_px") for k in (a,)][0],
                                     "candidate": [fb[k].get("center_px") for k in (a,)][0]} for a, b in runs]
    rows["static_spots_baseline"] = [(round(s["x_px"]), round(s["y_px"]), s["first_frame"], s["last_frame"], s["chunk"], s.get("seeded", False)) for s in bb[cam]["static_spots"]]
    rows["static_spots_candidate"] = [(round(s["x_px"]), round(s["y_px"]), s["first_frame"], s["last_frame"], s["chunk"]) for s in bc[cam]["static_spots"]]
    out["per_camera"][cam] = rows
for a, b in zip(mb, mc):
    out["chunks"].append({"chunk": a["chunk"], "ball_from": [a["ball_from"], b["ball_from"]], "warm_up": b["ball"].get("warm_up"),
                          "ball_s": [round(a["timings_s"]["ball_tracking"], 1), round(b["timings_s"]["ball_tracking"], 1)]})
print(json.dumps(out, indent=1))
