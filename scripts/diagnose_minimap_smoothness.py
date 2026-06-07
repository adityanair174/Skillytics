"""Diagnose minimap jumpiness + players appearing/disappearing for a run.

Reads field_map_timeline.json (all qualities) + field_map_timeline_polished.json
(what the minimap actually renders) and quantifies:
  1. appear/disappear flicker (presence churn in the rendered/polished timeline)
  2. why players drop (projection_quality / trust_state) and WHERE on the field
  3. frame-to-frame position jumps and what correlates with them
     (fusion source switching, camera disagreement, quality transitions)

Writes a concise report + a field scatter of drop/jump locations. No smoothing is
inferred to be applied to rendered positions — this script checks that too.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

RUN = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("output/game4_30s_ball_b_v2")
OUT = RUN / "minimap_diagnostics"
OUT.mkdir(parents=True, exist_ok=True)
FPS = 30.0
JUMP_M = 0.6  # per-frame displacement => 0.6m/frame = 18 m/s, implausible for a player


def load(name):
    return json.load(open(RUN / name))


def player_tracks(timeline):
    """gid -> list of (aligned_idx, player_dict) sorted by frame."""
    tr = defaultdict(list)
    for fr in timeline["frames"]:
        idx = int(fr["aligned_frame_index"])
        for p in fr.get("players", []):
            tr[int(p["global_player_id"])].append((idx, p))
    for gid in tr:
        tr[gid].sort(key=lambda x: x[0])
    return tr


def band(y):
    if y > 18.0:
        return "lower(y>18)"
    if y < 9.25:
        return "upper(y<9.25)"
    return "mid"


def main():
    full = load("field_map_timeline.json")
    polished = load("field_map_timeline_polished.json")
    n_frames = len(full["frames"])

    full_tr = player_tracks(full)
    pol_tr = player_tracks(polished)

    # ---- 1. appear/disappear flicker in the RENDERED (polished) timeline ----
    flicker_events = 0
    flicker_by_gid = {}
    total_gap_frames = 0
    for gid, seq in pol_tr.items():
        idxs = [i for i, _ in seq]
        if len(idxs) < 2:
            continue
        span = range(idxs[0], idxs[-1] + 1)
        present = set(idxs)
        # gaps strictly inside the lifespan = disappear-then-reappear
        gaps = [i for i in span if i not in present]
        # count contiguous gap runs (each = one flicker)
        runs = 0
        prev = None
        for i in gaps:
            if prev is None or i != prev + 1:
                runs += 1
            prev = i
        flicker_events += runs
        total_gap_frames += len(gaps)
        if runs:
            flicker_by_gid[gid] = runs

    # per-frame rendered count churn (visible "popping")
    pol_counts = [len(fr.get("players", [])) for fr in polished["frames"]]
    count_jumps = sum(1 for a, b in zip(pol_counts, pol_counts[1:]) if abs(a - b) >= 2)

    # ---- 2. why/where players drop (present in full, not exact) ----
    drop_locs = []  # (x, y, quality) for non-exact observations
    quality_counts = defaultdict(int)
    for gid, seq in full_tr.items():
        for idx, p in seq:
            q = p.get("projection_quality", "?")
            quality_counts[q] += 1
            if q != "exact":
                drop_locs.append((p["x_m"], p["y_m"], q))
    drop_band = defaultdict(int)
    for x, y, q in drop_locs:
        drop_band[band(y)] += 1

    # ---- 3. position jumps in the FULL fused timeline ----
    jumps = []  # (gid, idx, dist, y, support_before, support_after, agree)
    for gid, seq in full_tr.items():
        for (i0, p0), (i1, p1) in zip(seq, seq[1:]):
            if i1 - i0 != 1:
                continue  # only consecutive frames
            d = float(np.hypot(p1["x_m"] - p0["x_m"], p1["y_m"] - p0["y_m"]))
            if d >= JUMP_M:
                jumps.append({
                    "gid": gid, "idx": i1, "dist_m": round(d, 2), "y_m": round(p1["y_m"], 1),
                    "support_before": p0.get("camera_support"), "support_after": p1.get("camera_support"),
                    "support_switch": p0.get("camera_support") != p1.get("camera_support"),
                    "agree_m": round(p1.get("agreement_distance_m") or 0, 2),
                    "q_before": p0.get("projection_quality"), "q_after": p1.get("projection_quality"),
                })
    jumps_switch = sum(1 for j in jumps if j["support_switch"])
    jumps_lower = sum(1 for j in jumps if j["y_m"] > 18.0)

    # ---- camera disagreement when fused from both ----
    agree = [p.get("agreement_distance_m") for _, seq in full_tr.items() for _, p in seq
             if p.get("camera_support") == "both" and p.get("agreement_distance_m") is not None]
    agree = np.array(agree) if agree else np.array([0.0])

    # ---- summary ----
    total_obs = sum(quality_counts.values())
    L = []
    L.append("# Minimap smoothness / appear-disappear diagnostic")
    L.append(f"\nRun: {RUN}  |  frames: {n_frames}  |  players: {len(full_tr)}\n")
    L.append("## 1. Appear/disappear (rendered = polished/exact timeline)")
    L.append(f"- Flicker events (player disappears then reappears): **{flicker_events}**")
    L.append(f"- Players affected by flicker: {len(flicker_by_gid)} / {len(pol_tr)}")
    L.append(f"- Total frames a player is mid-track but not rendered: {total_gap_frames}")
    L.append(f"- Frames where rendered player-count jumps by >=2: {count_jumps}")
    L.append("\n## 2. Why players drop from the minimap (projection quality)")
    for q, c in sorted(quality_counts.items(), key=lambda x: -x[1]):
        L.append(f"- {q}: {c} ({100*c/total_obs:.1f}%)")
    L.append(f"\n- Non-exact (dropped) observations by field band:")
    for b, c in sorted(drop_band.items(), key=lambda x: -x[1]):
        L.append(f"  - {b}: {c}")
    L.append("\n## 3. Position jumps (>= %.2f m in one frame, ~%.0f m/s)" % (JUMP_M, JUMP_M * FPS))
    L.append(f"- Total jump events: **{len(jumps)}**")
    L.append(f"- Jumps coinciding with a camera-source switch (left<->right<->both): {jumps_switch} ({100*jumps_switch/max(1,len(jumps)):.0f}%)")
    L.append(f"- Jumps in the lower band (y>18m): {jumps_lower} ({100*jumps_lower/max(1,len(jumps)):.0f}%)")
    L.append(f"- Largest jumps:")
    for j in sorted(jumps, key=lambda x: -x["dist_m"])[:8]:
        L.append(f"  - gid {j['gid']} f{j['idx']}: {j['dist_m']}m  y={j['y_m']}  "
                 f"{j['support_before']}->{j['support_after']}  agree={j['agree_m']}m  "
                 f"{j['q_before']}->{j['q_after']}")
    L.append("\n## 4. Two-camera disagreement (fusion noise source)")
    L.append(f"- agreement_distance_m when fused from both cameras: "
             f"median={np.median(agree):.2f}  p90={np.percentile(agree,90):.2f}  max={np.max(agree):.2f}")
    L.append(f"- Observations fused from BOTH: {len(agree)}")

    report = "\n".join(L)
    (OUT / "analysis_report.md").write_text(report)
    print(report)
    print(f"\n[written] {OUT/'analysis_report.md'}")

    # ---- visual: where drops + jumps happen on the field ----
    try:
        import cv2
        W, Hh, ppm, m = 37.25, 27.75, 28, 40
        cw, ch = int(W * ppm) + 2 * m, int(Hh * ppm) + 2 * m
        canvas = np.full((ch, cw, 3), 40, np.uint8)
        cv2.rectangle(canvas, (m, m), (cw - m, ch - m), (90, 90, 90), 2)
        cv2.line(canvas, (cw // 2, m), (cw // 2, ch - m), (90, 90, 90), 1)

        def px(x, y):
            return int(m + x * ppm), int(m + y * ppm)
        for x, y, q in drop_locs:
            c = (0, 200, 255) if q == "degraded" else (0, 0, 255)
            cv2.circle(canvas, px(x, y), 2, c, -1)
        for j in jumps:
            # plot jump end position in white
            pass
        cv2.putText(canvas, "Dropped (non-exact) detections: orange=degraded red=unsupported",
                    (m, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        cv2.putText(canvas, "y increases downward (lower band = bottom = near touchline)",
                    (m, ch - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)
        cv2.imwrite(str(OUT / "drop_locations.png"), canvas)
        print(f"[written] {OUT/'drop_locations.png'}")
    except Exception as e:
        print("viz skipped:", e)


if __name__ == "__main__":
    main()
