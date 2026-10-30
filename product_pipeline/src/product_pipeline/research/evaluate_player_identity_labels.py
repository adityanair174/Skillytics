"""Score a run's whole-match player identity against labels from ``serve_player_identity_labeler``.

Each labelled crop is one sighting of a real player at a sampled frame, so shares of crops are shares of the
player's visible match time. For the pack's own run the crops carry the run's global ids; for another run over the
same videos (e.g. a new identity mode via ``run_game --reuse-detections-from``) each crop is matched to that
run's person box at the same frame by IoU.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from product_pipeline.research.build_player_identity_label_pack import (
    DETECTIONS_FILES,
    _load_json,
    person_boxes_at,
)
from product_pipeline.research.serve_player_identity_labeler import SPECIAL_LABELS, validate_labels

PURE_SHARE = 0.9


def iou(a: Sequence[float], b: Sequence[float]) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def match_crops_to_run(
    crops: Sequence[Dict[str, Any]],
    boxes_by_side: Dict[str, Dict[int, List[Dict[str, Any]]]],
    iou_min: float,
) -> Dict[str, Optional[int]]:
    """Greedy one-to-one IoU match per (camera, frame); unmatched crops get no id."""
    out: Dict[str, Optional[int]] = {}
    by_frame: Dict[Tuple[str, int], List[Dict[str, Any]]] = defaultdict(list)
    for crop in crops:
        by_frame[(crop["side"], int(crop["frame_index"]))].append(crop)
    for (side, frame_index), frame_crops in by_frame.items():
        boxes = boxes_by_side.get(side, {}).get(frame_index, [])
        pairs = sorted(
            (
                (iou(crop["bbox_xyxy"], box["bbox_xyxy"]), ci, bi)
                for ci, crop in enumerate(frame_crops)
                for bi, box in enumerate(boxes)
            ),
            reverse=True,
        )
        used_c: set[int] = set()
        used_b: set[int] = set()
        for overlap, ci, bi in pairs:
            if overlap < iou_min:
                break
            if ci in used_c or bi in used_b:
                continue
            used_c.add(ci)
            used_b.add(bi)
            out[frame_crops[ci]["crop_id"]] = boxes[bi]["global_player_id"]
        for ci, crop in enumerate(frame_crops):
            out.setdefault(crop["crop_id"], None)
    return out


def run_ids_for_crops(pack: Dict[str, Any], run_dir: Optional[Path], iou_min: float) -> Dict[str, Optional[int]]:
    if run_dir is None or run_dir.resolve() == Path(pack["run_dir"]).resolve():
        return {c["crop_id"]: c["global_player_id"] for c in pack["crops"]}
    frames: Dict[str, List[int]] = defaultdict(list)
    for crop in pack["crops"]:
        frames[crop["side"]].append(int(crop["frame_index"]))
    boxes_by_side = {}
    for side, indices in frames.items():
        payload = _load_json(run_dir / DETECTIONS_FILES[side])
        boxes_by_side[side] = person_boxes_at(payload, indices)
        del payload
    return match_crops_to_run(pack["crops"], boxes_by_side, iou_min)


def _metrics_ids(run_dir: Path) -> set[int]:
    path = run_dir / "player_metrics.json"
    if not path.exists():
        return set()
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = payload.get("players", []) if isinstance(payload, dict) else payload
    return {int(r["global_player_id"]) for r in rows if isinstance(r, dict) and r.get("global_player_id") is not None}


def score_identity(
    pack: Dict[str, Any],
    labels: Dict[str, Any],
    run_ids: Dict[str, Optional[int]],
    metrics_ids: set[int],
    *,
    min_crops: int = 3,
) -> Dict[str, Any]:
    names = {p["id"]: p for p in labels.get("roster", [])}
    crop_labels: Dict[str, str] = labels.get("crops", {})
    player_rows = [(cid, lab, run_ids.get(cid)) for cid, lab in crop_labels.items() if lab not in SPECIAL_LABELS]
    special_by_id: Dict[Optional[int], Counter] = defaultdict(Counter)
    for cid, lab in crop_labels.items():
        if lab in SPECIAL_LABELS:
            special_by_id[run_ids.get(cid)][lab] += 1

    persons = sorted({lab for _, lab, _ in player_rows})
    ids = sorted({gid for _, _, gid in player_rows if gid is not None})
    counts = np.zeros((len(persons), len(ids)), dtype=np.int64)
    p_index = {p: i for i, p in enumerate(persons)}
    g_index = {g: j for j, g in enumerate(ids)}
    no_id = Counter()
    for _, lab, gid in player_rows:
        if gid is None:
            no_id[lab] += 1
        else:
            counts[p_index[lab], g_index[gid]] += 1

    matched = 0
    assignment: Dict[str, Optional[int]] = {p: None for p in persons}
    if counts.size:
        rows, cols = linear_sum_assignment(-counts)
        for r, c in zip(rows, cols):
            if counts[r, c] > 0:
                matched += int(counts[r, c])
                assignment[persons[r]] = ids[c]
    n = len(player_rows)

    per_person = []
    for p in persons:
        row = counts[p_index[p]]
        total = int(row.sum()) + no_id[p]
        order = np.argsort(-row)
        main = ids[order[0]] if row.size and row[order[0]] > 0 else None
        main_n = int(row[order[0]]) if main is not None else 0
        cumulative, needed = 0, 0
        for j in order:
            if cumulative >= 0.9 * total or row[j] == 0:
                break
            cumulative += int(row[j])
            needed += 1
        col = counts[:, g_index[main]] if main is not None else np.zeros(0)
        per_person.append(
            {
                "player": p,
                "name": names.get(p, {}).get("name", p),
                "team": names.get(p, {}).get("team", ""),
                "crops": total,
                "crops_without_id": no_id[p],
                "ids": int((row > 0).sum()),
                "ids_for_90pct": needed if cumulative >= 0.9 * total else None,
                "main_id": main,
                "main_id_share": round(main_n / total, 4) if total else 0.0,
                "main_id_purity": round(main_n / int(col.sum()), 4) if main is not None and col.sum() else None,
                "assigned_id": assignment[p],
                "top_ids": [[ids[j], int(row[j])] for j in order[:5] if row[j] > 0],
            }
        )
    per_person.sort(key=lambda r: -r["crops"])

    per_id = []
    for gid in ids:
        col = counts[:, g_index[gid]]
        players = int(col.sum())
        dominant = persons[int(np.argmax(col))] if players else None
        specials = special_by_id.get(gid, Counter())
        per_id.append(
            {
                "global_player_id": gid,
                "in_player_metrics": gid in metrics_ids,
                "player_crops": players,
                "non_player_crops": dict(specials),
                "players": {persons[i]: int(col[i]) for i in np.argsort(-col) if col[i] > 0},
                "dominant_player": dominant,
                "dominant_share": round(int(col.max()) / players, 4) if players else None,
            }
        )
    for gid, specials in special_by_id.items():
        if gid is not None and gid not in g_index:
            per_id.append(
                {
                    "global_player_id": gid,
                    "in_player_metrics": gid in metrics_ids,
                    "player_crops": 0,
                    "non_player_crops": dict(specials),
                    "players": {},
                    "dominant_player": None,
                    "dominant_share": None,
                }
            )
    per_id.sort(key=lambda r: -(r["player_crops"] + sum(r["non_player_crops"].values())))

    stat_rows = [r for r in per_id if r["in_player_metrics"]]
    judged = [r for r in stat_rows if r["player_crops"] + sum(r["non_player_crops"].values()) >= min_crops]
    pure = [r for r in judged if r["player_crops"] and (r["dominant_share"] or 0) >= PURE_SHARE]
    mostly_not_player = [r for r in judged if sum(r["non_player_crops"].values()) > r["player_crops"]]
    rows_per_player = Counter(r["dominant_player"] for r in pure)

    summary = {
        "labelled_crops": len(crop_labels),
        "pack_crops": len(pack["crops"]),
        "player_crops": n,
        "non_player_crops": dict(Counter(lab for lab in crop_labels.values() if lab in SPECIAL_LABELS)),
        "players": len(persons),
        "identity_accuracy": round(matched / n, 4) if n else None,
        "player_crops_without_id": int(sum(no_id.values())),
        "mean_main_id_share": round(float(np.mean([r["main_id_share"] for r in per_person])), 4)
        if per_person
        else None,
        "mean_ids_per_player": round(float(np.mean([r["ids"] for r in per_person])), 2) if per_person else None,
        "stat_rows_seen": len(stat_rows),
        "stat_rows_judged": len(judged),
        "stat_rows_one_player": len(pure),
        "stat_rows_mostly_not_players": len(mostly_not_player),
        "players_with_one_clean_stat_row": sum(1 for p in persons if rows_per_player.get(p) == 1),
        "notes": [
            "identity_accuracy: share of player sightings under the one id matched to that player (IDF1 on crops).",
            "Only detected players are sampled; missed detections are not counted here.",
            f"A stat row is 'one player' when >= {PURE_SHARE:.0%} of its player sightings are the same player.",
        ],
    }
    return {"summary": summary, "players": per_person, "ids": per_id}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Score whole-match player identity against labels.")
    parser.add_argument("--pack-dir", type=Path, required=True)
    parser.add_argument("--labels-json", type=Path, default=None, help="Defaults to <pack-dir>/labels.json.")
    parser.add_argument("--run-dir", type=Path, default=None, help="Run to score. Defaults to the pack's run.")
    parser.add_argument("--iou-min", type=float, default=0.5, help="Box match for a run other than the pack's.")
    parser.add_argument("--min-crops", type=int, default=3, help="Crops needed to judge a stat row.")
    parser.add_argument("--out-json", type=Path, default=None)
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    pack = _load_json(args.pack_dir / "pack.json")
    labels_path = args.labels_json or (args.pack_dir / "labels.json")
    labels = validate_labels(_load_json(labels_path), {c["crop_id"] for c in pack["crops"]})
    run_dir = args.run_dir or Path(pack["run_dir"])
    run_ids = run_ids_for_crops(pack, args.run_dir, float(args.iou_min))
    report = score_identity(pack, labels, run_ids, _metrics_ids(run_dir), min_crops=int(args.min_crops))
    report["run_dir"] = str(run_dir)
    report["labels_json"] = str(labels_path)
    out = args.out_json or (args.pack_dir / f"identity_report_{run_dir.name}.json")
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    s = report["summary"]
    print("== Player Identity Report ==")
    print(f"run={run_dir}")
    print(f"labelled={s['labelled_crops']}/{s['pack_crops']} player_crops={s['player_crops']} players={s['players']}")
    print(
        f"identity_accuracy={s['identity_accuracy']} mean_main_id_share={s['mean_main_id_share']} "
        f"mean_ids_per_player={s['mean_ids_per_player']}"
    )
    print(
        f"stat rows: judged={s['stat_rows_judged']} one_player={s['stat_rows_one_player']} "
        f"mostly_not_players={s['stat_rows_mostly_not_players']} "
        f"players_with_one_clean_row={s['players_with_one_clean_stat_row']}"
    )
    print(f"report={out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
