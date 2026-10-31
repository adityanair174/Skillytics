"""Build the phase2j RF-DETR ball dataset: phase2i's dataset plus the crowded-moment boxes.

phase2i (``ball_detector_diverse_v3_phase2i``) is copied unchanged. Each ball boxed in the crowded pack
(``build_crowded_ball_pack`` + ``serve_ball_hard_mining_labeler``) becomes one 960x960 crop of its frame, the
dataset convention, placed at random (seeded) with the ball at least ``margin`` px inside.

Resting objects. The ball tracker's static-object filter lists, per camera, spots where a ball-like detection sat
still for a long time (``static_spots`` in ``ball_tracks_<side>.json``): spare balls by the fence, but also junk.
A visible ball left unannotated would teach the detector to ignore balls, and annotated junk would teach false
balls, so a crop is placed where no spot active at that frame falls inside it. When no such placement exists, the
spots inside the crop are inpainted out (OpenCV Telea) and listed in the build summary. A spot within
``target_guard`` px of the labelled ball is the ball itself at rest and is left alone.

About 15% of the crowded crops go to ``valid``, split by gap (frames of one clip within 120 frames of each other
stay together), so checkpoint selection sees crowded balls without near-duplicates across the split. No-ball frames
are not exported (as in phase2i, negatives come from reviewed false positives only).

    python -m product_pipeline.research.build_ball_phase2j_dataset \\
        --pack-dir data_output/ball_track_v2_gt/ball_crowded_mining_v1 \\
        --base-dir data_output/ball_track_v2_gt/ball_detector_diverse_v3_phase2i \\
        --out-dir data_output/ball_track_v2_gt/ball_detector_diverse_v4_phase2j \\
        --run qf1=output/aws_pilot/qf1_heldout_validated --run qf2=output/aws_pilot/qf2_auto_teams
"""

from __future__ import annotations

import argparse
import json
import math
import random
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

CROP = 960
BALL_CATEGORY_ID = 1  # phase2i's COCO: id 0 is Roboflow's parent class, id 1 is "ball"


def _load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def choose_crop(
    box: Sequence[float],
    spots: Sequence[Tuple[float, float]],
    size: Tuple[int, int],
    rng: random.Random,
    margin: int = 40,
    spot_pad: int = 15,
    target_guard: float = 30.0,
    step: int = 4,
) -> Tuple[int, int, List[Tuple[float, float]]]:
    """(x0, y0, spots to inpaint): a random crop holding the box ``margin`` px inside, avoiding resting spots
    when it can; otherwise any such crop, with the spots that fall inside it returned for inpainting."""
    width, height = size
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    others = [(sx, sy) for sx, sy in spots if math.hypot(sx - cx, sy - cy) > target_guard]
    xs = list(range(max(0, int(math.ceil(x2)) + margin - CROP), min(int(x1) - margin, width - CROP) + 1, step))
    ys = list(range(max(0, int(math.ceil(y2)) + margin - CROP), min(int(y1) - margin, height - CROP) + 1, step))
    if not xs or not ys:  # the ball is too near the frame edge for the margin: clamp
        xs = [min(max(0, int(cx) - CROP // 2), width - CROP)]
        ys = [min(max(0, int(cy) - CROP // 2), height - CROP)]

    def inside(x0: int, y0: int) -> List[Tuple[float, float]]:
        return [
            (sx, sy)
            for sx, sy in others
            if x0 - spot_pad <= sx <= x0 + CROP + spot_pad and y0 - spot_pad <= sy <= y0 + CROP + spot_pad
        ]

    clean = [(x, y) for x in xs for y in ys if not inside(x, y)]
    if clean:
        x0, y0 = rng.choice(clean)
        return x0, y0, []
    x0, y0 = rng.choice(xs), rng.choice(ys)
    return x0, y0, inside(x0, y0)


def inpaint_spots(crop: np.ndarray, spots: Sequence[Tuple[float, float]], radius: int = 14) -> np.ndarray:
    """Fill each spot (crop coordinates) from its surroundings."""
    if not spots:
        return crop
    mask = np.zeros(crop.shape[:2], np.uint8)
    for sx, sy in spots:
        cv2.circle(mask, (int(round(sx)), int(round(sy))), radius, 255, -1)
    return cv2.inpaint(crop, mask, 5, cv2.INPAINT_TELEA)


def gap_groups(rows: Sequence[Tuple[str, int]], within: int = 120) -> Dict[Tuple[str, int], int]:
    """Group (clip, frame) rows: one clip's frames within ``within`` of the previous one share a group."""
    groups: Dict[Tuple[str, int], int] = {}
    group = -1
    last: Optional[Tuple[str, int]] = None
    for clip, frame in sorted(rows):
        if last is None or clip != last[0] or frame - last[1] > within:
            group += 1
        groups[(clip, frame)] = group
        last = (clip, frame)
    return groups


def build_phase2j(
    pack_dir: Path,
    base_dir: Path,
    out_dir: Path,
    runs: Dict[str, Path],
    repo_root: Path,
    valid_fraction: float = 0.15,
    seed: int = 20261101,
) -> Dict[str, Any]:
    if out_dir.exists():
        raise FileExistsError(f"{out_dir} exists; build phase2j somewhere new")
    shutil.copytree(base_dir, out_dir)
    labels = _load_json(pack_dir / "ball_labels.json")["labels"]
    boxed = sorted(
        (v for v in labels.values() if v.get("status") == "labeled" and v.get("bbox_xyxy")),
        key=lambda v: (v["clip_id"], int(v["frame_index"])),
    )
    spots: Dict[str, List[Dict[str, Any]]] = {}
    for name, run_dir in runs.items():
        for side in ("left", "right"):
            spots[f"{name}_{side}"] = _load_json(run_dir / f"ball_tracks_{side}.json").get("static_spots", [])
    groups = gap_groups([(v["clip_id"], int(v["frame_index"])) for v in boxed])
    rng = random.Random(seed)
    group_ids = sorted(set(groups.values()))
    valid_groups = set(rng.sample(group_ids, max(1, round(valid_fraction * len(group_ids)))))
    coco = {split: _load_json(out_dir / split / "_annotations.coco.json") for split in ("train", "valid")}
    next_image = {s: max((i["id"] for i in c["images"]), default=-1) + 1 for s, c in coco.items()}
    next_ann = {s: max((a["id"] for a in c["annotations"]), default=-1) + 1 for s, c in coco.items()}
    counters = {"train": 0, "valid": 0, "inpainted_crops": 0, "inpainted_spots": 0}
    inpainted: List[Dict[str, Any]] = []
    for v in boxed:
        clip, frame_index = v["clip_id"], int(v["frame_index"])
        image = cv2.imread(str(repo_root / v["image_path"]))
        if image is None:
            raise FileNotFoundError(v["image_path"])
        height, width = image.shape[:2]
        active = [
            (float(s["x_px"]), float(s["y_px"]))
            for s in spots.get(clip, [])
            if int(s["first_frame"]) <= frame_index <= int(s["last_frame"])
        ]
        x0, y0, fill = choose_crop(v["bbox_xyxy"], active, (width, height), rng)
        crop = image[y0 : y0 + CROP, x0 : x0 + CROP].copy()
        if fill:
            crop = inpaint_spots(crop, [(sx - x0, sy - y0) for sx, sy in fill])
            counters["inpainted_crops"] += 1
            counters["inpainted_spots"] += len(fill)
            inpainted.append({"clip_id": clip, "frame_index": frame_index, "spots_px": [list(s) for s in fill]})
        split = "valid" if groups[(clip, frame_index)] in valid_groups else "train"
        name = f"crowded_{clip}_f{frame_index:07d}.jpg"
        cv2.imwrite(str(out_dir / split / name), crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
        bx1, by1, bx2, by2 = v["bbox_xyxy"]
        bbox = [round(bx1 - x0, 1), round(by1 - y0, 1), round(bx2 - bx1, 1), round(by2 - by1, 1)]
        image_id = next_image[split]
        coco[split]["images"].append(
            {
                "id": image_id,
                "license": 1,
                "file_name": name,
                "height": CROP,
                "width": CROP,
                "date_captured": "",
                "extra": {"source": "phase2j_crowded", "clip_id": clip, "frame_index": frame_index},
            }
        )
        coco[split]["annotations"].append(
            {
                "id": next_ann[split],
                "image_id": image_id,
                "category_id": BALL_CATEGORY_ID,
                "bbox": bbox,
                "area": round(bbox[2] * bbox[3], 1),
                "segmentation": [],
                "iscrowd": 0,
            }
        )
        next_image[split] += 1
        next_ann[split] += 1
        counters[split] += 1
    for split, payload in coco.items():
        (out_dir / split / "_annotations.coco.json").write_text(json.dumps(payload), encoding="utf-8")
    summary = {
        "base": str(base_dir),
        "pack": str(pack_dir),
        "seed": seed,
        "crowded_boxes": len(boxed),
        "crowded_crops": counters,
        "valid_gap_groups": f"{len(valid_groups)} of {len(group_ids)}",
        "inpainted": inpainted,
        "totals": {
            split: {"images": len(c["images"]), "annotations": len(c["annotations"])} for split, c in coco.items()
        },
    }
    (out_dir / "phase2j_build_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return summary


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Build the phase2j ball dataset (phase2i + crowded boxes).")
    parser.add_argument("--pack-dir", type=Path, required=True)
    parser.add_argument("--base-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--run", action="append", required=True, help="NAME=RUN_DIR (the pack's clip prefix).")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--valid-fraction", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=20261101)
    args = parser.parse_args(argv)
    runs = {name: Path(path) for name, _, path in (r.partition("=") for r in args.run)}
    summary = build_phase2j(
        args.pack_dir, args.base_dir, args.out_dir, runs, args.repo_root, args.valid_fraction, args.seed
    )
    print(json.dumps({k: v for k, v in summary.items() if k != "inpainted"}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
