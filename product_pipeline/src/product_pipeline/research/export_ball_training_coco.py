"""Turn labeled ball boxes (from the hard-mining labeler) into a COCO detection dataset.

Reads ball_labels.json (status=='labeled' frames with a ball bbox), copies the frames into
train/valid split folders, and writes COCO _annotations.coco.json per split — the layout the
RF-DETR fine-tune expects. Upload the result to Colab and continue training from the current
checkpoint, then re-benchmark against the frozen line.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2

BALL_CATEGORY = {"id": 1, "name": "ball", "supercategory": "none"}


def _labeled_rows(labels_json: Path) -> List[Dict[str, Any]]:
    payload = json.loads(labels_json.read_text(encoding="utf-8"))
    rows = []
    for value in payload.get("labels", {}).values():
        if str(value.get("status")) != "labeled":
            continue
        bbox = value.get("bbox_xyxy")
        if not bbox or len(bbox) != 4:
            continue
        rows.append(value)
    return rows


def _image_size(path: Path) -> Tuple[int, int]:
    image = cv2.imread(str(path))
    if image is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    height, width = image.shape[:2]
    return int(width), int(height)


def _write_split(
    rows: List[Dict[str, Any]],
    split_dir: Path,
    *,
    copy_images: bool,
) -> Dict[str, Any]:
    split_dir.mkdir(parents=True, exist_ok=True)
    images: List[Dict[str, Any]] = []
    annotations: List[Dict[str, Any]] = []
    for image_id, row in enumerate(rows, start=1):
        src = Path(row["image_path"])
        file_name = f"{row['clip_id']}_f{int(row['frame_index']):06d}.jpg"
        width, height = _image_size(src)
        if copy_images:
            shutil.copy(src, split_dir / file_name)
        x1, y1, x2, y2 = [float(v) for v in row["bbox_xyxy"]]
        bw, bh = x2 - x1, y2 - y1
        images.append({"id": image_id, "file_name": file_name, "width": width, "height": height})
        annotations.append(
            {
                "id": image_id,
                "image_id": image_id,
                "category_id": BALL_CATEGORY["id"],
                "bbox": [round(x1, 2), round(y1, 2), round(bw, 2), round(bh, 2)],
                "area": round(bw * bh, 2),
                "iscrowd": 0,
            }
        )
    coco = {
        "info": {"description": "Ball hard-mining detector fine-tune set"},
        "images": images,
        "annotations": annotations,
        "categories": [BALL_CATEGORY],
    }
    (split_dir / "_annotations.coco.json").write_text(json.dumps(coco, indent=2), encoding="utf-8")
    return {"split_dir": str(split_dir), "image_count": len(images), "annotation_count": len(annotations)}


def build_coco_dataset(
    labels_json: Path,
    out_dir: Path,
    *,
    val_fraction: float = 0.15,
    copy_images: bool = True,
    seed: int = 0,
) -> Dict[str, Any]:
    rows = _labeled_rows(labels_json)
    if not rows:
        raise ValueError(f"No labeled ball boxes found in {labels_json} (label some frames first).")
    rows = sorted(rows, key=lambda r: (str(r["clip_id"]), int(r["frame_index"])))
    rng = random.Random(seed)
    shuffled = rows[:]
    rng.shuffle(shuffled)
    n_val = max(1, int(round(len(shuffled) * float(val_fraction)))) if len(shuffled) > 1 else 0
    val_rows = shuffled[:n_val]
    train_rows = shuffled[n_val:]

    out_dir.mkdir(parents=True, exist_ok=True)
    train_summary = _write_split(train_rows, out_dir / "train", copy_images=copy_images)
    valid_summary = _write_split(val_rows, out_dir / "valid", copy_images=copy_images)
    summary = {
        "labels_json": str(labels_json),
        "out_dir": str(out_dir),
        "category": BALL_CATEGORY,
        "total_labeled": len(rows),
        "train": train_summary,
        "valid": valid_summary,
        "notes": (
            "RF-DETR/COCO layout: train/ and valid/ each hold images + _annotations.coco.json. "
            "Fine-tune from the current ball checkpoint, then re-benchmark against the frozen line."
        ),
    }
    (out_dir / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build a COCO ball-detection training set from labeled boxes.")
    parser.add_argument("--labels-json", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-copy-images", action="store_true")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    summary = build_coco_dataset(
        args.labels_json,
        args.out_dir,
        val_fraction=float(args.val_fraction),
        copy_images=not args.no_copy_images,
        seed=int(args.seed),
    )
    print("== Ball Training COCO Export ==")
    print(
        f"labeled={summary['total_labeled']} "
        f"train={summary['train']['image_count']} valid={summary['valid']['image_count']}"
    )
    print(f"Saved dataset: {summary['out_dir']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
