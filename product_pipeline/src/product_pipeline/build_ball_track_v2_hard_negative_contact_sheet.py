from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np


def _load_records(jsonl_path: Path) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    return records


def _fit_image(image: np.ndarray, width: int, height: int) -> np.ndarray:
    h, w = image.shape[:2]
    if h <= 0 or w <= 0:
        return np.zeros((height, width, 3), dtype=np.uint8)
    scale = min(width / float(w), height / float(h))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
    canvas = np.full((height, width, 3), 245, dtype=np.uint8)
    x0 = (width - new_w) // 2
    y0 = (height - new_h) // 2
    canvas[y0 : y0 + new_h, x0 : x0 + new_w] = resized
    return canvas


def build_contact_sheets(
    hard_negative_dir: Path,
    out_dir: Optional[Path] = None,
    tile_w: int = 144,
    tile_h: int = 144,
    cols: int = 5,
    rows: int = 5,
) -> Dict[str, Any]:
    jsonl_path = hard_negative_dir / "hard_negatives.jsonl"
    if not jsonl_path.exists():
        raise FileNotFoundError(f"Missing hard_negatives.jsonl: {jsonl_path}")

    out_dir = out_dir or (hard_negative_dir / "contact_sheets")
    out_dir.mkdir(parents=True, exist_ok=True)
    records = _load_records(jsonl_path)
    page_size = max(1, int(cols) * int(rows))
    sheet_paths: List[str] = []
    if not records:
        summary = {
            "hard_negative_dir": str(hard_negative_dir),
            "record_count": 0,
            "sheet_count": 0,
            "contact_sheets": sheet_paths,
        }
        with (out_dir / "contact_sheet_summary.json").open("w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        return summary

    label_h = 42
    margin = 12
    cell_w = int(tile_w)
    cell_h = int(tile_h) + label_h
    sheet_w = margin * 2 + int(cols) * cell_w
    sheet_h = margin * 2 + int(rows) * cell_h

    for page_index in range(math.ceil(len(records) / page_size)):
        page_records = records[page_index * page_size : (page_index + 1) * page_size]
        sheet = np.full((sheet_h, sheet_w, 3), 255, dtype=np.uint8)
        for idx, record in enumerate(page_records):
            row = idx // int(cols)
            col = idx % int(cols)
            x = margin + col * cell_w
            y = margin + row * cell_h
            crop_path = hard_negative_dir / str(record.get("crop_path", ""))
            crop = cv2.imread(str(crop_path))
            if crop is None:
                crop = np.full((tile_h, tile_w, 3), 220, dtype=np.uint8)
                cv2.putText(crop, "missing", (10, tile_h // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 180), 1)
            fitted = _fit_image(crop, tile_w, tile_h)
            sheet[y : y + tile_h, x : x + tile_w] = fitted
            cv2.rectangle(sheet, (x, y), (x + tile_w - 1, y + tile_h - 1), (60, 60, 60), 1)
            line1 = f"{record.get('clip_id', 'clip')} f{int(record.get('frame_index', 0))}"
            line2 = f"{record.get('visibility', '')} s={float(record.get('score', 0.0)):.2f}"
            cv2.putText(sheet, line1[:24], (x + 4, y + tile_h + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (20, 20, 20), 1)
            cv2.putText(sheet, line2[:24], (x + 4, y + tile_h + 33), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (20, 20, 20), 1)

        out_path = out_dir / f"contact_sheet_{page_index + 1:03d}.jpg"
        cv2.imwrite(str(out_path), sheet)
        sheet_paths.append(str(out_path.relative_to(hard_negative_dir)))

    summary = {
        "hard_negative_dir": str(hard_negative_dir),
        "record_count": int(len(records)),
        "sheet_count": int(len(sheet_paths)),
        "contact_sheets": sheet_paths,
    }
    with (out_dir / "contact_sheet_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Build contact sheets for BallTrackV2 hard-negative crops.")
    parser.add_argument("--hard-negative-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--tile-w", type=int, default=144)
    parser.add_argument("--tile-h", type=int, default=144)
    parser.add_argument("--cols", type=int, default=5)
    parser.add_argument("--rows", type=int, default=5)
    args = parser.parse_args()

    summary = build_contact_sheets(
        hard_negative_dir=args.hard_negative_dir,
        out_dir=args.out_dir,
        tile_w=args.tile_w,
        tile_h=args.tile_h,
        cols=args.cols,
        rows=args.rows,
    )
    print(f"Built {summary['sheet_count']} contact sheets for {summary['record_count']} records")


if __name__ == "__main__":
    main()
