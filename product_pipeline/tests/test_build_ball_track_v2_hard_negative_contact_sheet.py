import json
from pathlib import Path

import cv2
import numpy as np
from product_pipeline.research.build_ball_track_v2_hard_negative_contact_sheet import build_contact_sheets


def test_build_contact_sheets_creates_review_jpeg_and_summary(tmp_path: Path) -> None:
    hard_negative_dir = tmp_path / "hard_negatives"
    crop_dir = hard_negative_dir / "crops" / "out_of_frame"
    crop_dir.mkdir(parents=True)
    records = []
    for idx in range(3):
        crop_rel = Path("crops") / "out_of_frame" / f"crop_{idx}.jpg"
        image = np.full((32, 40, 3), 40 * idx, dtype=np.uint8)
        cv2.circle(image, (20, 16), 5, (255, 255, 255), -1)
        cv2.imwrite(str(hard_negative_dir / crop_rel), image)
        records.append(
            {
                "clip_id": "clip_a",
                "visibility": "out_of_frame",
                "frame_index": idx,
                "score": 0.9 + idx * 0.01,
                "crop_path": str(crop_rel),
            }
        )
    with (hard_negative_dir / "hard_negatives.jsonl").open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record) + "\n")

    summary = build_contact_sheets(hard_negative_dir, cols=2, rows=2)

    assert summary["record_count"] == 3
    assert summary["sheet_count"] == 1
    sheet_path = hard_negative_dir / summary["contact_sheets"][0]
    assert sheet_path.exists()
    sheet = cv2.imread(str(sheet_path))
    assert sheet is not None
    assert sheet.shape[0] > 0
    assert (sheet_path.parent / "contact_sheet_summary.json").exists()


def test_build_contact_sheets_zero_records_writes_summary_without_blank_sheet(tmp_path: Path) -> None:
    hard_negative_dir = tmp_path / "hard_negatives"
    hard_negative_dir.mkdir(parents=True)
    (hard_negative_dir / "hard_negatives.jsonl").write_text("", encoding="utf-8")

    summary = build_contact_sheets(hard_negative_dir, cols=2, rows=2)

    assert summary["record_count"] == 0
    assert summary["sheet_count"] == 0
    assert summary["contact_sheets"] == []
    contact_dir = hard_negative_dir / "contact_sheets"
    assert (contact_dir / "contact_sheet_summary.json").exists()
    assert not list(contact_dir.glob("contact_sheet_*.jpg"))
