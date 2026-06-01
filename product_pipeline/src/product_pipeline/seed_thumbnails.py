from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np

from .team_detection import _build_global_to_local_maps, _collect_player_observations


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _resize_with_padding(image: np.ndarray, width: int, height: int) -> np.ndarray:
    if image.size == 0:
        return np.zeros((height, width, 3), dtype=np.uint8)
    h, w = image.shape[:2]
    scale = min(width / max(w, 1), height / max(h, 1))
    target_w = max(1, int(round(w * scale)))
    target_h = max(1, int(round(h * scale)))
    resized = cv2.resize(image, (target_w, target_h))
    canvas = np.full((height, width, 3), 18, dtype=np.uint8)
    y1 = max(0, (height - target_h) // 2)
    x1 = max(0, (width - target_w) // 2)
    canvas[y1:y1 + target_h, x1:x1 + target_w] = resized
    return canvas


def build_seed_contact_sheet(run_dir: Path, out_dir: Path, thumb_width: int = 96, thumb_height: int = 144) -> Path:
    detections_left = _load_json(run_dir / "detections_left_tracks.json")
    detections_right = _load_json(run_dir / "detections_right_tracks.json")
    with (run_dir / "global_track_map.csv").open("r", encoding="utf-8") as f:
        header = f.readline().strip().split(",")
        rows: List[Dict[str, Any]] = []
        for line in f:
            values = line.strip().split(",")
            if len(values) != len(header):
                continue
            rows.append(dict(zip(header, values)))

    global_track_map: List[Dict[str, Any]] = []
    for row in rows:
        global_track_map.append(
            {
                "global_player_id": int(row["global_player_id"]),
                "left_track_id": int(row["left_track_id"]) if row.get("left_track_id") not in {"", None} else None,
                "right_track_id": int(row["right_track_id"]) if row.get("right_track_id") not in {"", None} else None,
            }
        )

    left_gid_to_lid, right_gid_to_lid = _build_global_to_local_maps(global_track_map)
    left_video = Path(str(detections_left.get("video_meta", {}).get("source_path", "")))
    right_video = Path(str(detections_right.get("video_meta", {}).get("source_path", "")))
    left_obs = _collect_player_observations(
        detections_left,
        left_video,
        left_gid_to_lid,
        include_crops=True,
    )
    right_obs = _collect_player_observations(
        detections_right,
        right_video,
        right_gid_to_lid,
        include_crops=True,
    )

    all_gids = sorted(set(left_obs.keys()) | set(right_obs.keys()))
    rows_out: List[np.ndarray] = []
    for gid in all_gids:
        obs = list(left_obs.get(gid, [])) + list(right_obs.get(gid, []))
        obs.sort(key=lambda row: float(row.get("weight", 0.0)), reverse=True)
        crops = [row.get("crop_bgr") for row in obs[:3] if row.get("crop_bgr") is not None]
        while len(crops) < 3:
            crops.append(np.zeros((thumb_height, thumb_width, 3), dtype=np.uint8))
        thumbs = [_resize_with_padding(crop, thumb_width, thumb_height) for crop in crops[:3]]
        label_panel = np.full((thumb_height, 180, 3), 26, dtype=np.uint8)
        cv2.putText(
            label_panel,
            f"G:{int(gid)}",
            (12, 44),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.95,
            (245, 245, 245),
            2,
        )
        row_img = np.hstack([label_panel, *thumbs])
        rows_out.append(row_img)

    if not rows_out:
        rows_out = [np.full((thumb_height, 180 + 3 * thumb_width, 3), 26, dtype=np.uint8)]
    sheet = np.vstack(rows_out)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "team_seed_contact_sheet.png"
    cv2.imwrite(str(out_path), sheet)
    return out_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Create a team seed contact sheet from an existing run output.")
    parser.add_argument("--run", type=Path, required=True, help="Pipeline output directory with detections and global_track_map.")
    parser.add_argument("--out", type=Path, required=True, help="Directory where the contact sheet should be written.")
    args = parser.parse_args(argv)

    out_path = build_seed_contact_sheet(args.run.resolve(), args.out.resolve())
    print(json.dumps({"status": "ok", "contact_sheet": str(out_path)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
