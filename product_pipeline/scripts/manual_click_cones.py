#!/usr/bin/env python3
"""True manual cone click workflow on native frames.

Rules:
- Saves only actual clicked pixels for manually_clicked rows.
- Allows skip for not visible cones.
- Keeps inferred/rejected rows separate and never upgrades them implicitly.
- Does not solve calibration or touch runtime config.
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import yaml


STATUSES = {
    "manually_clicked",
    "skipped_not_visible",
    "inferred_candidate",
    "rejected",
    "user_approved",
}


@dataclass
class Row:
    camera: str
    cone_id: str
    world_x_m: float
    world_y_m: float
    status: str
    pixel_u: Optional[float]
    pixel_v: Optional[float]
    source: str
    note: str


def load_cone_layout(path: Path) -> Dict[str, Tuple[float, float]]:
    data = yaml.safe_load(path.read_text())
    return {c["cone_id"]: (float(c["x_m"]), float(c["y_m"])) for c in data["cones"]}


def load_existing_rows(path: Optional[Path]) -> Dict[Tuple[str, str], Row]:
    if not path or not path.exists():
        return {}
    data = json.loads(path.read_text())
    rows = {}
    for r in data.get("rows", []):
        key = (r["camera"], r["cone_id"])
        raw_status = r["status"] if "status" in r else r.get("approval_status", "inferred_candidate")
        rows[key] = Row(
            camera=r["camera"],
            cone_id=r["cone_id"],
            world_x_m=float(r["world_x_m"]),
            world_y_m=float(r["world_y_m"]),
            status=ensure_status(raw_status),
            pixel_u=r.get("pixel_u"),
            pixel_v=r.get("pixel_v"),
            source=r.get("source", "existing"),
            note=r.get("note", ""),
        )
    return rows


def ensure_status(status: str) -> str:
    if status == "visually_approved":
        return "user_approved"
    if status == "needs_review":
        return "inferred_candidate"
    if status not in STATUSES:
        return "inferred_candidate"
    return status


def click_points_for_camera(
    image_path: Path,
    camera: str,
    cone_ids: List[str],
    world: Dict[str, Tuple[float, float]],
    existing: Dict[Tuple[str, str], Row],
    interactive: bool,
) -> List[Row]:
    img = cv2.imread(str(image_path))
    if img is None:
        raise RuntimeError(f"Failed to read image: {image_path}")

    h, w = img.shape[:2]
    win = f"manual-click:{camera}"

    rows: List[Row] = []

    if interactive:
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win, 1400, 850)

    for cone_id in cone_ids:
        x_m, y_m = world[cone_id]
        key = (camera, cone_id)
        prev = existing.get(key)

        status = "skipped_not_visible"
        pixel_u: Optional[float] = None
        pixel_v: Optional[float] = None
        source = "manual_click_session"
        note = ""

        if prev and prev.status in {"inferred_candidate", "rejected", "user_approved", "manually_clicked", "skipped_not_visible"}:
            # preserve previous status as default hint (can be overridden below)
            status = ensure_status(prev.status)
            pixel_u, pixel_v = prev.pixel_u, prev.pixel_v
            source = prev.source
            note = prev.note

        if not interactive:
            rows.append(Row(camera, cone_id, x_m, y_m, status, pixel_u, pixel_v, source, note))
            continue

        display = img.copy()
        instruction = (
            f"{camera} {cone_id} | Left-click=mark base  S=skip  I=inferred  R=rejected  A=user_approved-prev  Q=quit"
        )
        cv2.putText(display, instruction, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 255), 2, cv2.LINE_AA)

        if prev and prev.pixel_u is not None and prev.pixel_v is not None:
            pu, pv = int(round(prev.pixel_u)), int(round(prev.pixel_v))
            cv2.drawMarker(display, (pu, pv), (180, 180, 180), cv2.MARKER_CROSS, 22, 2)
            cv2.putText(display, f"prev {prev.status} ({pu},{pv})", (20, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (200, 200, 200), 2, cv2.LINE_AA)

        selected: Optional[Tuple[int, int]] = None

        def on_mouse(event, x, y, flags, param):
            nonlocal selected
            if event == cv2.EVENT_LBUTTONDOWN:
                selected = (x, y)

        cv2.setMouseCallback(win, on_mouse)

        while True:
            frame = display.copy()
            if selected is not None:
                cv2.drawMarker(frame, selected, (0, 255, 0), cv2.MARKER_CROSS, 24, 2)
                cv2.putText(frame, f"selected=({selected[0]}, {selected[1]}) Enter=save", (20, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2, cv2.LINE_AA)
            cv2.imshow(win, frame)
            keycode = cv2.waitKey(20) & 0xFF

            if keycode in (13, 10) and selected is not None:  # Enter
                pixel_u, pixel_v = float(selected[0]), float(selected[1])
                status = "manually_clicked"
                source = "manual_click_session"
                note = "actual_clicked_pixel"
                break
            if keycode in (ord("s"), ord("S")):
                status = "skipped_not_visible"
                pixel_u = None
                pixel_v = None
                source = "manual_click_session"
                note = "user_skipped_not_visible"
                break
            if keycode in (ord("i"), ord("I")):
                status = "inferred_candidate"
                note = "marked_inferred_by_user"
                break
            if keycode in (ord("r"), ord("R")):
                status = "rejected"
                note = "rejected_by_user"
                break
            if keycode in (ord("a"), ord("A")) and prev is not None:
                status = "user_approved"
                pixel_u, pixel_v = prev.pixel_u, prev.pixel_v
                source = prev.source
                note = "user_approved_existing_point"
                break
            if keycode in (ord("q"), ord("Q"), 27):
                raise KeyboardInterrupt("User aborted session")

        rows.append(Row(camera, cone_id, x_m, y_m, status, pixel_u, pixel_v, source, note))

    if interactive:
        cv2.destroyWindow(win)

    return rows


def write_outputs(rows: List[Row], out_json: Path, out_csv: Path) -> None:
    out_json.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "notes": [
            "True manual click workflow output.",
            "Only statuses manually_clicked + user_approved are eligible for calibration/audit input.",
            "inferred_candidate/rejected/skipped_not_visible are excluded from solve inputs.",
        ],
        "rows": [asdict(r) for r in rows],
    }
    out_json.write_text(json.dumps(payload, indent=2))

    with out_csv.open("w", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "camera",
                "cone_id",
                "world_x_m",
                "world_y_m",
                "status",
                "pixel_u",
                "pixel_v",
                "source",
                "note",
                "eligible_for_calibration",
            ],
        )
        w.writeheader()
        for r in rows:
            d = asdict(r)
            d["eligible_for_calibration"] = r.status in {"manually_clicked", "user_approved"}
            w.writerow(d)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cone-layout", default="product_pipeline/calibration/cone_layout.template.yaml")
    parser.add_argument("--left-image", default="product_pipeline/calibration/cam0_marking_frame.png")
    parser.add_argument("--right-image", default="product_pipeline/calibration/cam1_marking_frame.png")
    parser.add_argument("--existing", default="product_pipeline/calibration/generated_lower_anchor_guides/manual_full_cone_review_pack/manual_cone_review.json")
    parser.add_argument("--out-json", default="product_pipeline/calibration/generated_lower_anchor_guides/manual_full_cone_review_pack/manual_click_truth_review.json")
    parser.add_argument("--out-csv", default="product_pipeline/calibration/generated_lower_anchor_guides/manual_full_cone_review_pack/manual_click_truth_review.csv")
    parser.add_argument("--non-interactive", action="store_true", help="Do not open windows; emit seeded rows only.")
    parser.add_argument("--cone-ids", nargs="*", default=None, help="Optional subset, e.g. C01 C02 C16")
    args = parser.parse_args()

    world = load_cone_layout(Path(args.cone_layout))
    cone_ids = sorted(world.keys()) if args.cone_ids is None else args.cone_ids

    existing_rows = load_existing_rows(Path(args.existing) if args.existing else None)

    try:
        left_rows = click_points_for_camera(
            Path(args.left_image),
            "left_camera",
            cone_ids,
            world,
            existing_rows,
            interactive=not args.non_interactive,
        )
        right_rows = click_points_for_camera(
            Path(args.right_image),
            "right_camera",
            cone_ids,
            world,
            existing_rows,
            interactive=not args.non_interactive,
        )
    except KeyboardInterrupt as exc:
        print(f"aborted: {exc}")
        return 1

    rows = left_rows + right_rows
    write_outputs(rows, Path(args.out_json), Path(args.out_csv))

    eligible = sum(1 for r in rows if r.status in {"manually_clicked", "user_approved"})
    print(f"wrote {len(rows)} rows; eligible_for_calibration={eligible}")
    print(f"json: {Path(args.out_json).resolve()}")
    print(f"csv:  {Path(args.out_csv).resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
