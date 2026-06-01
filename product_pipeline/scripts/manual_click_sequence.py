#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2


@dataclass
class SeqPoint:
    point_id: str
    description: str
    point_group: str  # common | left_only | right_only
    world_x_m: float
    world_y_m: float
    row_name: str
    notes: str


@dataclass
class ClickRow:
    point_id: str
    description: str
    point_group: str
    row_name: str
    camera: str
    pixel_u: Optional[float]
    pixel_v: Optional[float]
    world_x_m: float
    world_y_m: float
    status: str  # manually_clicked | skipped_not_visible
    notes: str


def parse_sequence(seq_path: Path) -> List[SeqPoint]:
    data = json.loads(seq_path.read_text())
    items = data.get("points", [])
    out: List[SeqPoint] = []
    for i, p in enumerate(items, start=1):
        pid = str(p.get("point_id", "")).strip()
        grp = str(p.get("point_group", "common")).strip().lower()
        if not pid:
            raise ValueError(f"Missing point_id at points[{i-1}]")
        if grp not in {"common", "left_only", "right_only"}:
            raise ValueError(f"Invalid point_group at points[{i-1}]: {grp}")
        if "world_x_m" not in p or "world_y_m" not in p:
            raise ValueError(f"Missing world_x_m/world_y_m at points[{i-1}] ({pid})")
        out.append(
            SeqPoint(
                point_id=pid,
                description=str(p.get("description", "")).strip(),
                point_group=grp,
                world_x_m=float(p["world_x_m"]),
                world_y_m=float(p["world_y_m"]),
                row_name=str(p.get("row_name", "unspecified")).strip(),
                notes=str(p.get("notes", "")).strip(),
            )
        )
    if not out:
        raise ValueError("Sequence file has no points.")
    return out


def load_prior_clicks(prior_csv: Optional[Path]) -> Dict[Tuple[str, str], Tuple[int, int]]:
    if prior_csv is None:
        return {}
    if not prior_csv.exists():
        raise FileNotFoundError(f"prior CSV not found: {prior_csv}")
    out: Dict[Tuple[str, str], Tuple[int, int]] = {}
    with prior_csv.open() as f:
        rr = csv.DictReader(f)
        for r in rr:
            if r.get("status") != "manually_clicked":
                continue
            cam = str(r.get("camera", "")).strip()
            pid = str(r.get("point_id", "")).strip()
            u = r.get("pixel_u")
            v = r.get("pixel_v")
            if not cam or not pid or u in (None, "") or v in (None, ""):
                continue
            out[(cam, pid)] = (int(round(float(u))), int(round(float(v))))
    return out


def click_for_camera(
    camera: str,
    image_path: Path,
    sequence: List[SeqPoint],
    non_interactive: bool,
    display_scale: float,
    prior_clicks: Dict[Tuple[str, str], Tuple[int, int]],
) -> List[ClickRow]:
    img = cv2.imread(str(image_path))
    if img is None:
        raise RuntimeError(f"Failed to read image: {image_path}")

    rows: List[ClickRow] = []
    saved_points: List[Tuple[str, int, int]] = []

    h, w = img.shape[:2]
    print(f"[{camera}] image_shape(h,w)=({h},{w}); display_scale={display_scale}; saved_coords_space=original_image_pixels")

    camera_clickable_total = sum(
        1
        for p in sequence
        if not ((p.point_group == "left_only" and camera == "right_camera") or (p.point_group == "right_only" and camera == "left_camera"))
    )

    if non_interactive:
        for p in sequence:
            auto_skip = (p.point_group == "left_only" and camera == "right_camera") or (
                p.point_group == "right_only" and camera == "left_camera"
            )
            rows.append(
                ClickRow(
                    point_id=p.point_id,
                    description=p.description,
                    point_group=p.point_group,
                    row_name=p.row_name,
                    camera=camera,
                    pixel_u=None,
                    pixel_v=None,
                    world_x_m=p.world_x_m,
                    world_y_m=p.world_y_m,
                    status="skipped_not_visible" if auto_skip else "skipped_not_visible",
                    notes=p.notes,
                )
            )
        return rows

    if display_scale <= 0:
        raise ValueError(f"display_scale must be > 0, got {display_scale}")

    win = f"manual-sequence:{camera}"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)

    try:
        for idx, p in enumerate(sequence, start=1):
            must_skip = (p.point_group == "left_only" and camera == "right_camera") or (
                p.point_group == "right_only" and camera == "left_camera"
            )
            if must_skip:
                rows.append(
                    ClickRow(
                        point_id=p.point_id,
                        description=p.description,
                        point_group=p.point_group,
                        row_name=p.row_name,
                        camera=camera,
                        pixel_u=None,
                        pixel_v=None,
                        world_x_m=p.world_x_m,
                        world_y_m=p.world_y_m,
                        status="skipped_not_visible",
                        notes=p.notes,
                    )
                )
                continue

            selected: Optional[Tuple[int, int]] = None

            def on_mouse(event, x, y, flags, param):
                nonlocal selected
                if event == cv2.EVENT_LBUTTONDOWN:
                    src_x = int(round(x / display_scale))
                    src_y = int(round(y / display_scale))
                    src_x = max(0, min(src_x, w - 1))
                    src_y = max(0, min(src_y, h - 1))
                    selected = (src_x, src_y)

            cv2.setMouseCallback(win, on_mouse)

            while True:
                frame = img.copy()

                # Draw prior clicks (from previous approved raw run) for comparison.
                for (pcam, ppid), (pu, pv) in prior_clicks.items():
                    if pcam != camera:
                        continue
                    cv2.circle(frame, (pu, pv), 4, (255, 180, 0), -1)
                    cv2.putText(frame, f"prev:{ppid}", (pu + 6, pv + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (255, 180, 0), 1, cv2.LINE_AA)

                for saved_id, su, sv in saved_points:
                    cv2.circle(frame, (su, sv), 5, (0, 255, 0), -1)
                    cv2.putText(frame, saved_id, (su + 7, sv - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 0), 2, cv2.LINE_AA)

                clicked_so_far = len(saved_points)
                remaining = camera_clickable_total - clicked_so_far
                common_total = sum(1 for q in sequence if q.point_group == "common")
                left_only_total = sum(1 for q in sequence if q.point_group == "left_only")
                right_only_total = sum(1 for q in sequence if q.point_group == "right_only")

                header = f"{camera} [{idx}/{len(sequence)}] {p.point_id} ({p.point_group}) world=({p.world_x_m:.3f}, {p.world_y_m:.3f})m"
                cv2.putText(frame, header, (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, cv2.LINE_AA)
                cv2.putText(
                    frame,
                    "Left-click=select, Enter=save click, S=skip not visible, Q=abort",
                    (20, 70),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.62,
                    (0, 0, 255),
                    2,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    frame,
                    f"Totals: common={common_total}, left_only={left_only_total}, right_only={right_only_total}",
                    (20, 102),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.62,
                    (0, 0, 255),
                    2,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    frame,
                    f"This camera: clicked={clicked_so_far}, remaining={remaining}, clickable_total={camera_clickable_total}",
                    (20, 134),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.62,
                    (0, 0, 255),
                    2,
                    cv2.LINE_AA,
                )

                prior_for_current = prior_clicks.get((camera, p.point_id))
                if prior_for_current is not None:
                    cv2.drawMarker(frame, prior_for_current, (255, 180, 0), cv2.MARKER_TILTED_CROSS, 22, 2)
                    cv2.putText(
                        frame,
                        f"prior {p.point_id}: ({prior_for_current[0]}, {prior_for_current[1]})",
                        (20, 198),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.62,
                        (255, 180, 0),
                        2,
                        cv2.LINE_AA,
                    )

                if selected is not None:
                    cv2.drawMarker(frame, selected, (0, 255, 0), cv2.MARKER_CROSS, 24, 2)
                    cv2.putText(frame, f"selected: ({selected[0]}, {selected[1]})", (20, 166), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 255, 0), 2, cv2.LINE_AA)

                display_frame = frame
                if display_scale != 1.0:
                    display_frame = cv2.resize(frame, None, fx=display_scale, fy=display_scale, interpolation=cv2.INTER_LINEAR)

                cv2.imshow(win, display_frame)
                key = cv2.waitKey(20) & 0xFF

                if key in (13, 10) and selected is not None:
                    rows.append(
                        ClickRow(
                            point_id=p.point_id,
                            description=p.description,
                            point_group=p.point_group,
                            row_name=p.row_name,
                            camera=camera,
                            pixel_u=float(selected[0]),
                            pixel_v=float(selected[1]),
                            world_x_m=p.world_x_m,
                            world_y_m=p.world_y_m,
                            status="manually_clicked",
                            notes=p.notes,
                        )
                    )
                    saved_points.append((p.point_id, int(selected[0]), int(selected[1])))
                    break
                if key in (ord("s"), ord("S")):
                    rows.append(
                        ClickRow(
                            point_id=p.point_id,
                            description=p.description,
                            point_group=p.point_group,
                            row_name=p.row_name,
                            camera=camera,
                            pixel_u=None,
                            pixel_v=None,
                            world_x_m=p.world_x_m,
                            world_y_m=p.world_y_m,
                            status="skipped_not_visible",
                            notes=p.notes,
                        )
                    )
                    break
                if key in (ord("q"), ord("Q"), 27):
                    raise KeyboardInterrupt("User aborted click session")
    finally:
        cv2.destroyWindow(win)

    return rows


def write_outputs(rows: List[ClickRow], out_json: Path, out_csv: Path) -> None:
    out_json.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "notes": [
            "Manual sequence clicks with explicit world coordinates.",
            "Do not calibrate immediately; run QA overlays first.",
        ],
        "rows": [asdict(r) for r in rows],
    }
    out_json.write_text(json.dumps(payload, indent=2))

    with out_csv.open("w", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "point_id",
                "description",
                "point_group",
                "row_name",
                "camera",
                "pixel_u",
                "pixel_v",
                "world_x_m",
                "world_y_m",
                "status",
                "notes",
            ],
        )
        w.writeheader()
        for r in rows:
            w.writerow(asdict(r))


def main() -> int:
    ap = argparse.ArgumentParser(description="Manual click arbitrary point sequence with explicit world coordinates.")
    ap.add_argument("--left-image", default="product_pipeline/calibration/cam0_marking_frame.png")
    ap.add_argument("--right-image", default="product_pipeline/calibration/cam1_marking_frame.png")
    ap.add_argument("--sequence-json", required=True, help="JSON containing points with point_id, point_group, world_x_m, world_y_m")
    ap.add_argument(
        "--out-json",
        default="product_pipeline/calibration/generated_lower_anchor_guides/manual_full_cone_review_pack/manual_click_sequence_review.json",
    )
    ap.add_argument(
        "--out-csv",
        default="product_pipeline/calibration/generated_lower_anchor_guides/manual_full_cone_review_pack/manual_click_sequence_review.csv",
    )
    ap.add_argument("--non-interactive", action="store_true")
    ap.add_argument("--display-scale", type=float, default=1.0, help="Display scale factor for UI; saved clicks are always in original image coordinates")
    ap.add_argument("--prior-csv", default="", help="Optional prior click CSV. If provided, prior points are shown on the frame for comparison.")
    args = ap.parse_args()

    sequence = parse_sequence(Path(args.sequence_json))
    common_total = sum(1 for p in sequence if p.point_group == "common")
    left_only_total = sum(1 for p in sequence if p.point_group == "left_only")
    right_only_total = sum(1 for p in sequence if p.point_group == "right_only")
    left_clickable = common_total + left_only_total
    right_clickable = common_total + right_only_total

    print(
        f"Sequence totals: total_points={len(sequence)}, common={common_total}, left_only={left_only_total}, right_only={right_only_total}"
    )
    print(f"Expected clicks if all visible: left_camera={left_clickable}, right_camera={right_clickable}")

    prior_clicks = load_prior_clicks(Path(args.prior_csv) if args.prior_csv else None)

    try:
        left_rows = click_for_camera("left_camera", Path(args.left_image), sequence, args.non_interactive, args.display_scale, prior_clicks)
        right_rows = click_for_camera("right_camera", Path(args.right_image), sequence, args.non_interactive, args.display_scale, prior_clicks)
    except KeyboardInterrupt as e:
        print(f"aborted: {e}")
        return 1

    rows = left_rows + right_rows
    write_outputs(rows, Path(args.out_json), Path(args.out_csv))

    clicked = sum(1 for r in rows if r.status == "manually_clicked")
    skipped = sum(1 for r in rows if r.status == "skipped_not_visible")
    print(f"wrote {len(rows)} rows (clicked={clicked}, skipped={skipped})")
    print(f"json: {Path(args.out_json).resolve()}")
    print(f"csv:  {Path(args.out_csv).resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
