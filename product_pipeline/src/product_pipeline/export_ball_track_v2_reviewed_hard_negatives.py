"""Assemble a detector hard-negative training pack from human-reviewed FP verdicts.

Input is the FP review pack (`export_ball_track_v2_gt_fp_review_pack` +
`serve_ball_track_v2_fp_review` decisions.json), where every flagged detection
got a human verdict. This exporter turns the ``not_ball`` verdicts (shoes, kit,
bottles, heads) into training assets, with two safety rules learned the hard
way (see wiki/brain 2026-06-28 and 2026-07-02):

1. NEVER emit a real ball as a negative. ``sideline`` verdicts are real balls
   and are excluded from negatives; instead, detections at user-confirmed
   sideline-ball locations are added as POSITIVE ball annotations, so a
   zero-annotation frame cannot teach the detector to ignore a visible ball.
   Frames containing an *unconfirmed* static object (found by
   ``ball_static_object_filter`` but never human-classified) are quarantined
   into an ``unresolved`` list — excluded from the full-frame tier until a
   human classifies the object (crops are rendered for that purpose).

2. Full-frame negatives only come from ``out_of_frame`` GT frames. On an
   ``occluded`` frame the real ball may be partially visible somewhere, so
   those verdicts are exported as padded crops only (the human verified the
   crop region specifically).

Outputs (miner-compatible where it overlaps):
  frames/<clip>_f<frame>.jpg        full-frame tier images
  crops/not_ball/...                padded FP crops (all verdicts, both tiers)
  unresolved_static_objects/*.jpg   zoom crops of unclassified static objects
  hard_negatives.jsonl              one record per verdict (tier, bbox, score)
  hard_negative_coco.json           full-frame tier COCO; annotations = the
                                    confirmed dead-ball positives
  summary.json

Usage:
    PYTHONPATH=product_pipeline/src .vision/bin/python \
      -m product_pipeline.export_ball_track_v2_reviewed_hard_negatives \
      --out-dir data/finetune/cam1_open_ground_v1/reviewed/fp_review_hardneg_2026_07_02
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2

from product_pipeline.ball_static_object_filter import (
    StaticObjectFilterConfig,
    find_static_point_indices,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_REVIEW_PACK = REPO_ROOT / "data_output/ball_track_v2_gt/paired_benchmark_v2/fp_review_pack"
DEFAULT_RUNS_ROOT = (
    REPO_ROOT / "data_output/ball_track_v2_runs/paired_benchmark_v2_phase2g_finer_tiling_4x8_exit_gate"
)
DEFAULT_COCO_TAG = "finer_tiling_4x8_phase2g_exit_gate"
DEFAULT_VIDEO_ROOT = Path.home() / "Desktop/Footy-videos-Adi/test_videos/paired_benchmark_v2"

# A detection center within this distance of a user-confirmed sideline-ball
# location is treated as that (real) ball.
CONFIRMED_BALL_MATCH_PX = 14.0
CROP_PADDING_PX = 24


def _load_clip_detections(coco_path: Path) -> Tuple[List[Dict[str, Any]], Dict[int, int]]:
    coco = json.loads(coco_path.read_text())
    id_to_frame = {im["id"]: int(im["frame_index"]) for im in coco["images"]}
    return coco["annotations"], id_to_frame


def _center(bbox_xywh: List[float]) -> Tuple[float, float]:
    x, y, w, h = bbox_xywh
    return x + w / 2.0, y + h / 2.0


def _near(a: Tuple[float, float], b: Tuple[float, float], tol: float) -> bool:
    return abs(a[0] - b[0]) <= tol and abs(a[1] - b[1]) <= tol


def _load_static_classifications(review_pack: Path) -> List[Dict[str, Any]]:
    path = review_pack / "static_object_classifications.json"
    if not path.exists():
        return []
    return json.loads(path.read_text()).get("classifications", [])


def export(
    review_pack: Path,
    runs_root: Path,
    coco_tag: str,
    video_root: Path,
    out_dir: Path,
    include_unresolved: bool = False,
) -> Dict[str, Any]:
    manifest = json.loads((review_pack / "manifest.json").read_text())
    decisions = json.loads((review_pack / "decisions.json").read_text())["decisions"]
    rows = {f"{r['clip']}:{r['frame_index']}": r for r in manifest["rows_sorted_by_score"]}
    static_classifications = _load_static_classifications(review_pack)

    # Group verdicts by clip.
    not_ball: Dict[str, List[Dict[str, Any]]] = {}
    sideline_locs: Dict[str, List[Tuple[float, float]]] = {}
    for key, verdict in decisions.items():
        row = rows.get(key)
        if row is None:
            continue
        if verdict == "not_ball":
            not_ball.setdefault(row["clip"], []).append(row)
        elif verdict == "sideline":
            sideline_locs.setdefault(row["clip"], []).append(_center(row["bbox_xywh"]))

    out_dir.mkdir(parents=True, exist_ok=True)
    frames_dir = out_dir / "frames"
    crops_dir = out_dir / "crops" / "not_ball"
    unresolved_dir = out_dir / "unresolved_static_objects"
    for d in (frames_dir, crops_dir, unresolved_dir):
        d.mkdir(parents=True, exist_ok=True)

    records: List[Dict[str, Any]] = []
    coco_images: List[Dict[str, Any]] = []
    coco_annotations: List[Dict[str, Any]] = []
    unresolved_clusters: List[Dict[str, Any]] = []
    counters = {
        "full_frame_negatives": 0,
        "crop_only_negatives": 0,
        "quarantined_unresolved": 0,
        "dead_ball_positive_annotations": 0,
    }

    for clip in sorted(not_ball):
        coco_path = runs_root / clip / f"detections_coco_{coco_tag}.json"
        video_path = video_root / f"{clip}.mp4"
        if not coco_path.exists() or not video_path.exists():
            raise FileNotFoundError(f"missing detections or video for {clip}")
        annotations, id_to_frame = _load_clip_detections(coco_path)

        # Static clusters in this clip, split into user-confirmed real balls
        # vs unresolved objects. Deliberately LOOSER than the eval filter
        # (fraction=0): a short-lived static object may be the match ball at
        # rest, so for training-data safety every static-ish object must be
        # human-classified before its frames can be zero-annotation negatives.
        points = [(*_center(a["bbox"]), id_to_frame[a["image_id"]]) for a in annotations]
        static_idx, clusters = find_static_point_indices(
            points, StaticObjectFilterConfig(min_frame_span_fraction=0.0)
        )
        confirmed_centers: List[Tuple[float, float]] = list(sideline_locs.get(clip, []))
        not_ball_centers: List[Tuple[float, float]] = []
        for entry in static_classifications:
            if entry.get("clip") != clip:
                continue
            center = (float(entry["center_xy"][0]), float(entry["center_xy"][1]))
            if entry.get("verdict") == "ball":
                confirmed_centers.append(center)
            elif entry.get("verdict") == "not_ball":
                not_ball_centers.append(center)

        clip_unresolved: List[Dict[str, Any]] = []
        confirmed_objects: List[Dict[str, Any]] = []
        for cluster in clusters:
            center = (cluster["center_xy"][0], cluster["center_xy"][1])
            if any(_near(center, s, CONFIRMED_BALL_MATCH_PX) for s in confirmed_centers):
                confirmed_centers.append(center)
                # A confirmed static ball is physically present for its whole
                # active window, detected or not — record its window and a
                # representative bbox so every exported frame in the window
                # gets a positive annotation (an unannotated visible ball
                # would teach the detector to ignore balls).
                member_whs = [
                    (a["bbox"][2], a["bbox"][3])
                    for a in annotations
                    if _near(_center(a["bbox"]), center, CONFIRMED_BALL_MATCH_PX)
                ]
                member_whs.sort()
                med_w, med_h = member_whs[len(member_whs) // 2] if member_whs else (12.0, 12.0)
                confirmed_objects.append(
                    {
                        "center": center,
                        "first_frame": cluster["first_frame"],
                        "last_frame": cluster["last_frame"],
                        "bbox_wh": (float(med_w), float(med_h)),
                    }
                )
            elif any(_near(center, s, CONFIRMED_BALL_MATCH_PX) for s in not_ball_centers):
                pass  # human-classified not-a-ball: safe negative, no quarantine
            else:
                clip_unresolved.append(cluster)
                unresolved_clusters.append({"clip": clip, **cluster})
        unresolved_centers = [(c["center_xy"][0], c["center_xy"][1]) for c in clip_unresolved]

        # Per-frame detection lookup for positive/unresolved checks.
        dets_by_frame: Dict[int, List[Dict[str, Any]]] = {}
        for ann in annotations:
            dets_by_frame.setdefault(id_to_frame[ann["image_id"]], []).append(ann)

        cap = cv2.VideoCapture(str(video_path))
        try:
            for row in sorted(not_ball[clip], key=lambda r: r["frame_index"]):
                frame_index = int(row["frame_index"])
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
                ok, frame = cap.read()
                if not ok or frame is None:
                    continue
                height, width = frame.shape[:2]
                x, y, w, h = row["bbox_xywh"]

                # Padded FP crop (both tiers; region human-verified ball-free).
                left = max(0, int(x - CROP_PADDING_PX))
                top = max(0, int(y - CROP_PADDING_PX))
                right = min(width, int(x + w + CROP_PADDING_PX))
                bottom = min(height, int(y + h + CROP_PADDING_PX))
                stem = f"{clip}_f{frame_index:06d}"
                crop_rel = Path("crops") / "not_ball" / f"{stem}.jpg"
                cv2.imwrite(str(out_dir / crop_rel), frame[top:bottom, left:right])

                frame_dets = dets_by_frame.get(frame_index, [])
                # Positive ball annotations for this frame: prefer the actual
                # detection bbox when the confirmed ball was detected here;
                # otherwise synthesize from the cluster's location/size for
                # any confirmed object whose active window covers this frame.
                positives: List[Dict[str, Any]] = []
                for obj in confirmed_objects:
                    if not (obj["first_frame"] <= frame_index <= obj["last_frame"]):
                        continue
                    det = next(
                        (a for a in frame_dets
                         if _near(_center(a["bbox"]), obj["center"], CONFIRMED_BALL_MATCH_PX)),
                        None,
                    )
                    if det is not None:
                        positives.append({"bbox": det["bbox"], "synthesized": False})
                    else:
                        cx_o, cy_o = obj["center"]
                        bw, bh = obj["bbox_wh"]
                        positives.append(
                            {"bbox": [cx_o - bw / 2, cy_o - bh / 2, bw, bh], "synthesized": True}
                        )
                has_unresolved = any(
                    any(_near(_center(a["bbox"]), c, CONFIRMED_BALL_MATCH_PX) for c in unresolved_centers)
                    for a in frame_dets
                )

                if row["gt_label"] == "out_of_frame":
                    tier = "full_frame"
                else:
                    tier = "crop_only"  # occluded GT: real ball may be partially visible

                if tier == "full_frame" and has_unresolved and not include_unresolved:
                    tier = "quarantined_unresolved"

                if tier == "full_frame":
                    frame_rel = Path("frames") / f"{stem}.jpg"
                    cv2.imwrite(str(out_dir / frame_rel), frame)
                    image_id = len(coco_images) + 1
                    coco_images.append(
                        {
                            "id": image_id,
                            "file_name": str(frame_rel),
                            "width": width,
                            "height": height,
                            "clip_id": clip,
                            "frame_index": frame_index,
                        }
                    )
                    for pos in positives:
                        coco_annotations.append(
                            {
                                "id": len(coco_annotations) + 1,
                                "image_id": image_id,
                                "category_id": 1,
                                "bbox": [float(v) for v in pos["bbox"]],
                                "area": float(pos["bbox"][2] * pos["bbox"][3]),
                                "iscrowd": 0,
                                "synthesized": bool(pos["synthesized"]),
                                "note": "user-confirmed stationary (sideline) ball",
                            }
                        )
                    counters["dead_ball_positive_annotations"] += len(positives)
                    counters["full_frame_negatives"] += 1
                elif tier == "crop_only":
                    counters["crop_only_negatives"] += 1
                else:
                    counters["quarantined_unresolved"] += 1

                records.append(
                    {
                        "clip_id": clip,
                        "frame_index": frame_index,
                        "gt_label": row["gt_label"],
                        "verdict": "not_ball",
                        "tier": tier,
                        "crop_path": str(crop_rel),
                        "source_bbox_xywh": [float(v) for v in row["bbox_xywh"]],
                        "source_score": float(row["det_score"]),
                        "dead_ball_positives_in_frame": len(positives),
                    }
                )
        finally:
            cap.release()

        # Render unresolved static-object crops for human classification, at a
        # frame where the cluster is actually active (median member frame) —
        # a short-lived cluster is invisible at an arbitrary mid-clip frame.
        if clip_unresolved:
            cap = cv2.VideoCapture(str(video_path))
            for cluster in clip_unresolved:
                cx, cy = cluster["center_xy"]
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(cluster["median_frame"]))
                ok, frame = cap.read()
                if not ok or frame is None:
                    continue
                x0, y0 = max(0, int(cx - 90)), max(0, int(cy - 90))
                crop = frame[y0 : int(cy + 90), x0 : int(cx + 90)]
                if crop.size:
                    crop = cv2.resize(crop, (360, 360), interpolation=cv2.INTER_NEAREST)
                    cv2.rectangle(crop, (168, 168), (192, 192), (0, 0, 255), 1)
                    cv2.imwrite(
                        str(
                            unresolved_dir
                            / f"{clip}_x{int(cx)}_y{int(cy)}_f{int(cluster['median_frame'])}.jpg"
                        ),
                        crop,
                    )
            cap.release()

    (out_dir / "hard_negatives.jsonl").write_text(
        "\n".join(json.dumps(r, sort_keys=True) for r in records) + "\n"
    )
    (out_dir / "hard_negative_coco.json").write_text(
        json.dumps(
            {
                "images": coco_images,
                "annotations": coco_annotations,
                "categories": [{"id": 1, "name": "ball"}],
            },
            indent=2,
        )
    )
    summary = {
        "review_pack": str(review_pack),
        "runs_root": str(runs_root),
        "coco_tag": coco_tag,
        "include_unresolved": include_unresolved,
        "counters": counters,
        "unresolved_static_clusters": unresolved_clusters,
        "outputs": {
            "jsonl": str(out_dir / "hard_negatives.jsonl"),
            "coco_json": str(out_dir / "hard_negative_coco.json"),
        },
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Export human-reviewed FP verdicts as a detector hard-negative training pack."
    )
    p.add_argument("--review-pack-dir", type=Path, default=DEFAULT_REVIEW_PACK)
    p.add_argument("--runs-root", type=Path, default=DEFAULT_RUNS_ROOT)
    p.add_argument("--coco-tag", default=DEFAULT_COCO_TAG)
    p.add_argument("--video-root", type=Path, default=DEFAULT_VIDEO_ROOT)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument(
        "--include-unresolved",
        action="store_true",
        help="Include full frames containing unclassified static objects (UNSAFE until reviewed).",
    )
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    summary = export(
        review_pack=args.review_pack_dir,
        runs_root=args.runs_root,
        coco_tag=args.coco_tag,
        video_root=args.video_root,
        out_dir=args.out_dir,
        include_unresolved=bool(args.include_unresolved),
    )
    print(json.dumps(summary["counters"], indent=2))
    if summary["unresolved_static_clusters"]:
        print("\nUnresolved static objects (classify before including quarantined frames):")
        for c in summary["unresolved_static_clusters"]:
            print(f"  {c['clip']} at {tuple(c['center_xy'])} ({c['hits']} hits)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
