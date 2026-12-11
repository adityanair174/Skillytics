"""Tie a floodlit reference frame to a ground's daylight reference through a dusk "bridge".

The drift gate (``calibration_drift_gate``) checks every game against an empty-pitch
reference frame. A daylight reference cannot verify a floodlit game: on a Pro Kick
day/night pair (2 Jan 2026) none of 50 night windows matched it, with or without
contrast equalisation. A floodlit reference can (25/25 windows on both cameras with
CLAHE), but it is only useful once its pose is known relative to the validated
daylight calibration, and the two frames cannot be matched to each other directly.

The bridge: short clips recorded every few minutes from daylight until the floodlights
are fully on, with nobody touching the cameras (``skillytics_ground.bridge`` on the Pi
records them into the test spool, so nothing is uploaded). Each clip re-sets exposure,
so neighbouring clips look alike and match well. This tool:

1. matches the first clip to the primary (daylight) reference, exactly as the gate does;
2. links every later clip to the latest earlier clip it can verify against (CLAHE on both,
   the same thresholds as the gate; one bad clip, someone standing in front of a camera
   say, is skipped rather than ending the chain);
3. writes the last clip's median background as the floodlit reference frame, the chained
   rotation from the primary reference to it, a grid overlay of the validated calibration
   carried onto the floodlit frame (check it lands on the painted lines), and the block to
   add to the ground entry's ``extra_references``.

Every link carries a small fitting error (~0.3 px on the gate's cone check); the report
lists each link and their root-sum-square so a long chain's budget is visible.

    python -m product_pipeline.calibration_night_reference \\
        --ground product_pipeline/calibration/grounds/prokick.yaml \\
        --clips ~/bridge/test-spool/2027-01-*  --output-dir output/night_reference_prokick
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence

import cv2
import numpy as np
import yaml

from product_pipeline.calibration_drift_gate import (
    NOT_VERIFIED,
    DriftGateThresholds,
    _detect_features,
    _make_detector,
    check_window,
    draw_field_grid,
    homography_rotation,
    load_ground,
    preprocess_image,
)
from product_pipeline.metric_projection import make_image_point_transform
from product_pipeline.research.calibration_pose_recovery import undistort_image

BRIDGE_VERSION = "calibration_night_reference/1.0.0"
CAMERAS = ("cam0", "cam1")


class BridgeError(RuntimeError):
    """The bridge cannot tie the clips to the primary reference."""


def clip_background(video: Path, frames: int = 9, stride: int = 30) -> np.ndarray:
    """Median of evenly spaced frames, read in order: raw .h264 spool segments cannot seek."""
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise BridgeError(f"could not open {video}")
    kept, index = [], 0
    while True:
        ok, frame = capture.read()
        if not ok or frame is None:
            break
        if index % stride == 0:
            kept.append(frame)
        index += 1
    capture.release()
    if not kept:
        raise BridgeError(f"no frames in {video}")
    picks = sorted(set(np.linspace(0, len(kept) - 1, min(frames, len(kept))).round().astype(int).tolist()))
    return np.median(np.stack([kept[i] for i in picks]), axis=0).astype(np.uint8)


def clip_video(clip: Path, cam: str) -> Path:
    """The first segment of one camera in a spool match folder (``<match>/<cam>/seg_00000.h264``)."""
    clip = Path(clip).expanduser()
    segments = sorted((clip / cam).glob("seg_*.h264")) if clip.is_dir() else []
    if not segments:
        raise BridgeError(f"{clip} is not a spool match folder with {cam}/seg_*.h264 segments")
    return segments[0]


def chain_bridge(
    primary_und: np.ndarray,
    backgrounds_und: Sequence[np.ndarray],
    camera: Mapping[str, Any],
    P: np.ndarray,
    thresholds: DriftGateThresholds,
    *,
    preprocess: str = "clahe",
    lookback: int = 2,
) -> Dict[str, Any]:
    """Motion from the primary reference to every clip, carried clip to clip.

    Returns ``primary_to_clip`` (undistorted-image homographies, None for a clip that could not be
    linked) and one record per clip. Clip 0 must verify against the primary reference."""
    detector, _ = _make_detector("sift")
    primary_features = _detect_features(primary_und, detector, None)
    first = check_window(primary_und, primary_features, backgrounds_und[0], camera, P, thresholds)
    if first["status"] == NOT_VERIFIED:
        raise BridgeError(
            "the first bridge clip does not match the daylight reference "
            f"({', '.join(first.get('registration_reasons', []))}): start the bridge while it is still light"
        )
    primary_to_clip: List[np.ndarray | None] = [np.asarray(first["reference_to_target"])]
    records: List[Dict[str, Any]] = [_link_record(0, None, first)]
    prepared = [preprocess_image(backgrounds_und[0], preprocess)]
    features: Dict[int, Any] = {}
    linked = [0]
    for i in range(1, len(backgrounds_und)):
        target = preprocess_image(backgrounds_und[i], preprocess)
        prepared.append(target)
        attempts = []
        for j in reversed(linked[-lookback:]):
            if j not in features:
                features[j] = _detect_features(prepared[j], detector, None)
            result = check_window(
                prepared[j], features[j], target, camera, P, thresholds, primary_to_reference=primary_to_clip[j]
            )
            if result["status"] != NOT_VERIFIED:
                primary_to_clip.append(np.asarray(result["reference_to_target"]))
                records.append(_link_record(i, j, result, attempts))
                linked.append(i)
                break
            attempts.append({"from": j, "reasons": result.get("registration_reasons", [])})
        else:
            primary_to_clip.append(None)
            records.append({"clip": i, "linked": False, "attempts": attempts})
    return {"primary_to_clip": primary_to_clip, "links": records}


def _link_record(i: int, j: int | None, result: Mapping[str, Any], attempts: Sequence[Any] = ()) -> Dict[str, Any]:
    record = {
        "clip": i,
        "linked": True,
        "from": "primary_reference" if j is None else j,
        "inliers": result["inliers"],
        "inlier_ratio": result["inlier_ratio"],
        "median_reprojection_px": result["median_reprojection_px"],
        "camera_rotation_deg_from_primary": result["camera_rotation_deg"],
        "covered_area_shift_p90_m_from_primary": result["covered_area_shift_m"]["p90"],
    }
    if attempts:
        record["skipped_attempts"] = list(attempts)
    return record


def chain_error_px(links: Sequence[Mapping[str, Any]], last: int) -> float:
    """Root-sum-square of the link fit errors along the path that reaches clip ``last``."""
    by_clip = {r["clip"]: r for r in links if r.get("linked")}
    total, clip = 0.0, last
    while clip in by_clip:
        record = by_clip[clip]
        total += float(record["median_reprojection_px"]) ** 2
        if record["from"] == "primary_reference":
            break
        clip = int(record["from"])
    return round(float(np.sqrt(total)), 4)


def build_reference(
    ground_path: Path,
    clips: Sequence[Path],
    output_dir: Path,
    *,
    name: str = "floodlights",
    lighting: str = "floodlights",
    thresholds: DriftGateThresholds | None = None,
) -> Dict[str, Any]:
    limits = thresholds or DriftGateThresholds()
    ground = load_ground(ground_path)
    ground_id = ground["ground"].get("ground") or Path(ground_path).stem
    output_dir.mkdir(parents=True, exist_ok=True)
    clips = sorted(Path(c).expanduser() for c in clips)  # spool match ids start with the local start time
    if len(clips) < 2:
        raise BridgeError("a bridge needs at least two clips, from daylight to full floodlight")
    report: Dict[str, Any] = {
        "bridge_version": BRIDGE_VERSION,
        "ground": ground_id,
        "reference_calibration": str(ground["ground"]["reference_calibration"]),
        "name": name,
        "lighting": lighting,
        "preprocess": "clahe",
        "thresholds": asdict(limits),
        "clips": [str(c) for c in clips],
        "cameras": {},
    }
    block: Dict[str, Any] = {
        "name": name,
        "lighting": lighting,
        "recorded_on": date.today().isoformat(),
        "preprocess": "clahe",
        "frames": {},
        "primary_to_reference_rotation": {},
        "bridge_report": f"product_pipeline/calibration/evidence/{ground_id}_{name}_bridge/bridge_report.json",
    }
    for cam in CAMERAS:
        camera = ground["cameras"][cam]
        P = make_image_point_transform("fisheye", dict(camera["intrinsics"])).P
        primary = undistort_image(cv2.imread(str(camera["reference_frame"])), camera["intrinsics"])
        raws = [clip_background(clip_video(c, cam)) for c in clips]
        chain = chain_bridge(primary, [undistort_image(r, camera["intrinsics"]) for r in raws], camera, P, limits)
        last = len(clips) - 1
        H = chain["primary_to_clip"][last]
        cam_report: Dict[str, Any] = {"links": chain["links"], "linked": sum(1 for r in chain["links"] if r["linked"])}
        report["cameras"][cam] = cam_report
        if H is None:
            raise BridgeError(
                f"{cam}: the last clip (the floodlit reference) could not be linked; see the links in the report"
            )
        R = homography_rotation(H, P)
        frame_path = output_dir / f"{ground_id}_{name}_{cam}_reference.png"
        cv2.imwrite(str(frame_path), raws[last])
        overlay = undistort_image(raws[last], camera["intrinsics"])
        field = ground["calibration"]["field"]
        draw_field_grid(overlay, camera["H_ref"] @ np.linalg.inv(H), field, (0, 220, 0), 2)
        cv2.imwrite(str(output_dir / f"{name}_{cam}_grid_overlay.jpg"), overlay, [cv2.IMWRITE_JPEG_QUALITY, 88])
        cam_report.update(
            {
                "reference_frame": frame_path.name,
                "primary_to_reference_rotation": np.round(R, 10).tolist(),
                "camera_rotation_deg_from_primary": chain["links"][last]["camera_rotation_deg_from_primary"],
                "chain_error_px_rss": chain_error_px(chain["links"], last),
            }
        )
        block["frames"][cam] = f"product_pipeline/calibration/reference_frames/{frame_path.name}"
        block["primary_to_reference_rotation"][cam] = cam_report["primary_to_reference_rotation"]
    (output_dir / "bridge_report.json").write_text(json.dumps(report, indent=2) + "\n")
    (output_dir / "extra_reference.yaml").write_text(
        "# Review the grid overlays first. Then copy the reference frames into\n"
        "# product_pipeline/calibration/reference_frames/, the report and overlays into the bridge_report folder,\n"
        "# and add this item to the ground entry's extra_references list.\n"
        + yaml.safe_dump([block], sort_keys=False, width=120)
    )
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ground", type=Path, required=True, help="Ground registry YAML (its primary reference).")
    parser.add_argument(
        "--clips",
        type=Path,
        nargs="+",
        required=True,
        help="Bridge clips in time order: spool match folders from skillytics_ground.bridge (sorted by name).",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--name", default="floodlights")
    parser.add_argument("--lighting", default="floodlights")
    args = parser.parse_args(argv)
    report = build_reference(args.ground, args.clips, args.output_dir, name=args.name, lighting=args.lighting)
    print(
        json.dumps(
            {
                cam: {k: info.get(k) for k in ("linked", "camera_rotation_deg_from_primary", "chain_error_px_rss")}
                for cam, info in report["cameras"].items()
            },
            indent=1,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
