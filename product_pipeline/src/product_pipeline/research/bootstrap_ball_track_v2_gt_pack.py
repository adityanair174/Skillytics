from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

DEFAULT_BENCHMARK_SET = "paired_benchmark_v2"


@dataclass(frozen=True)
class ClipSpec:
    clip_id: str
    label: str
    camera: str
    scenario: str
    run_dir: Path
    input_video: Optional[Path] = None


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _product_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _default_game_data_root() -> Path:
    return Path.home() / "Desktop" / "Footy-videos-Adi" / "Game Data"


def validated_set_v1_clip_specs() -> List[ClipSpec]:
    repo_root = _repo_root()
    base = repo_root / "data_output" / "ball_track_v2_runs"
    return [
        ClipSpec(
            clip_id="cam1_canonical_jan19",
            label="cam1 canonical Jan 19",
            camera="cam1",
            scenario="canonical",
            run_dir=base / "cam1" / "cam1_2026-01-19_18-59-13_105_150_direction_sweep",
        ),
        ClipSpec(
            clip_id="cam1_hard_jan30",
            label="cam1 hard Jan 30",
            camera="cam1",
            scenario="hard",
            run_dir=base / "cam1" / "cam1_2026-01-30_12-53-15_trim_35m30s_36m15s_direction_sweep",
        ),
        ClipSpec(
            clip_id="cam0_paired_jan19",
            label="cam0 paired Jan 19",
            camera="cam0",
            scenario="paired",
            run_dir=base / "cam0" / "cam0_2026-01-19_18-59-13_105_150_direction_sweep",
        ),
    ]


def paired_benchmark_v2_clip_specs() -> List[ClipSpec]:
    repo_root = _repo_root()
    video_root = repo_root / "data" / "test_videos" / "paired_benchmark_v2"
    run_root = repo_root / "data_output" / "ball_track_v2_runs" / "paired_benchmark_v2"
    return [
        ClipSpec(
            clip_id="anchor_jan19_cam0",
            label="Jan 19 anchor 105-150 cam0",
            camera="cam0",
            scenario="regression_anchor",
            run_dir=run_root / "anchor_jan19_cam0",
            input_video=video_root / "anchor_jan19_cam0.mp4",
        ),
        ClipSpec(
            clip_id="anchor_jan19_cam1",
            label="Jan 19 anchor 105-150 cam1",
            camera="cam1",
            scenario="regression_anchor",
            run_dir=run_root / "anchor_jan19_cam1",
            input_video=video_root / "anchor_jan19_cam1.mp4",
        ),
        ClipSpec(
            clip_id="jan19_g2_cam0",
            label="Jan 19 Game 2 trim cam0",
            camera="cam0",
            scenario="same_family_holdout",
            run_dir=run_root / "jan19_g2_cam0",
            input_video=video_root / "jan19_g2_cam0.mp4",
        ),
        ClipSpec(
            clip_id="jan19_g2_cam1",
            label="Jan 19 Game 2 trim cam1",
            camera="cam1",
            scenario="same_family_holdout",
            run_dir=run_root / "jan19_g2_cam1",
            input_video=video_root / "jan19_g2_cam1.mp4",
        ),
        ClipSpec(
            clip_id="qf1_cam0",
            label="Pro Kick QF-1 trim cam0",
            camera="cam0",
            scenario="daylight_holdout",
            run_dir=run_root / "qf1_cam0",
            input_video=video_root / "qf1_cam0.mp4",
        ),
        ClipSpec(
            clip_id="qf1_cam1",
            label="Pro Kick QF-1 trim cam1",
            camera="cam1",
            scenario="daylight_holdout",
            run_dir=run_root / "qf1_cam1",
            input_video=video_root / "qf1_cam1.mp4",
        ),
        ClipSpec(
            clip_id="prokick_game1_cam0",
            label="Pro Kick Game1 trim cam0",
            camera="cam0",
            scenario="daylight_holdout",
            run_dir=run_root / "prokick_game1_cam0",
            input_video=video_root / "prokick_game1_cam0.mp4",
        ),
        ClipSpec(
            clip_id="prokick_game1_cam1",
            label="Pro Kick Game1 trim cam1",
            camera="cam1",
            scenario="daylight_holdout",
            run_dir=run_root / "prokick_game1_cam1",
            input_video=video_root / "prokick_game1_cam1.mp4",
        ),
        ClipSpec(
            clip_id="night_cam0",
            label="Night Game trim cam0",
            camera="cam0",
            scenario="night_domain",
            run_dir=run_root / "night_cam0",
            input_video=video_root / "night_cam0.mp4",
        ),
        ClipSpec(
            clip_id="night_cam1",
            label="Night Game trim cam1",
            camera="cam1",
            scenario="night_domain",
            run_dir=run_root / "night_cam1",
            input_video=video_root / "night_cam1.mp4",
        ),
    ]


def highres_ball_benchmark_v1_clip_specs() -> List[ClipSpec]:
    repo_root = _repo_root()
    video_root = Path.home() / "Desktop" / "Footy-videos-Adi" / "test_videos" / "highres_ball_benchmark_v1"
    run_root = repo_root / "data_output" / "ball_track_v2_runs" / "highres_ball_benchmark_v1"
    return [
        ClipSpec(
            clip_id="highres_cam0_cone_fp_3m11",
            label="High-res cam0 cone false-positive stress 3:11",
            camera="cam0",
            scenario="cone_false_positive_stress",
            run_dir=run_root / "highres_cam0_cone_fp_3m11",
            input_video=video_root / "highres_cam0_cone_fp_3m11.mp4",
        ),
        ClipSpec(
            clip_id="highres_cam1_cone_fp_3m11",
            label="High-res cam1 cone false-positive stress 3:11",
            camera="cam1",
            scenario="cone_false_positive_stress",
            run_dir=run_root / "highres_cam1_cone_fp_3m11",
            input_video=video_root / "highres_cam1_cone_fp_3m11.mp4",
        ),
        ClipSpec(
            clip_id="highres_cam0_far_clean_6m29",
            label="High-res cam0 far clean ball 6:29",
            camera="cam0",
            scenario="far_clean",
            run_dir=run_root / "highres_cam0_far_clean_6m29",
            input_video=video_root / "highres_cam0_far_clean_6m29.mp4",
        ),
        ClipSpec(
            clip_id="highres_cam1_far_clean_6m29",
            label="High-res cam1 far clean ball 6:29",
            camera="cam1",
            scenario="far_clean",
            run_dir=run_root / "highres_cam1_far_clean_6m29",
            input_video=video_root / "highres_cam1_far_clean_6m29.mp4",
        ),
        ClipSpec(
            clip_id="highres_cam0_far_clutter_7m14",
            label="High-res cam0 far clutter ball 7:14",
            camera="cam0",
            scenario="far_clutter",
            run_dir=run_root / "highres_cam0_far_clutter_7m14",
            input_video=video_root / "highres_cam0_far_clutter_7m14.mp4",
        ),
        ClipSpec(
            clip_id="highres_cam1_far_clutter_7m14",
            label="High-res cam1 far clutter ball 7:14",
            camera="cam1",
            scenario="far_clutter",
            run_dir=run_root / "highres_cam1_far_clutter_7m14",
            input_video=video_root / "highres_cam1_far_clutter_7m14.mp4",
        ),
    ]


def benchmark_set_names() -> List[str]:
    return [
        "highres_ball_benchmark_v1",
        "paired_benchmark_v2",
        "validated_set_v1",
    ]


def clip_specs_for_benchmark(benchmark_set: str) -> List[ClipSpec]:
    normalized = str(benchmark_set).strip().lower()
    if normalized == "highres_ball_benchmark_v1":
        return highres_ball_benchmark_v1_clip_specs()
    if normalized == "paired_benchmark_v2":
        return paired_benchmark_v2_clip_specs()
    if normalized == "validated_set_v1":
        return validated_set_v1_clip_specs()
    raise ValueError(
        f"Unknown benchmark set '{benchmark_set}'. Expected one of: {', '.join(sorted(benchmark_set_names()))}"
    )


def default_clip_specs() -> List[ClipSpec]:
    return clip_specs_for_benchmark(DEFAULT_BENCHMARK_SET)


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _resolve_run_artifacts(run_dir: Path, preset: str) -> Dict[str, Path]:
    meta_json = run_dir / f"detections_meta_{preset}.json"
    coco_json = run_dir / f"detections_coco_{preset}.json"
    benchmark_report_json = run_dir / f"detections_coco_{preset}.benchmark_report.json"
    annotated_video = run_dir / f"annotated_{preset}.mp4"
    missing = [path for path in (meta_json, coco_json) if not path.exists()]
    if missing:
        missing_text = ", ".join(str(path) for path in missing)
        raise FileNotFoundError(f"Missing tracker artifacts under {run_dir}: {missing_text}")
    return {
        "meta_json": meta_json,
        "coco_json": coco_json,
        "benchmark_report_json": benchmark_report_json,
        "annotated_video": annotated_video,
    }


def _top_no_ball_gaps(coco_json: Path, fps: float, top_k: int) -> List[Dict[str, Any]]:
    coco = _load_json(coco_json)
    images = sorted(
        coco.get("images", []),
        key=lambda row: (
            _safe_int(row.get("frame_index"), _safe_int(row.get("id"), 0)),
            _safe_int(row.get("id"), 0),
        ),
    )
    if not images:
        return []

    image_id_to_frame = {
        _safe_int(image.get("id"), -1): _safe_int(image.get("frame_index"), idx) for idx, image in enumerate(images)
    }
    frames_with_ball = {
        image_id_to_frame[_safe_int(ann.get("image_id"), -1)]
        for ann in coco.get("annotations", [])
        if _safe_int(ann.get("image_id"), -1) in image_id_to_frame
    }

    ordered_frames = [image_id_to_frame[_safe_int(image.get("id"), -1)] for image in images]
    gaps: List[Dict[str, Any]] = []
    run_start: Optional[int] = None
    run_end: Optional[int] = None
    for frame_index in ordered_frames:
        if frame_index not in frames_with_ball:
            if run_start is None:
                run_start = frame_index
            run_end = frame_index
            continue
        if run_start is None or run_end is None:
            continue
        length = run_end - run_start + 1
        gaps.append(
            {
                "start_frame_index": int(run_start),
                "end_frame_index": int(run_end),
                "length_frames": int(length),
                "start_sec": float(run_start / fps) if fps > 0 else 0.0,
                "end_sec": float(run_end / fps) if fps > 0 else 0.0,
                "duration_sec": float(length / fps) if fps > 0 else 0.0,
            }
        )
        run_start = None
        run_end = None

    if run_start is not None and run_end is not None:
        length = run_end - run_start + 1
        gaps.append(
            {
                "start_frame_index": int(run_start),
                "end_frame_index": int(run_end),
                "length_frames": int(length),
                "start_sec": float(run_start / fps) if fps > 0 else 0.0,
                "end_sec": float(run_end / fps) if fps > 0 else 0.0,
                "duration_sec": float(length / fps) if fps > 0 else 0.0,
            }
        )

    gaps.sort(key=lambda row: (-int(row["length_frames"]), int(row["start_frame_index"])))
    return gaps[: max(0, int(top_k))]


def _sample_indices(
    frame_count: int,
    sparse_every: int,
    focus_windows: Sequence[Dict[str, Any]],
    focus_every: int,
    focus_padding: int,
) -> List[Tuple[int, List[str]]]:
    sparse_every = max(1, int(sparse_every))
    focus_every = max(1, int(focus_every))
    focus_padding = max(0, int(focus_padding))

    labels_by_frame: Dict[int, List[str]] = {}
    for frame_index in range(0, max(0, int(frame_count)), sparse_every):
        labels_by_frame.setdefault(frame_index, []).append("sparse_sample")

    for rank, window in enumerate(focus_windows, start=1):
        start = max(0, int(window["start_frame_index"]) - focus_padding)
        end = min(max(0, int(frame_count) - 1), int(window["end_frame_index"]) + focus_padding)
        note = f"focus_window_top_{rank}"
        for frame_index in range(start, end + 1, focus_every):
            labels_by_frame.setdefault(frame_index, []).append(note)
        labels_by_frame.setdefault(int(window["start_frame_index"]), []).append(note)
        labels_by_frame.setdefault(int(window["end_frame_index"]), []).append(note)

    return sorted((int(frame_index), notes) for frame_index, notes in labels_by_frame.items())


def _build_gt_template(
    *,
    clip_id: str,
    label: str,
    input_video: Path,
    frame_count: int,
    fps: float,
    meta_json: Path,
    coco_json: Path,
    benchmark_report_json: Path,
    annotated_video: Path,
    focus_windows: Sequence[Dict[str, Any]],
    sampled_indices: Sequence[Tuple[int, List[str]]],
) -> Dict[str, Any]:
    return {
        "clip_id": clip_id,
        "label": label,
        "video": str(input_video),
        "notes": "Replace 'todo' with visible / occluded / out_of_frame. Add bbox_xyxy on visible frames when box-quality metrics matter.",
        "tracker_artifacts": {
            "meta_json": str(meta_json),
            "coco_json": str(coco_json),
            "benchmark_report_json": str(benchmark_report_json),
            "annotated_video": str(annotated_video),
        },
        "tracker_context": {
            "processed_frame_count": int(frame_count),
            "fps": float(fps),
            "suggested_focus_windows": list(focus_windows),
        },
        "frames": [
            {
                "frame_index": int(frame_index),
                "visibility": "todo",
                "notes": ", ".join(notes),
            }
            for frame_index, notes in sampled_indices
        ],
    }


def _write_workspace_readme(
    out_dir: Path,
    manifest_path: Path,
    benchmark_set: str,
    clip_specs: Sequence[ClipSpec],
) -> None:
    product_root = _product_root()
    clip_lines = "\n".join(f"- `{spec.clip_id}`: {spec.label}" for spec in clip_specs)
    readme = f"""# BallTrackV2 GT Pack

This workspace was generated from the validated `hybrid_moderate` runs.

Benchmark set:
- `{benchmark_set}`

Clips:
{clip_lines}

## What to do

1. Fill the GT label files under `gt_labels/`.
2. Replace `todo` with `visible`, `occluded`, or `out_of_frame`.
3. Optionally add `bbox_xyxy` on visible frames when you want IoU metrics.
4. Run the pack evaluator.

## Evaluate the whole pack

```bash
cd {product_root}

PYTHONPATH=src /Users/adityanair/Dev/skillytics/.vision/bin/python -m product_pipeline.research.evaluate_ball_track_v2_gt_pack \\
  --manifest-json {manifest_path}
```

## Notes

- `focus_window_top_*` frames come from the longest current tracker no-ball gaps.
- `sparse_sample` frames are evenly spaced across the clip to give a lightweight baseline label set.
- Use the saved annotated videos in the source run folders to review the predicted behavior while labeling.
"""
    (out_dir / "README.md").write_text(readme, encoding="utf-8")


def bootstrap_gt_pack(
    *,
    out_dir: Path,
    preset: str,
    benchmark_set: str = "custom",
    clip_specs: Sequence[ClipSpec],
    sample_every: int,
    focus_sample_every: int,
    focus_padding: int,
    top_gap_count: int,
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    gt_dir = out_dir / "gt_labels"
    reports_dir = out_dir / "reports"
    gt_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    clips_payload: List[Dict[str, Any]] = []
    for spec in clip_specs:
        artifacts = _resolve_run_artifacts(spec.run_dir, preset=preset)
        meta = _load_json(artifacts["meta_json"])
        frame_count = _safe_int(meta.get("processed_frame_count"), _safe_int(meta.get("input_frame_count"), 0))
        fps = _safe_float(meta.get("fps"), 30.0)
        focus_windows = _top_no_ball_gaps(artifacts["coco_json"], fps=fps, top_k=top_gap_count)
        sampled_indices = _sample_indices(
            frame_count=frame_count,
            sparse_every=sample_every,
            focus_windows=focus_windows,
            focus_every=focus_sample_every,
            focus_padding=focus_padding,
        )
        gt_path = gt_dir / f"{spec.clip_id}.gt.json"
        resolved_input_video = (
            Path(str(meta.get("input_video", ""))) if meta.get("input_video") else spec.input_video or Path("")
        )
        gt_payload = _build_gt_template(
            clip_id=spec.clip_id,
            label=spec.label,
            input_video=resolved_input_video,
            frame_count=frame_count,
            fps=fps,
            meta_json=artifacts["meta_json"],
            coco_json=artifacts["coco_json"],
            benchmark_report_json=artifacts["benchmark_report_json"],
            annotated_video=artifacts["annotated_video"],
            focus_windows=focus_windows,
            sampled_indices=sampled_indices,
        )
        gt_path.write_text(json.dumps(gt_payload, indent=2), encoding="utf-8")
        clips_payload.append(
            {
                "clip_id": spec.clip_id,
                "label": spec.label,
                "camera": spec.camera,
                "scenario": spec.scenario,
                "run_dir": str(spec.run_dir),
                "expected_input_video": str(spec.input_video) if spec.input_video is not None else "",
                "input_video": str(resolved_input_video),
                "meta_json": str(artifacts["meta_json"]),
                "coco_json": str(artifacts["coco_json"]),
                "benchmark_report_json": str(artifacts["benchmark_report_json"]),
                "annotated_video": str(artifacts["annotated_video"]),
                "gt_json": str(gt_path),
                "gt_eval_report_json": str(reports_dir / f"{spec.clip_id}.gt_eval_report.json"),
                "focus_windows": focus_windows,
                "seeded_frame_entries": int(len(sampled_indices)),
            }
        )

    manifest = {
        "name": f"ball_track_v2_gt_pack_{benchmark_set}",
        "benchmark_set": benchmark_set,
        "preset": preset,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "workspace_dir": str(out_dir),
        "product_root": str(_product_root()),
        "clips": clips_payload,
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    _write_workspace_readme(out_dir, manifest_path, benchmark_set=benchmark_set, clip_specs=clip_specs)
    return manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Bootstrap a lightweight BallTrackV2 GT labeling workspace.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Workspace directory to create.")
    parser.add_argument("--preset", default="hybrid_moderate", help="Tracker preset artifact suffix to use.")
    parser.add_argument(
        "--benchmark-set",
        default=DEFAULT_BENCHMARK_SET,
        choices=benchmark_set_names(),
        help="Named GT benchmark set to bootstrap when custom run dirs are not supplied.",
    )
    parser.add_argument("--sample-every", type=int, default=30, help="Global sparse label sampling stride in frames.")
    parser.add_argument("--focus-sample-every", type=int, default=5, help="Sampling stride inside focus windows.")
    parser.add_argument("--focus-padding", type=int, default=10, help="Extra padding around focus windows in frames.")
    parser.add_argument(
        "--top-gap-count", type=int, default=3, help="Number of longest tracker no-ball gaps to seed as focus windows."
    )
    parser.add_argument(
        "--run-dir",
        action="append",
        default=[],
        help="Optional custom run directory. Repeat to override the named benchmark set.",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.run_dir:
        benchmark_set = "custom"
        clip_specs = [
            ClipSpec(
                clip_id=Path(run_dir).name,
                label=Path(run_dir).name,
                camera="unknown",
                scenario="custom",
                run_dir=Path(run_dir),
            )
            for run_dir in args.run_dir
        ]
    else:
        benchmark_set = args.benchmark_set
        clip_specs = clip_specs_for_benchmark(benchmark_set)

    manifest = bootstrap_gt_pack(
        out_dir=args.out_dir,
        preset=args.preset,
        benchmark_set=benchmark_set,
        clip_specs=clip_specs,
        sample_every=args.sample_every,
        focus_sample_every=args.focus_sample_every,
        focus_padding=args.focus_padding,
        top_gap_count=args.top_gap_count,
    )

    print("== BallTrackV2 GT Pack Bootstrap ==")
    print(f"workspace={manifest['workspace_dir']}")
    print(f"benchmark_set={manifest['benchmark_set']} clips={len(manifest['clips'])} preset={manifest['preset']}")
    for clip in manifest["clips"]:
        print(
            f"{clip['clip_id']}: seeded_frames={clip['seeded_frame_entries']} "
            f"focus_windows={len(clip['focus_windows'])}"
        )
    print(f"Saved manifest: {Path(manifest['workspace_dir']) / 'manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
