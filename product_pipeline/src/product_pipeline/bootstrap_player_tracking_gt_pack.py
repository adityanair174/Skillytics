from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


DEFAULT_BENCHMARK_SET = "player_tracking_v1"
DEFAULT_CAMERAS = ("left", "right")


@dataclass(frozen=True)
class CameraArtifact:
    side: str
    camera: str
    detections_json: Path


def _product_root() -> Path:
    return Path(__file__).resolve().parents[2]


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


def _slug(value: str) -> str:
    normalized = re.sub(r"[^A-Za-z0-9]+", "_", str(value).strip()).strip("_").lower()
    return normalized or "run"


def _load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    if not isinstance(payload, dict):
        raise ValueError(f"JSON payload must be an object: {path}")
    return payload


def _camera_map() -> Dict[str, Tuple[str, str]]:
    return {
        "left": ("cam0", "detections_left_tracks.json"),
        "right": ("cam1", "detections_right_tracks.json"),
    }


def _discover_camera_artifacts(run_dir: Path, cameras: Sequence[str]) -> List[CameraArtifact]:
    camera_map = _camera_map()
    artifacts: List[CameraArtifact] = []
    for raw_camera in cameras:
        side = str(raw_camera).strip().lower()
        if side not in camera_map:
            expected = ", ".join(sorted(camera_map))
            raise ValueError(f"Unknown camera side '{raw_camera}'. Expected one of: {expected}")
        camera, filename = camera_map[side]
        detections_json = run_dir / filename
        if detections_json.exists():
            artifacts.append(
                CameraArtifact(
                    side=side,
                    camera=camera,
                    detections_json=detections_json,
                )
            )

    if not artifacts:
        expected_files = ", ".join(filename for _, filename in camera_map.values())
        raise FileNotFoundError(f"No player tracking detections found under {run_dir}: {expected_files}")
    return artifacts


def _person_tracks(frame: Dict[str, Any]) -> List[Dict[str, Any]]:
    tracks: List[Dict[str, Any]] = []
    for track in frame.get("tracks", []):
        if not isinstance(track, dict):
            continue
        if str(track.get("class_name", "")).lower() != "person":
            continue
        tracks.append(track)
    return tracks


def _frame_count(payload: Dict[str, Any]) -> int:
    video_meta = payload.get("video_meta", {})
    if isinstance(video_meta, dict):
        for key in ("num_frames", "frame_count", "processed_frame_count", "input_frame_count"):
            count = _safe_int(video_meta.get(key), 0)
            if count > 0:
                return count

    frames = payload.get("frames", [])
    if not isinstance(frames, list) or not frames:
        return 0
    frame_indices = [_safe_int(frame.get("frame_index"), -1) for frame in frames if isinstance(frame, dict)]
    if not frame_indices:
        return 0
    max_index = max(frame_indices)
    return max(0, int(max_index) + 1)


def _fps(payload: Dict[str, Any]) -> float:
    video_meta = payload.get("video_meta", {})
    if isinstance(video_meta, dict):
        return _safe_float(video_meta.get("fps"), 30.0)
    return 30.0


def _source_video(payload: Dict[str, Any]) -> str:
    video_meta = payload.get("video_meta", {})
    if not isinstance(video_meta, dict):
        return ""
    for key in ("source_path", "input_video", "video_path"):
        value = str(video_meta.get(key, "")).strip()
        if value:
            return value
    return ""


def _track_id_set(tracks: Sequence[Dict[str, Any]]) -> set[str]:
    ids: set[str] = set()
    for track in tracks:
        raw_id = track.get("local_track_id")
        if raw_id is None:
            raw_id = track.get("track_id")
        track_id = str(raw_id).strip()
        if track_id and track_id != "-1":
            ids.add(track_id)
    return ids


def _top_count_change_events(
    payload: Dict[str, Any],
    *,
    top_k: int,
) -> List[Dict[str, Any]]:
    frames_payload = payload.get("frames", [])
    if not isinstance(frames_payload, list):
        return []

    rows: List[Tuple[int, int, set[str]]] = []
    for frame in frames_payload:
        if not isinstance(frame, dict):
            continue
        frame_index = _safe_int(frame.get("frame_index"), -1)
        if frame_index < 0:
            continue
        tracks = _person_tracks(frame)
        rows.append((frame_index, len(tracks), _track_id_set(tracks)))

    rows.sort(key=lambda item: item[0])
    events: List[Dict[str, Any]] = []
    previous: Optional[Tuple[int, int, set[str]]] = None
    for frame_index, person_count, track_ids in rows:
        if previous is None:
            previous = (frame_index, person_count, track_ids)
            continue
        prev_frame_index, prev_count, prev_track_ids = previous
        count_delta = abs(int(person_count) - int(prev_count))
        track_churn = len(track_ids.symmetric_difference(prev_track_ids))
        score = count_delta * 5 + track_churn
        if score > 0:
            events.append(
                {
                    "frame_index": int(frame_index),
                    "previous_frame_index": int(prev_frame_index),
                    "person_count": int(person_count),
                    "previous_person_count": int(prev_count),
                    "count_delta": int(count_delta),
                    "local_track_churn": int(track_churn),
                    "score": int(score),
                }
            )
        previous = (frame_index, person_count, track_ids)

    events.sort(
        key=lambda row: (
            -int(row["score"]),
            -int(row["count_delta"]),
            int(row["frame_index"]),
        )
    )
    return events[: max(0, int(top_k))]


def _sample_indices(
    *,
    frame_count: int,
    sample_every: int,
    focus_events: Sequence[Dict[str, Any]],
    focus_sample_every: int,
    focus_padding: int,
) -> List[Tuple[int, List[str]]]:
    frame_count = max(0, int(frame_count))
    if frame_count <= 0:
        return []

    sample_every = max(1, int(sample_every))
    focus_sample_every = max(1, int(focus_sample_every))
    focus_padding = max(0, int(focus_padding))
    last_frame = frame_count - 1

    labels_by_frame: Dict[int, List[str]] = {}
    for frame_index in range(0, frame_count, sample_every):
        labels_by_frame.setdefault(frame_index, []).append("sparse_sample")
    labels_by_frame.setdefault(last_frame, []).append("clip_end")

    for rank, event in enumerate(focus_events, start=1):
        event_frame = max(0, min(last_frame, _safe_int(event.get("frame_index"), 0)))
        prev_frame = max(0, min(last_frame, _safe_int(event.get("previous_frame_index"), event_frame)))
        note = f"count_change_focus_top_{rank}"
        start = max(0, min(prev_frame, event_frame) - focus_padding)
        end = min(last_frame, max(prev_frame, event_frame) + focus_padding)
        for frame_index in range(start, end + 1, focus_sample_every):
            labels_by_frame.setdefault(frame_index, []).append(note)
        labels_by_frame.setdefault(prev_frame, []).append(note)
        labels_by_frame.setdefault(event_frame, []).append(note)

    return sorted((int(frame_index), notes) for frame_index, notes in labels_by_frame.items())


def _build_gt_template(
    *,
    clip_id: str,
    label: str,
    camera: str,
    side: str,
    source_video: str,
    detections_json: Path,
    run_dir: Path,
    frame_count: int,
    fps: float,
    focus_events: Sequence[Dict[str, Any]],
    sampled_indices: Sequence[Tuple[int, List[str]]],
) -> Dict[str, Any]:
    return {
        "clip_id": clip_id,
        "label": label,
        "camera": camera,
        "side": side,
        "video": source_video,
        "fps": float(fps),
        "notes": (
            "Replace frame status 'todo' with 'labeled' after adding visible player boxes and stable "
            "gt_id values. Leave uncertain frames as todo."
        ),
        "tracker_artifacts": {
            "run_dir": str(run_dir),
            "detections_json": str(detections_json),
        },
        "tracker_context": {
            "frame_count": int(frame_count),
            "fps": float(fps),
            "suggested_focus_events": list(focus_events),
        },
        "frames": [
            {
                "frame_index": int(frame_index),
                "status": "todo",
                "players": [],
                "notes": ", ".join(notes),
            }
            for frame_index, notes in sampled_indices
        ],
    }


def _write_workspace_readme(
    out_dir: Path,
    manifest_path: Path,
    *,
    benchmark_set: str,
    candidate_id: str,
) -> None:
    product_root = _product_root()
    readme = f"""# Player Tracking GT Pack

This workspace was generated from saved `detections_left_tracks.json` and/or
`detections_right_tracks.json` artifacts.

Benchmark set:
- `{benchmark_set}`

Candidate:
- `{candidate_id}`

## What to do

1. Export review frames from the manifest.
2. Fill the GT label files under `gt_labels/`.
3. Change each labeled frame status from `todo` to `labeled`.
4. Use stable `gt_id` values for the same player across frames.
5. Run the pack evaluator and compare against a frozen baseline before promotion.

## Export Labeling Frames

```bash
cd {product_root}

PYTHONPATH=src /Users/adityanair/Dev/skillytics/.vision/bin/python \\
  -m product_pipeline.export_player_tracking_gt_frames \\
  --manifest-json {manifest_path}
```

## Evaluate

```bash
cd {product_root}

PYTHONPATH=src /Users/adityanair/Dev/skillytics/.vision/bin/python \\
  -m product_pipeline.evaluate_player_tracking_gt_pack \\
  --manifest-json {manifest_path}
```

## Notes

- `sparse_sample` frames give the pack broad coverage.
- `count_change_focus_top_*` frames target abrupt detector count or local-track churn.
- Promotion still requires like-for-like comparison against the same labeled clips.
"""
    (out_dir / "README.md").write_text(readme, encoding="utf-8")


def bootstrap_player_tracking_gt_pack(
    *,
    run_dir: Path,
    out_dir: Path,
    benchmark_set: str = DEFAULT_BENCHMARK_SET,
    candidate_id: Optional[str] = None,
    clip_id_prefix: Optional[str] = None,
    scenario: str = "custom",
    cameras: Sequence[str] = DEFAULT_CAMERAS,
    sample_every: int = 30,
    focus_sample_every: int = 5,
    focus_padding: int = 10,
    top_count_change_count: int = 5,
) -> Dict[str, Any]:
    run_dir = run_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    gt_dir = out_dir / "gt_labels"
    reports_dir = out_dir / "reports"
    gt_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    candidate_id = candidate_id or _slug(run_dir.name)
    clip_prefix = _slug(clip_id_prefix or run_dir.name)
    artifacts = _discover_camera_artifacts(run_dir, cameras=cameras)

    clips_payload: List[Dict[str, Any]] = []
    for artifact in artifacts:
        payload = _load_json(artifact.detections_json)
        frame_count = _frame_count(payload)
        fps = _fps(payload)
        source_video = _source_video(payload)
        focus_events = _top_count_change_events(payload, top_k=top_count_change_count)
        sampled_indices = _sample_indices(
            frame_count=frame_count,
            sample_every=sample_every,
            focus_events=focus_events,
            focus_sample_every=focus_sample_every,
            focus_padding=focus_padding,
        )

        clip_id = f"{clip_prefix}_{artifact.camera}"
        label = f"{clip_prefix} {artifact.camera} ({artifact.side})"
        gt_path = gt_dir / f"{clip_id}.gt.json"
        gt_payload = _build_gt_template(
            clip_id=clip_id,
            label=label,
            camera=artifact.camera,
            side=artifact.side,
            source_video=source_video,
            detections_json=artifact.detections_json,
            run_dir=run_dir,
            frame_count=frame_count,
            fps=fps,
            focus_events=focus_events,
            sampled_indices=sampled_indices,
        )
        gt_path.write_text(json.dumps(gt_payload, indent=2), encoding="utf-8")

        clips_payload.append(
            {
                "clip_id": clip_id,
                "label": label,
                "camera": artifact.camera,
                "side": artifact.side,
                "scenario": str(scenario),
                "run_dir": str(run_dir),
                "video": source_video,
                "detections_json": str(artifact.detections_json),
                "gt_json": str(gt_path),
                "gt_eval_report_json": str(reports_dir / f"{clip_id}.report.json"),
                "frame_count": int(frame_count),
                "fps": float(fps),
                "seeded_frame_entries": int(len(sampled_indices)),
                "focus_events": focus_events,
            }
        )

    manifest = {
        "name": f"player_tracking_gt_pack_{benchmark_set}",
        "benchmark_set": str(benchmark_set),
        "candidate_id": str(candidate_id),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "workspace_dir": str(out_dir),
        "run_dir": str(run_dir),
        "clips": clips_payload,
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    _write_workspace_readme(
        out_dir,
        manifest_path,
        benchmark_set=str(benchmark_set),
        candidate_id=str(candidate_id),
    )
    return manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Bootstrap a lightweight player-tracking GT workspace.")
    parser.add_argument(
        "--run-dir",
        type=Path,
        required=True,
        help="Existing product output run directory containing detections_left/right_tracks.json.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Workspace directory to create. Defaults to <run-dir>/player_tracking_gt.",
    )
    parser.add_argument("--benchmark-set", default=DEFAULT_BENCHMARK_SET, help="Benchmark pack name.")
    parser.add_argument("--candidate-id", default=None, help="Detector/tracker candidate identifier.")
    parser.add_argument("--clip-id-prefix", default=None, help="Clip ID prefix. Defaults to the run dir name.")
    parser.add_argument("--scenario", default="custom", help="Scenario label used in pack grouping.")
    parser.add_argument(
        "--camera",
        action="append",
        choices=sorted(_camera_map()),
        default=None,
        help="Camera side to include. Repeat for multiple. Defaults to all available sides.",
    )
    parser.add_argument("--sample-every", type=int, default=30, help="Sparse label sampling stride in frames.")
    parser.add_argument("--focus-sample-every", type=int, default=5, help="Sampling stride near focus events.")
    parser.add_argument("--focus-padding", type=int, default=10, help="Padding around focus events in frames.")
    parser.add_argument(
        "--top-count-change-count",
        type=int,
        default=5,
        help="Number of largest detector-count/local-track churn events to seed as focus frames.",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    run_dir = args.run_dir
    if not run_dir.exists():
        raise FileNotFoundError(f"Run directory not found: {run_dir}")

    out_dir = args.out_dir or (run_dir / "player_tracking_gt")
    manifest = bootstrap_player_tracking_gt_pack(
        run_dir=run_dir,
        out_dir=out_dir,
        benchmark_set=str(args.benchmark_set),
        candidate_id=args.candidate_id,
        clip_id_prefix=args.clip_id_prefix,
        scenario=str(args.scenario),
        cameras=args.camera or DEFAULT_CAMERAS,
        sample_every=int(args.sample_every),
        focus_sample_every=int(args.focus_sample_every),
        focus_padding=int(args.focus_padding),
        top_count_change_count=int(args.top_count_change_count),
    )

    print("== Player Tracking GT Pack Bootstrap ==")
    print(f"workspace={manifest['workspace_dir']}")
    print(
        f"benchmark_set={manifest['benchmark_set']} "
        f"candidate_id={manifest['candidate_id']} clips={len(manifest['clips'])}"
    )
    for clip in manifest["clips"]:
        print(
            f"{clip['clip_id']}: seeded_frames={clip['seeded_frame_entries']} "
            f"focus_events={len(clip['focus_events'])}"
        )
    print(f"Saved manifest: {Path(manifest['workspace_dir']) / 'manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
