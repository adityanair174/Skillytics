from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional


def _load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    if not isinstance(payload, dict):
        raise ValueError(f"JSON payload must be an object: {path}")
    return payload


def _side_for_clip(clip: Dict[str, Any]) -> str:
    side = str(clip.get("side", "")).strip().lower()
    if side in {"left", "right"}:
        return side

    camera = str(clip.get("camera", "")).strip().lower()
    if camera == "cam0":
        return "left"
    if camera == "cam1":
        return "right"

    detections_json = str(clip.get("detections_json", "")).lower()
    if "detections_left_tracks" in detections_json:
        return "left"
    if "detections_right_tracks" in detections_json:
        return "right"

    raise ValueError(
        f"Cannot infer camera side for clip_id={clip.get('clip_id', '')!r}. "
        "Expected side=left/right or camera=cam0/cam1."
    )


def _detections_path_for_side(run_dir: Path, side: str) -> Path:
    if side == "left":
        return run_dir / "detections_left_tracks.json"
    if side == "right":
        return run_dir / "detections_right_tracks.json"
    raise ValueError(f"Unknown side '{side}'.")


def reuse_player_tracking_gt_pack_labels(
    *,
    source_manifest_json: Path,
    out_dir: Path,
    candidate_run_dir: Path,
    candidate_id: str,
    require_detections: bool = False,
) -> Dict[str, Any]:
    source = _load_json(source_manifest_json)
    clips = source.get("clips", [])
    if not isinstance(clips, list):
        raise ValueError(f"Manifest must contain a 'clips' list: {source_manifest_json}")

    out_dir.mkdir(parents=True, exist_ok=True)
    reports_dir = out_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    reused_clips: List[Dict[str, Any]] = []
    missing_detections: List[Dict[str, str]] = []
    for clip in clips:
        if not isinstance(clip, dict):
            continue
        clip_id = str(clip.get("clip_id", "")).strip()
        if not clip_id:
            raise ValueError(f"Clip missing clip_id in {source_manifest_json}")

        side = _side_for_clip(clip)
        detections_json = _detections_path_for_side(candidate_run_dir, side)
        if not detections_json.exists():
            missing_detections.append(
                {
                    "clip_id": clip_id,
                    "side": side,
                    "detections_json": str(detections_json),
                }
            )

        reused = dict(clip)
        reused["candidate_id"] = str(candidate_id)
        reused["source_manifest_json"] = str(source_manifest_json)
        reused["source_detections_json"] = str(clip.get("detections_json", ""))
        reused["run_dir"] = str(candidate_run_dir)
        reused["side"] = side
        reused["detections_json"] = str(detections_json)
        reused["gt_eval_report_json"] = str(reports_dir / f"{clip_id}.report.json")
        reused_clips.append(reused)

    if require_detections and missing_detections:
        missing_text = ", ".join(row["detections_json"] for row in missing_detections)
        raise FileNotFoundError(f"Missing candidate detections: {missing_text}")

    manifest = {
        "name": f"{source.get('name', 'player_tracking_gt_pack')}_reused",
        "source_manifest_json": str(source_manifest_json),
        "source_candidate_id": str(source.get("candidate_id", "")),
        "workspace_dir": str(out_dir),
        "benchmark_set": str(source.get("benchmark_set", "player_tracking_v1")),
        "candidate_id": str(candidate_id),
        "candidate_run_dir": str(candidate_run_dir),
        "missing_detections": missing_detections,
        "clips": reused_clips,
        "notes": {
            "scope": "Reuse existing player GT labels against a new two-camera candidate run.",
            "like_for_like": (
                "Clip IDs and gt_json paths are preserved so candidate summaries can be compared "
                "against the source pack."
            ),
        },
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    readme = f"""# Reused Player Tracking GT Pack

This workspace reuses existing player GT label files with a new candidate run.

- Source manifest: `{source_manifest_json}`
- Candidate run: `{candidate_run_dir}`
- Candidate ID: `{candidate_id}`

Evaluate this manifest with:

```bash
PYTHONPATH=src /Users/adityanair/Dev/skillytics/.vision/bin/python \\
  -m product_pipeline.evaluate_player_tracking_gt_pack \\
  --manifest-json {manifest_path}
```

Then compare the candidate summary against the source/baseline summary with:

```bash
PYTHONPATH=src /Users/adityanair/Dev/skillytics/.vision/bin/python \\
  -m product_pipeline.compare_player_tracking_gt_pack_summaries \\
  --baseline-summary-json /abs/path/baseline_summary.json \\
  --candidate-summary-json /abs/path/candidate_summary.json
```
"""
    (out_dir / "README.md").write_text(readme, encoding="utf-8")
    return manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Reuse player GT labels with a different two-camera product run."
    )
    parser.add_argument("--source-manifest-json", type=Path, required=True, help="Existing player GT pack manifest.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output workspace for the reused manifest.")
    parser.add_argument(
        "--candidate-run-dir",
        type=Path,
        required=True,
        help="Candidate output run directory containing detections_left/right_tracks.json.",
    )
    parser.add_argument("--candidate-id", required=True, help="Detector/tracker candidate identifier.")
    parser.add_argument(
        "--require-detections",
        action="store_true",
        help="Fail if candidate detections are not present yet.",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.source_manifest_json.exists():
        raise FileNotFoundError(f"Source manifest not found: {args.source_manifest_json}")
    if not args.candidate_run_dir.exists():
        raise FileNotFoundError(f"Candidate run directory not found: {args.candidate_run_dir}")

    manifest = reuse_player_tracking_gt_pack_labels(
        source_manifest_json=args.source_manifest_json,
        out_dir=args.out_dir,
        candidate_run_dir=args.candidate_run_dir,
        candidate_id=str(args.candidate_id),
        require_detections=bool(args.require_detections),
    )

    print("== Reuse Player Tracking GT Pack Labels ==")
    print(
        f"workspace={manifest['workspace_dir']} "
        f"clips={len(manifest['clips'])} "
        f"candidate_id={manifest['candidate_id']}"
    )
    if manifest["missing_detections"]:
        print(f"missing_detections={len(manifest['missing_detections'])}")
    print(f"Saved manifest: {Path(manifest['workspace_dir']) / 'manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
