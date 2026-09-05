from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional


def _load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _resolve_artifacts(run_dir: Path, preset: str) -> Dict[str, Path]:
    return {
        "meta_json": run_dir / f"detections_meta_{preset}.json",
        "coco_json": run_dir / f"detections_coco_{preset}.json",
        "benchmark_report_json": run_dir / f"detections_coco_{preset}.benchmark_report.json",
        "annotated_video": run_dir / f"annotated_{preset}.mp4",
    }


def reuse_gt_pack_labels(
    *,
    source_manifest_json: Path,
    out_dir: Path,
    run_root: Path,
    preset: str,
) -> Dict[str, Any]:
    source = _load_json(source_manifest_json)
    clips = source.get("clips", [])
    if not isinstance(clips, list):
        raise ValueError(f"Manifest must contain a 'clips' list: {source_manifest_json}")

    out_dir.mkdir(parents=True, exist_ok=True)
    reports_dir = out_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    reused_clips: List[Dict[str, Any]] = []
    for clip in clips:
        clip_id = str(clip.get("clip_id", "")).strip()
        if not clip_id:
            raise ValueError(f"Clip missing clip_id in {source_manifest_json}")
        run_dir = run_root / clip_id
        artifacts = _resolve_artifacts(run_dir, preset=preset)
        reused = dict(clip)
        reused["run_dir"] = str(run_dir)
        reused["meta_json"] = str(artifacts["meta_json"])
        reused["coco_json"] = str(artifacts["coco_json"])
        reused["benchmark_report_json"] = str(artifacts["benchmark_report_json"])
        reused["annotated_video"] = str(artifacts["annotated_video"])
        reused["gt_eval_report_json"] = str(reports_dir / f"{clip_id}.gt_eval_report.json")
        reused_clips.append(reused)

    manifest = {
        "name": f"{source.get('name', 'ball_track_v2_gt_pack')}_reused",
        "source_manifest_json": str(source_manifest_json),
        "workspace_dir": str(out_dir),
        "benchmark_set": str(source.get("benchmark_set", "")),
        "preset": preset,
        "run_root": str(run_root),
        "clips": reused_clips,
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    readme = f"""# Reused GT Pack Labels

This workspace reuses existing GT label files with a new run root.

- Source manifest: `{source_manifest_json}`
- Run root: `{run_root}`
- Preset: `{preset}`

Use this manifest with `product_pipeline.research.evaluate_ball_track_v2_gt_pack` after producing the candidate tracker outputs.
"""
    (out_dir / "README.md").write_text(readme, encoding="utf-8")
    return manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Reuse GT labels with a different BallTrackV2 run root.")
    parser.add_argument(
        "--source-manifest-json", type=Path, required=True, help="Existing GT pack manifest with labels."
    )
    parser.add_argument("--out-dir", type=Path, required=True, help="Output workspace for the reused manifest.")
    parser.add_argument(
        "--run-root", type=Path, required=True, help="Root directory containing candidate clip run folders."
    )
    parser.add_argument("--preset", default="hybrid_moderate", help="Preset suffix used by the candidate run outputs.")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.source_manifest_json.exists():
        raise FileNotFoundError(f"Source manifest not found: {args.source_manifest_json}")

    manifest = reuse_gt_pack_labels(
        source_manifest_json=args.source_manifest_json,
        out_dir=args.out_dir,
        run_root=args.run_root,
        preset=args.preset,
    )
    print("== Reuse GT Pack Labels ==")
    print(f"workspace={manifest['workspace_dir']} clips={len(manifest['clips'])} run_root={manifest['run_root']}")
    print(f"Saved manifest: {Path(manifest['workspace_dir']) / 'manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
