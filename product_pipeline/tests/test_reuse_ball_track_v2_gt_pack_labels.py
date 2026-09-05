import json
from pathlib import Path

from product_pipeline.research.reuse_ball_track_v2_gt_pack_labels import reuse_gt_pack_labels


def _write_json(path: Path, payload) -> None:
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_reuse_gt_pack_labels_rewrites_run_artifacts(tmp_path: Path):
    source_manifest = tmp_path / "source_manifest.json"
    _write_json(
        source_manifest,
        {
            "name": "paired_benchmark_v2",
            "benchmark_set": "paired_benchmark_v2",
            "clips": [
                {
                    "clip_id": "anchor_jan19_cam0",
                    "label": "anchor cam0",
                    "camera": "cam0",
                    "scenario": "regression_anchor",
                    "gt_json": "/tmp/original.gt.json",
                    "gt_eval_report_json": "/tmp/original_report.json",
                }
            ],
        },
    )

    manifest = reuse_gt_pack_labels(
        source_manifest_json=source_manifest,
        out_dir=tmp_path / "candidate_gt",
        run_root=tmp_path / "candidate_runs",
        preset="hybrid_moderate",
    )

    clip = manifest["clips"][0]
    assert clip["meta_json"].endswith("candidate_runs/anchor_jan19_cam0/detections_meta_hybrid_moderate.json")
    assert clip["coco_json"].endswith("candidate_runs/anchor_jan19_cam0/detections_coco_hybrid_moderate.json")
    assert Path(manifest["workspace_dir"]).joinpath("manifest.json").exists()
