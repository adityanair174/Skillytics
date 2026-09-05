import json
from pathlib import Path

from product_pipeline.research.bootstrap_ball_track_v2_gt_pack import (
    DEFAULT_BENCHMARK_SET,
    ClipSpec,
    bootstrap_gt_pack,
    clip_specs_for_benchmark,
    default_clip_specs,
)


def _write_json(path: Path, payload) -> None:
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_bootstrap_gt_pack_creates_manifest_and_todo_labels(tmp_path: Path):
    run_dir = tmp_path / "cam1_clip_run"
    run_dir.mkdir(parents=True)
    _write_json(
        run_dir / "detections_meta_hybrid_moderate.json",
        {
            "input_video": "/tmp/cam1_clip.mp4",
            "processed_frame_count": 120,
            "fps": 30.0,
        },
    )
    _write_json(
        run_dir / "detections_coco_hybrid_moderate.json",
        {
            "images": [{"id": idx + 1, "frame_index": idx} for idx in range(120)],
            "annotations": [
                {"image_id": idx + 1, "bbox": [10, 10, 8, 8], "score": 0.8, "track_id": 100001}
                for idx in range(0, 120, 3)
            ],
        },
    )
    _write_json(
        run_dir / "detections_coco_hybrid_moderate.benchmark_report.json",
        {
            "frame_metrics": {"coverage_ratio": 0.33},
        },
    )
    (run_dir / "annotated_hybrid_moderate.mp4").write_bytes(b"")

    out_dir = tmp_path / "gt_pack"
    manifest = bootstrap_gt_pack(
        out_dir=out_dir,
        preset="hybrid_moderate",
        clip_specs=[
            ClipSpec(
                clip_id="cam1_clip",
                label="cam1 clip",
                camera="cam1",
                scenario="canonical",
                run_dir=run_dir,
            )
        ],
        sample_every=30,
        focus_sample_every=10,
        focus_padding=5,
        top_gap_count=2,
    )

    manifest_path = out_dir / "manifest.json"
    gt_path = out_dir / "gt_labels" / "cam1_clip.gt.json"
    assert manifest_path.exists()
    assert gt_path.exists()
    assert manifest["clips"][0]["clip_id"] == "cam1_clip"

    gt_payload = json.loads(gt_path.read_text(encoding="utf-8"))
    assert gt_payload["clip_id"] == "cam1_clip"
    assert gt_payload["frames"]
    assert gt_payload["frames"][0]["visibility"] == "todo"
    assert "tracker_artifacts" in gt_payload


def test_default_clip_specs_switch_to_paired_benchmark_v2():
    specs = default_clip_specs()

    assert DEFAULT_BENCHMARK_SET == "paired_benchmark_v2"
    assert len(specs) == 10
    assert [spec.clip_id for spec in specs[:2]] == ["anchor_jan19_cam0", "anchor_jan19_cam1"]
    assert specs[-1].clip_id == "night_cam1"


def test_clip_specs_for_benchmark_keeps_legacy_set_available():
    specs = clip_specs_for_benchmark("validated_set_v1")

    assert len(specs) == 3
    assert specs[0].clip_id == "cam1_canonical_jan19"


def test_clip_specs_for_highres_ball_benchmark_v1():
    specs = clip_specs_for_benchmark("highres_ball_benchmark_v1")

    assert len(specs) == 6
    assert [spec.clip_id for spec in specs[:2]] == [
        "highres_cam0_cone_fp_3m11",
        "highres_cam1_cone_fp_3m11",
    ]
    assert specs[-1].clip_id == "highres_cam1_far_clutter_7m14"
    assert {spec.scenario for spec in specs} == {
        "cone_false_positive_stress",
        "far_clean",
        "far_clutter",
    }
