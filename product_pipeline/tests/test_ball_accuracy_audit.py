from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from product_pipeline.ball_accuracy_audit import (
    bootstrap_accuracy_label_pack,
    choose_diagnostic_offset,
    enrich_bottom_contact_projection,
    offset_sweep,
    select_stratified_frames,
    uncertainty_aware_timeline,
)
from product_pipeline.metric_projection import ImagePointTransform


def _frame(
    frame_index: int,
    xy: tuple[float, float] | None,
    *,
    camera: str,
    source: str = "detection",
    quality: str = "exact",
    clamped: float = 0.0,
    score: float = 0.9,
    track_id: int = 1,
    mode: str = "visible",
) -> dict:
    if xy is None:
        return {"frame_index": frame_index, "camera_id": camera, "ball_detected": False}
    return {
        "frame_index": frame_index,
        "camera_id": camera,
        "ball_detected": True,
        "source": source,
        "projection_quality": quality,
        "projection_clamp_distance_m": clamped,
        "ball_xy_m": list(xy),
        "ball_xy_m_unclamped": list(xy),
        "ball_xy_m_bottom_contact": list(xy),
        "bottom_contact_in_field": True,
        "projection_metric_scale_m_per_px": 0.05,
        "score": score,
        "track_id": track_id,
        "mode": mode,
        "bbox_xyxy": [10.0, 10.0, 20.0, 20.0],
        "center_px": [15.0, 15.0],
    }


def test_offset_sweep_recovers_known_right_shift() -> None:
    left = [_frame(index, (float(index), 0.0), camera="left") for index in range(140)]
    right = [
        _frame(index, (float(index + 2), 0.0), camera="right") for index in range(140)
    ]

    rows = offset_sweep(left, right, offsets=(-2, -1, 0))
    best = choose_diagnostic_offset(rows, rows)

    assert best["offset_frames"] == -2
    assert rows[0]["median"] == 0.0
    assert rows[2]["median"] == 2.0


def test_bottom_contact_projection_keeps_center_and_adds_contact_proxy() -> None:
    tracks = {
        "frames": [
            {
                **_frame(0, (3.0, 3.0), camera="left"),
                "bbox_xyxy": [2.0, 1.0, 4.0, 5.0],
                "projection_input_px": [3.0, 3.0],
            }
        ]
    }

    enrich_bottom_contact_projection(
        tracks,
        np.eye(3, dtype=np.float64),
        ImagePointTransform(mode="none"),
        field_length_m=10.0,
        field_width_m=10.0,
    )

    frame = tracks["frames"][0]
    assert frame["ball_xy_m_unclamped"] == [3.0, 3.0]
    assert frame["ball_xy_m_bottom_contact"] == [3.0, 5.0]
    assert frame["center_to_bottom_contact_delta_m"] == 2.0


def test_uncertainty_fusion_abstains_on_camera_disagreement() -> None:
    left = [
        _frame(0, (0.0, 0.0), camera="left"),
        _frame(1, (1.0, 0.0), camera="left"),
        _frame(2, (2.0, 0.0), camera="left"),
    ]
    right = [
        _frame(0, (0.2, 0.0), camera="right"),
        _frame(1, (10.0, 0.0), camera="right"),
        _frame(2, None, camera="right"),
    ]

    timeline, reasons = uncertainty_aware_timeline(
        left,
        right,
        right_offset_frames=0,
        total_frames=3,
        agreement_gate_m=1.5,
    )

    assert timeline[0]["ball_detected"] is True
    assert timeline[0]["fusion_state"] == "dual_camera_agree"
    assert timeline[1]["ball_detected"] is False
    assert timeline[2]["ball_detected"] is True
    assert timeline[2]["fusion_state"] == "single_camera_trusted"
    assert reasons["ambiguous_camera_disagreement"] == 1


def test_stratified_sampler_is_deterministic_and_unique() -> None:
    left = []
    right = []
    for index in range(180):
        if 60 <= index < 75:
            left.append(_frame(index, None, camera="left"))
            right.append(_frame(index, None, camera="right"))
        elif 90 <= index < 100:
            left.append(_frame(index, (float(index), 0.0), camera="left", quality="unsupported"))
            right.append(_frame(index, (float(index), 0.0), camera="right"))
        else:
            left.append(_frame(index, (float(index), 0.0), camera="left"))
            right.append(
                _frame(
                    index,
                    (float(index) + (2.0 if index % 11 == 0 else 0.2), 0.0),
                    camera="right",
                )
            )
    left[120] = _frame(120, (120.0, 0.0), camera="left", source="prediction")
    left[121] = _frame(121, (121.0, 0.0), camera="left")

    first = select_stratified_frames(
        left,
        right,
        right_offset_frames=0,
        total_frames=180,
        target_count=80,
    )
    second = select_stratified_frames(
        left,
        right,
        right_offset_frames=0,
        total_frames=180,
        target_count=80,
    )

    assert first == second
    assert len(first) == 80
    assert len({sample["left_frame_index"] for sample in first}) == 80
    assert any(sample["primary_stratum"] == "reacquisition" for sample in first)
    assert any(sample["primary_stratum"] == "geometry_risk" for sample in first)


def test_accuracy_pack_is_compatible_with_existing_label_store(tmp_path: Path) -> None:
    frames = [_frame(index, (float(index), 0.0), camera="left") for index in range(3)]
    samples = [
        {
            "sample_id": "game4_t000001",
            "aligned_reference_frame_index": 1,
            "left_frame_index": 1,
            "right_frame_index": 1,
            "primary_stratum": "stable_normal",
            "strata": ["stable_normal"],
        }
    ]

    manifest = bootstrap_accuracy_label_pack(
        samples,
        left_video=Path("/tmp/left.mp4"),
        right_video=Path("/tmp/right.mp4"),
        left_frames=frames,
        right_frames=frames,
        right_offset_frames=0,
        out_dir=tmp_path,
    )

    assert len(manifest["clips"]) == 2
    gt = json.loads((tmp_path / "gt_labels/game4_ball_accuracy_left.gt.json").read_text())
    assert gt["frames"][0]["visibility"] == "todo"
    assert gt["frames"][0]["sample_id"] == "game4_t000001"
    coco = json.loads(
        (tmp_path / "tracker_adapters/game4_ball_accuracy_left.coco.json").read_text()
    )
    assert coco["images"][0]["frame_index"] == 1
    assert coco["annotations"][0]["bbox"] == [10.0, 10.0, 10.0, 10.0]
