from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from product_pipeline.research.calibration_comparison import build_parser, run_comparison


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _write_text(path: Path, content: str) -> None:
    path.write_text(content, encoding="utf-8")


def _write_video(path: Path) -> None:
    fourcc = getattr(cv2, "VideoWriter_fourcc")(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, 5.0, (320, 180))
    assert writer.isOpened()
    for idx in range(2):
        frame = np.zeros((180, 320, 3), dtype=np.uint8)
        frame[:, :] = (10 + idx * 20, 40, 70)
        cv2.putText(frame, f"f{idx}", (20, 90), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        writer.write(frame)
    writer.release()


def test_compare_calibration_projection_writes_outputs_for_saved_detections(tmp_path: Path) -> None:
    field_spec_path = tmp_path / "field.yaml"
    _write_text(
        field_spec_path,
        "length_m: 10.0\nwidth_m: 5.0\n",
    )

    calibration_dir = tmp_path / "runtime_calibration"
    calibration_dir.mkdir()
    runtime_calibration_path = calibration_dir / "calibration_undistorted_8pt.yaml"
    _write_text(
        runtime_calibration_path,
        """
left_camera:
  image_points:
    - [0.0, 0.0]
    - [100.0, 0.0]
    - [100.0, 50.0]
    - [0.0, 50.0]
  field_points_m:
    - [0.0, 0.0]
    - [10.0, 0.0]
    - [10.0, 5.0]
    - [0.0, 5.0]
right_camera:
  image_points:
    - [0.0, 0.0]
    - [100.0, 0.0]
    - [100.0, 50.0]
    - [0.0, 50.0]
  field_points_m:
    - [0.0, 0.0]
    - [10.0, 0.0]
    - [10.0, 5.0]
    - [0.0, 5.0]
""".strip()
        + "\n",
    )
    _write_json(
        calibration_dir / "camera_intrinsics.json",
        {
            "left_camera": {
                "K": [[100.0, 0.0, 50.0], [0.0, 100.0, 25.0], [0.0, 0.0, 1.0]],
                "dist": [0.0, 0.0, 0.0, 0.0, 0.0],
                "image_size_px": {"width_px": 320, "height_px": 180},
            },
            "right_camera": {
                "K": [[100.0, 0.0, 50.0], [0.0, 100.0, 25.0], [0.0, 0.0, 1.0]],
                "dist": [0.0, 0.0, 0.0, 0.0, 0.0],
                "image_size_px": {"width_px": 320, "height_px": 180},
            },
        },
    )

    manual_dir = tmp_path / "manual"
    manual_dir.mkdir()
    _write_text(
        manual_dir / "clicked_points_cam0_manual.csv",
        "ConeID,WorldX_m,WorldY_m,PixelX,PixelY\nA,0,0,0,0\nB,10,0,100,0\nC,10,5,100,50\nD,0,5,0,50\n",
    )
    _write_text(
        manual_dir / "clicked_points_cam1_manual.csv",
        "ConeID,WorldX_m,WorldY_m,PixelX,PixelY\nA,0,0,0,0\nB,10,0,100,0\nC,10,5,100,50\nD,0,5,0,50\n",
    )
    _write_json(
        manual_dir / "calibration_cam0.json",
        {
            "clicked_points_path": str(manual_dir / "clicked_points_cam0_manual.csv"),
            "homography_image_to_field": [[0.1, 0.0, 0.5], [0.0, 0.1, 0.0], [0.0, 0.0, 1.0]],
        },
    )
    _write_json(
        manual_dir / "calibration_cam1.json",
        {
            "clicked_points_path": str(manual_dir / "clicked_points_cam1_manual.csv"),
            "homography_image_to_field": [[0.1, 0.0, 0.25], [0.0, 0.1, 0.0], [0.0, 0.0, 1.0]],
        },
    )
    _write_json(
        manual_dir / "representative_cam0_manifest.json",
        {"camera": "cam0", "coordinate_space": "fisheye_undistorted_balance_0.000"},
    )
    _write_json(
        manual_dir / "representative_cam1_manifest.json",
        {"camera": "cam1", "coordinate_space": "fisheye_undistorted_balance_0.000"},
    )
    _write_json(
        tmp_path / "camera_intrinsics_fisheye_candidate.json",
        {
            "image_size_px": {"width_px": 320, "height_px": 180},
            "left_camera": {
                "K": [[100.0, 0.0, 50.0], [0.0, 100.0, 25.0], [0.0, 0.0, 1.0]],
                "D": [0.0, 0.0, 0.0, 0.0],
                "newK_by_balance": {"0.0": [[100.0, 0.0, 50.0], [0.0, 100.0, 25.0], [0.0, 0.0, 1.0]]},
            },
            "right_camera": {
                "K": [[100.0, 0.0, 50.0], [0.0, 100.0, 25.0], [0.0, 0.0, 1.0]],
                "D": [0.0, 0.0, 0.0, 0.0],
                "newK_by_balance": {"0.0": [[100.0, 0.0, 50.0], [0.0, 100.0, 25.0], [0.0, 0.0, 1.0]]},
            },
            "selected_balance": 0.0,
        },
    )

    left_video = tmp_path / "left.mp4"
    right_video = tmp_path / "right.mp4"
    _write_video(left_video)
    _write_video(right_video)

    left_detections = {
        "camera_id": "left",
        "video_meta": {"source_path": str(left_video), "fps": 5.0, "width": 320, "height": 180, "num_frames": 2},
        "frames": [
            {
                "frame_index": 0,
                "timestamp_s": 0.0,
                "tracks": [
                    {
                        "local_track_id": 1,
                        "class_name": "person",
                        "score": 0.9,
                        "bbox_xyxy": [40.0, 20.0, 60.0, 40.0],
                        "bottom_center_px": [50.0, 40.0],
                        "field_xy_m": None,
                        "global_player_id": None,
                    }
                ],
            }
        ],
    }
    right_detections = {
        "camera_id": "right",
        "video_meta": {"source_path": str(right_video), "fps": 5.0, "width": 320, "height": 180, "num_frames": 2},
        "frames": [
            {
                "frame_index": 0,
                "timestamp_s": 0.0,
                "tracks": [
                    {
                        "local_track_id": 2,
                        "class_name": "person",
                        "score": 0.85,
                        "bbox_xyxy": [140.0, 20.0, 160.0, 40.0],
                        "bottom_center_px": [150.0, 40.0],
                        "field_xy_m": None,
                        "global_player_id": None,
                    }
                ],
            }
        ],
    }
    left_detections_path = tmp_path / "detections_left_tracks.json"
    right_detections_path = tmp_path / "detections_right_tracks.json"
    _write_json(left_detections_path, left_detections)
    _write_json(right_detections_path, right_detections)

    out_dir = tmp_path / "comparison_out"
    parser = build_parser()
    args = parser.parse_args(
        [
            "--left-detections",
            str(left_detections_path),
            "--right-detections",
            str(right_detections_path),
            "--left-video",
            str(left_video),
            "--right-video",
            str(right_video),
            "--runtime-calibration",
            str(runtime_calibration_path),
            "--field-spec",
            str(field_spec_path),
            "--manual-left-calibration-json",
            str(manual_dir / "calibration_cam0.json"),
            "--manual-right-calibration-json",
            str(manual_dir / "calibration_cam1.json"),
            "--manual-fisheye-intrinsics",
            str(tmp_path / "camera_intrinsics_fisheye_candidate.json"),
            "--max-frames",
            "1",
            "--overlay-frame-index",
            "0",
            "--output-dir",
            str(out_dir),
        ]
    )

    summary = run_comparison(args)

    assert summary["path_a"]["raw_detection_points_transformed_before_homography"] is True
    assert summary["path_b"]["raw_detection_points_transformed_before_homography"] is True
    assert summary["path_b"]["coordinate_space_by_camera"]["left_camera"] == "fisheye_undistorted_balance_0.000"
    assert summary["comparison"]["overall"]["person_track_count"] == 2
    assert (out_dir / "comparison_summary.json").exists()
    assert (out_dir / "comparison_report.md").exists()
    assert (out_dir / "cam0_projection_comparison.csv").exists()
    assert (out_dir / "cam1_projection_comparison.csv").exists()
    assert (out_dir / "visual_overlay_cam0_ab.png").exists()
    assert (out_dir / "visual_overlay_cam1_ab.png").exists()
