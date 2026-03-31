import json
from pathlib import Path

from product_pipeline.job_worker import build_run_game_argv, parse_job_message, parse_s3_uri


def test_parse_s3_uri() -> None:
    bucket, key = parse_s3_uri("s3://demo-bucket/jobs/abc/input/left.mp4")
    assert bucket == "demo-bucket"
    assert key == "jobs/abc/input/left.mp4"


def test_parse_job_message_and_build_argv() -> None:
    raw = json.dumps(
        {
            "job_id": "game_001",
            "input": {
                "left_video_s3_uri": "s3://data-bucket/in/left.mp4",
                "right_video_s3_uri": "s3://data-bucket/in/right.mp4",
                "calibration_points_s3_uri": "s3://data-bucket/in/calib.yaml",
                "field_spec_s3_uri": "s3://data-bucket/in/field.yaml",
                "right_offset_frames": 3,
            },
            "output": {
                "s3_uri": "s3://data-bucket/jobs/game_001",
            },
            "settings": {
                "detection_mode": "mock",
                "gap_fill_max_frames": 45,
                "field_map_trail_frames": 30,
                "class_filter": ["person", "sports ball"],
            },
        }
    )

    job = parse_job_message(raw)
    assert job.job_id == "game_001"
    assert job.output.bucket == "data-bucket"
    assert job.output.prefix == "jobs/game_001"

    argv = build_run_game_argv(
        job=job,
        left_video_path=Path("/tmp/left.mp4"),
        right_video_path=Path("/tmp/right.mp4"),
        calibration_points_path=Path("/tmp/calib.yaml"),
        field_spec_path=Path("/tmp/field.yaml"),
        output_dir=Path("/tmp/out"),
    )

    assert "--right-offset-frames" in argv
    assert "3" in argv
    assert "--detection-mode" in argv
    assert "mock" in argv
    assert "--gap-fill-max-frames" in argv
    assert "--field-map-trail-frames" in argv
    assert "--class-filter" in argv
