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


def test_ground_job_passes_intrinsics_and_calibration_settings() -> None:
    raw = json.dumps(
        {
            "job_id": "prokick_2026-10-13_18-00-00_abc123",
            "input": {
                "left_video_s3_uri": "s3://data-bucket/matches/prokick/m/video/cam0.mp4",
                "right_video_s3_uri": "s3://data-bucket/matches/prokick/m/video/cam1.mp4",
                "calibration_points_s3_uri": "s3://data-bucket/grounds/prokick/calibration_points.yaml",
                "field_spec_s3_uri": "s3://data-bucket/grounds/prokick/field_spec.yaml",
                "camera_intrinsics_s3_uri": "s3://data-bucket/grounds/prokick/camera_intrinsics.json",
                "right_offset_frames": -2,
            },
            "output": {"s3_uri": "s3://data-bucket/jobs/prokick_m"},
            "settings": {
                "undistort_mode": "fisheye",
                "fisheye_balance": 0.0,
                "session_type": "match",
                "skip_team_detection": True,
                "compute_profile": "gpu",
                "videos": "none",
            },
        }
    )
    job = parse_job_message(raw)
    assert job.inputs.camera_intrinsics_s3_uri.endswith("camera_intrinsics.json")
    argv = build_run_game_argv(
        job=job,
        left_video_path=Path("/tmp/left.mp4"),
        right_video_path=Path("/tmp/right.mp4"),
        calibration_points_path=Path("/tmp/calib.yaml"),
        field_spec_path=Path("/tmp/field.yaml"),
        output_dir=Path("/tmp/out"),
        camera_intrinsics_path=Path("/tmp/camera_intrinsics.json"),
    )
    assert argv[argv.index("--camera-intrinsics") + 1] == "/tmp/camera_intrinsics.json"
    assert argv[argv.index("--undistort-mode") + 1] == "fisheye"
    assert argv[argv.index("--fisheye-balance") + 1] == "0.0"
    assert argv[argv.index("--session-type") + 1] == "match"
    assert argv[argv.index("--right-offset-frames") + 1] == "-2"
    assert "--skip-team-detection" in argv
    assert argv[argv.index("--videos") + 1] == "none"

    # A job without intrinsics or the new settings builds the same argv as before.
    plain = parse_job_message(raw.replace('"camera_intrinsics_s3_uri"', '"unused"'))
    assert plain.inputs.camera_intrinsics_s3_uri == ""


def test_ground_job_with_frame_times_passes_them_to_run_game(tmp_path: Path, monkeypatch) -> None:
    from product_pipeline.api_service import ApiSettings, build_queue_payload

    from product_pipeline import job_worker

    inputs = {
        "left_video_s3_uri": "s3://data-bucket/matches/prokick/m/video/cam0.mp4",
        "right_video_s3_uri": "s3://data-bucket/matches/prokick/m/video/cam1.mp4",
        "calibration_points_s3_uri": "s3://data-bucket/grounds/prokick/calibration_points.yaml",
        "field_spec_s3_uri": "s3://data-bucket/grounds/prokick/field_spec.yaml",
        "frame_times_s3_uri": "s3://data-bucket/matches/prokick/m/video/frame_times.json",
        "right_offset_frames": -1,
    }
    payload = build_queue_payload(ApiSettings(queue_url="q", bucket="data-bucket"), "prokick_m", inputs)
    assert payload["input"]["frame_times_s3_uri"] == inputs["frame_times_s3_uri"]
    job = parse_job_message(json.dumps(payload))
    assert job.inputs.frame_times_s3_uri == inputs["frame_times_s3_uri"]

    class FakeS3:
        def __init__(self) -> None:
            uris = [uri for name, uri in inputs.items() if name.endswith("_s3_uri")]
            self.objects = {uri[len("s3://") :]: uri.encode() for uri in uris}  # each file holds its own URI
            self.puts: list = []

        def download_file(self, Bucket, Key, Filename):
            Path(Filename).write_bytes(self.objects[f"{Bucket}/{Key}"])

        def upload_file(self, Filename, Bucket, Key):
            self.puts.append(Key)

        def put_object(self, Bucket, Key, Body, ContentType=None):
            self.puts.append(Key)

    seen: dict = {}

    def run(argv):
        seen["argv"] = argv
        seen["frame_times"] = Path(argv[argv.index("--frame-times") + 1]).read_bytes()
        return {"counts": {}}

    monkeypatch.setattr(job_worker, "_run_pipeline_from_argv", run)
    job_worker.process_job(job, FakeS3(), tmp_path)
    assert seen["frame_times"] == inputs["frame_times_s3_uri"].encode()  # the downloaded file is passed
    assert seen["argv"][seen["argv"].index("--right-offset-frames") + 1] == "-1"

    # Jobs without frame times (every ground that pairs by the offset) build the same argv as before.
    del inputs["frame_times_s3_uri"]
    plain = parse_job_message(json.dumps(build_queue_payload(ApiSettings(queue_url="q", bucket="b"), "j", inputs)))
    assert plain.inputs.frame_times_s3_uri == ""
    argv = build_run_game_argv(plain, Path("l"), Path("r"), Path("c"), Path("f"), Path("o"))
    assert "--frame-times" not in argv
