import json
from io import BytesIO

from product_pipeline.api_service import (
    ApiSettings,
    build_queue_payload,
    build_upload_targets,
    enqueue_job,
    output_s3_uri,
    presign_upload_targets,
    read_job_status_bundle,
    read_job_status_bundle_from_output_uri,
    write_queued_status,
)


class FakeS3Client:
    def __init__(self) -> None:
        self.objects: dict[tuple[str, str], bytes] = {}

    def generate_presigned_url(self, client_method: str, Params: dict, ExpiresIn: int) -> str:
        bucket = Params["Bucket"]
        key = Params["Key"]
        return f"https://fake-s3.local/{client_method}/{bucket}/{key}?exp={ExpiresIn}"

    def put_object(self, Bucket: str, Key: str, Body: bytes, ContentType: str) -> None:
        self.objects[(Bucket, Key)] = bytes(Body)

    def get_object(self, Bucket: str, Key: str) -> dict:
        if (Bucket, Key) not in self.objects:
            err = Exception("NoSuchKey")
            setattr(err, "response", {"Error": {"Code": "NoSuchKey"}})
            raise err
        return {"Body": BytesIO(self.objects[(Bucket, Key)])}

    def list_objects_v2(self, Bucket: str, Prefix: str) -> dict:
        contents = [
            {"Key": key} for (bucket, key) in self.objects.keys() if bucket == Bucket and key.startswith(Prefix)
        ]
        return {"Contents": contents}


class FakeSQSClient:
    def __init__(self) -> None:
        self.sent: list[dict] = []

    def send_message(self, QueueUrl: str, MessageBody: str) -> dict:
        self.sent.append({"queue_url": QueueUrl, "body": MessageBody})
        return {"MessageId": f"msg-{len(self.sent)}"}


def test_presign_and_enqueue_contract() -> None:
    settings = ApiSettings(
        queue_url="https://sqs.us-east-1.amazonaws.com/123/jobs",
        bucket="demo-bucket",
        region="us-east-1",
    )
    s3 = FakeS3Client()
    sqs = FakeSQSClient()

    targets = build_upload_targets(
        settings=settings,
        job_id="game_001",
        file_names={
            "left_video": "left.mp4",
            "right_video": "right.mp4",
            "calibration_points": "calibration_points.yaml",
            "field_spec": "field_spec.yaml",
        },
        content_types={
            "left_video": "video/mp4",
            "right_video": "video/mp4",
            "calibration_points": "application/x-yaml",
            "field_spec": "application/x-yaml",
        },
    )
    signed = presign_upload_targets(s3_client=s3, settings=settings, targets=targets)
    assert signed["left_video"]["s3_uri"] == "s3://demo-bucket/uploads/game_001/left/left.mp4"
    assert signed["left_video"]["upload_url"].startswith("https://fake-s3.local/put_object/")

    payload = build_queue_payload(
        settings=settings,
        job_id="game_001",
        input_payload={
            "left_video_s3_uri": signed["left_video"]["s3_uri"],
            "right_video_s3_uri": signed["right_video"]["s3_uri"],
            "calibration_points_s3_uri": signed["calibration_points"]["s3_uri"],
            "field_spec_s3_uri": signed["field_spec"]["s3_uri"],
            "right_offset_frames": 5,
        },
        run_settings={"detection_mode": "mock"},
    )
    msg_id = enqueue_job(sqs_client=sqs, queue_url=settings.queue_url, payload=payload)
    assert msg_id == "msg-1"
    assert sqs.sent


def test_status_bundle_reads_outputs_and_manifest() -> None:
    settings = ApiSettings(
        queue_url="https://sqs.us-east-1.amazonaws.com/123/jobs",
        bucket="demo-bucket",
        region="us-east-1",
    )
    s3 = FakeS3Client()
    job_id = "game_002"

    status_uri = write_queued_status(
        s3_client=s3,
        settings=settings,
        job_id=job_id,
        detail={"queue_message_id": "msg-22"},
    )
    assert status_uri.endswith("/jobs/game_002/job_status.json")

    manifest_key = "jobs/game_002/outputs/run_manifest.json"
    s3.put_object(
        Bucket="demo-bucket",
        Key=manifest_key,
        Body=json.dumps({"counts": {"player_metrics_rows": 3}}).encode("utf-8"),
        ContentType="application/json",
    )
    s3.put_object(
        Bucket="demo-bucket",
        Key="jobs/game_002/outputs/player_metrics.json",
        Body=b"[]",
        ContentType="application/json",
    )
    s3.put_object(
        Bucket="demo-bucket",
        Key="jobs/game_002/outputs/field_map_timeline.json",
        Body=b'{"frames":[]}',
        ContentType="application/json",
    )
    s3.put_object(
        Bucket="demo-bucket",
        Key="jobs/game_002/outputs/field_map_overlay.mp4",
        Body=b"\x00\x00\x00\x00",
        ContentType="video/mp4",
    )

    bundle = read_job_status_bundle(
        s3_client=s3,
        settings=settings,
        job_id=job_id,
        include_download_urls=True,
    )
    assert bundle is not None
    assert bundle["status"] == "QUEUED"
    assert bundle["output_s3_uri"] == output_s3_uri(settings, job_id)
    assert bundle["manifest"]["counts"]["player_metrics_rows"] == 3
    assert len(bundle["artifacts"]) >= 2
    artifact_names = {row["name"] for row in bundle["artifacts"]}
    assert "field_map_timeline.json" in artifact_names
    assert "field_map_overlay.mp4" in artifact_names

    custom_bundle = read_job_status_bundle_from_output_uri(
        s3_client=s3,
        output_s3_uri="s3://demo-bucket/jobs/game_002",
        include_download_urls=True,
    )
    assert custom_bundle is not None
    assert custom_bundle["status"] == "QUEUED"
