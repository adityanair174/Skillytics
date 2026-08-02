import json
from io import BytesIO

import pytest
from product_pipeline.api_server import create_app
from product_pipeline.api_service import (
    ApiSettings,
    build_queue_payload,
    build_upload_targets,
    enqueue_job,
    output_s3_uri,
    presign_upload_targets,
    read_job_status_bundle,
    read_job_status_bundle_from_output_uri,
    write_job_status,
    write_queued_status,
)


class FakeS3Client:
    def __init__(self) -> None:
        self.objects: dict[tuple[str, str], bytes] = {}
        self.presigned_requests: list[dict] = []
        self.list_requests: list[dict] = []

    def generate_presigned_url(self, client_method: str, Params: dict, ExpiresIn: int) -> str:
        bucket = Params["Bucket"]
        key = Params["Key"]
        self.presigned_requests.append({"method": client_method, "bucket": bucket, "key": key, "expires_in": ExpiresIn})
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
        self.list_requests.append({"bucket": Bucket, "prefix": Prefix})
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


def _put_completed_outputs(s3: FakeS3Client, *, manifest: dict) -> None:
    s3.put_object(
        Bucket="demo-bucket",
        Key="jobs/game_002/outputs/run_manifest.json",
        Body=json.dumps(manifest).encode("utf-8"),
        ContentType="application/json",
    )
    for name, body, content_type in (
        ("post_game_report.json", b'{"report_scope":{}}', "application/json"),
        ("player_metrics.json", b"[]", "application/json"),
        ("field_map_timeline.json", b'{"frames":[]}', "application/json"),
        ("field_map_overlay.mp4", b"\x00\x00\x00\x00", "video/mp4"),
    ):
        s3.put_object(
            Bucket="demo-bucket",
            Key=f"jobs/game_002/outputs/{name}",
            Body=body,
            ContentType=content_type,
        )
    s3.put_object(
        Bucket="demo-bucket",
        Key="jobs/game_002/outputs/debug/post_game_report.json",
        Body=b'{"unsafe":"duplicate basename"}',
        ContentType="application/json",
    )


def test_status_bundle_defaults_to_customer_catalog() -> None:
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
    write_job_status(
        s3_client=s3,
        bucket=settings.bucket,
        key="jobs/game_002/job_status.json",
        payload={
            "job_id": job_id,
            "status": "SUCCEEDED",
            "updated_at_utc": "2026-08-02T00:00:00+00:00",
            "detail": {
                "message": "Pipeline complete.",
                "counts": {"player_metrics_rows": 3},
                "uploaded_outputs": ["s3://demo-bucket/jobs/game_002/outputs/player_metrics.json"],
                "queue_url": "https://sqs.example/internal",
            },
        },
    )

    report_path = "/worker/outputs/post_game_report.json"
    _put_completed_outputs(
        s3,
        manifest={
            "counts": {"player_metrics_rows": 3},
            "artifact_access": {
                "policy_version": "artifact_access/1.0.0",
                "default_scope": "operator_only",
                "operator_artifacts": {"player_metrics_json": "/worker/outputs/player_metrics.json"},
                "customer_artifacts": {"post_game_report_json": report_path},
                "sharing_allowed": True,
                "reason_codes": [],
            },
        },
    )

    bundle = read_job_status_bundle(
        s3_client=s3,
        settings=settings,
        job_id=job_id,
        include_download_urls=True,
    )
    assert bundle is not None
    assert bundle["status"] == "SUCCEEDED"
    assert bundle["output_s3_uri"] == output_s3_uri(settings, job_id)
    assert bundle["artifact_audience"] == "customer"
    assert bundle["detail"] == {
        "message": "Pipeline complete.",
        "counts": {"player_metrics_rows": 3},
    }
    assert [row["key"] for row in bundle["artifacts"]] == ["jobs/game_002/outputs/post_game_report.json"]
    assert [request["key"] for request in s3.presigned_requests] == ["jobs/game_002/outputs/post_game_report.json"]
    assert "counts" not in bundle["manifest"]
    assert bundle["manifest"]["artifact_access"]["customer_artifacts"] == {
        "post_game_report_json": "post_game_report.json"
    }

    operator_bundle = read_job_status_bundle(
        s3_client=s3,
        settings=settings,
        job_id=job_id,
        artifact_audience="operator",
        include_download_urls=True,
    )
    assert operator_bundle is not None
    assert operator_bundle["manifest"]["counts"]["player_metrics_rows"] == 3
    assert operator_bundle["detail"]["uploaded_outputs"] == [
        "s3://demo-bucket/jobs/game_002/outputs/player_metrics.json"
    ]
    assert operator_bundle["detail"]["queue_url"] == "https://sqs.example/internal"
    assert {
        "field_map_timeline.json",
        "field_map_overlay.mp4",
        "player_metrics.json",
        "post_game_report.json",
        "run_manifest.json",
    }.issubset({row["name"] for row in operator_bundle["artifacts"]})

    custom_bundle = read_job_status_bundle_from_output_uri(
        s3_client=s3,
        output_s3_uri="s3://demo-bucket/jobs/game_002",
        artifact_audience="customer",
        include_download_urls=True,
    )
    assert custom_bundle is not None
    assert custom_bundle["status"] == "SUCCEEDED"
    assert "uploaded_outputs" not in custom_bundle["detail"]
    assert [row["key"] for row in custom_bundle["artifacts"]] == ["jobs/game_002/outputs/post_game_report.json"]


@pytest.mark.parametrize("status", ["QUEUED", "RUNNING", "FAILED"])
def test_customer_catalog_waits_for_success_even_when_stale_outputs_exist(status: str) -> None:
    settings = ApiSettings(
        queue_url="https://sqs.us-east-1.amazonaws.com/123/jobs",
        bucket="demo-bucket",
        region="us-east-1",
    )
    s3 = FakeS3Client()
    write_job_status(
        s3_client=s3,
        bucket=settings.bucket,
        key="jobs/game_002/job_status.json",
        payload={
            "job_id": "game_002",
            "status": status,
            "updated_at_utc": "2026-08-02T00:00:00+00:00",
            "detail": {"queue_url": "internal", "error": "/private/worker/trace"},
        },
    )
    _put_completed_outputs(
        s3,
        manifest={
            "artifact_access": {
                "policy_version": "artifact_access/1.0.0",
                "default_scope": "operator_only",
                "operator_artifacts": {"player_metrics_json": "/worker/outputs/player_metrics.json"},
                "customer_artifacts": {"post_game_report_json": "/worker/outputs/post_game_report.json"},
                "sharing_allowed": True,
                "reason_codes": [],
            }
        },
    )

    customer = read_job_status_bundle(s3_client=s3, settings=settings, job_id="game_002")

    assert customer is not None
    assert customer["status"] == status
    assert customer["detail"] == {}
    assert customer["artifacts"] == []
    assert customer["manifest"]["artifact_access"]["customer_artifacts"] == {}
    assert s3.list_requests == []
    assert s3.presigned_requests == []

    operator = read_job_status_bundle(
        s3_client=s3,
        settings=settings,
        job_id="game_002",
        artifact_audience="operator",
    )
    assert operator is not None
    assert operator["artifacts"]


def test_customer_catalog_fails_closed_for_legacy_manifest() -> None:
    settings = ApiSettings(
        queue_url="https://sqs.us-east-1.amazonaws.com/123/jobs",
        bucket="demo-bucket",
        region="us-east-1",
    )
    s3 = FakeS3Client()
    write_queued_status(s3_client=s3, settings=settings, job_id="game_002", detail={})
    _put_completed_outputs(s3, manifest={"counts": {"player_metrics_rows": 3}})

    customer = read_job_status_bundle(s3_client=s3, settings=settings, job_id="game_002")
    assert customer is not None
    assert customer["artifacts"] == []
    assert customer["manifest"] is None
    assert s3.presigned_requests == []
    assert s3.list_requests == []

    operator = read_job_status_bundle(
        s3_client=s3,
        settings=settings,
        job_id="game_002",
        artifact_audience="operator",
    )
    assert operator is not None
    assert operator["manifest"]["counts"]["player_metrics_rows"] == 3
    assert operator["artifacts"]


def test_customer_catalog_is_empty_when_sharing_is_denied() -> None:
    settings = ApiSettings(
        queue_url="https://sqs.us-east-1.amazonaws.com/123/jobs",
        bucket="demo-bucket",
        region="us-east-1",
    )
    s3 = FakeS3Client()
    write_queued_status(s3_client=s3, settings=settings, job_id="game_002", detail={})
    _put_completed_outputs(
        s3,
        manifest={
            "artifact_access": {
                "policy_version": "artifact_access/1.0.0",
                "default_scope": "operator_only",
                "operator_artifacts": {"player_metrics_json": "/worker/outputs/player_metrics.json"},
                # Even an inconsistent catalog cannot override the report verdict.
                "customer_artifacts": {"post_game_report_json": "/worker/outputs/post_game_report.json"},
                "sharing_allowed": False,
                "reason_codes": ["prototype_contract_not_customer_export"],
            }
        },
    )

    customer = read_job_status_bundle(s3_client=s3, settings=settings, job_id="game_002")
    assert customer is not None
    assert customer["artifacts"] == []
    assert customer["manifest"]["artifact_access"]["sharing_allowed"] is False
    assert customer["manifest"]["artifact_access"]["customer_artifacts"] == {}
    assert "operator_artifacts" not in customer["manifest"]["artifact_access"]
    assert s3.presigned_requests == []
    assert s3.list_requests == []


def test_api_rejects_unsupported_artifact_audience() -> None:
    from fastapi.testclient import TestClient

    settings = ApiSettings(
        queue_url="https://sqs.us-east-1.amazonaws.com/123/jobs",
        bucket="demo-bucket",
        region="us-east-1",
    )
    client = TestClient(create_app(settings=settings, s3_client=FakeS3Client(), sqs_client=FakeSQSClient()))

    response = client.get("/v1/jobs/game_002", params={"artifact_audience": "admin"})

    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"][-1] == "artifact_audience"
