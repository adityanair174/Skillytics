from __future__ import annotations

import json
import os
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List

from .job_worker import parse_s3_uri


@dataclass(frozen=True)
class ApiSettings:
    queue_url: str
    bucket: str
    region: str = "us-east-1"
    uploads_prefix: str = "uploads"
    jobs_prefix: str = "jobs"
    presign_expiry_seconds: int = 3600

    @classmethod
    def from_env(cls) -> "ApiSettings":
        queue_url = os.getenv("PRODUCT_PIPELINE_QUEUE_URL", "").strip()
        bucket = os.getenv("PRODUCT_PIPELINE_BUCKET", "").strip()
        if not queue_url:
            raise ValueError("PRODUCT_PIPELINE_QUEUE_URL is required")
        if not bucket:
            raise ValueError("PRODUCT_PIPELINE_BUCKET is required")

        region = os.getenv("AWS_REGION", os.getenv("AWS_DEFAULT_REGION", "us-east-1")).strip() or "us-east-1"
        uploads_prefix = os.getenv("PRODUCT_PIPELINE_UPLOADS_PREFIX", "uploads").strip() or "uploads"
        jobs_prefix = os.getenv("PRODUCT_PIPELINE_JOBS_PREFIX", "jobs").strip() or "jobs"
        presign_expiry_seconds = int(os.getenv("PRODUCT_PIPELINE_PRESIGN_EXPIRY_SECONDS", "3600"))
        return cls(
            queue_url=queue_url,
            bucket=bucket,
            region=region,
            uploads_prefix=uploads_prefix,
            jobs_prefix=jobs_prefix,
            presign_expiry_seconds=presign_expiry_seconds,
        )


def generate_job_id(prefix: str = "game") -> str:
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    token = uuid.uuid4().hex[:8]
    return f"{prefix}_{ts}_{token}"


def _sanitize_filename(name: str, default: str) -> str:
    raw = str(name or "").strip()
    base = Path(raw).name
    return base if base else default


def job_prefix(settings: ApiSettings, job_id: str) -> str:
    return f"{settings.jobs_prefix.rstrip('/')}/{job_id}"


def output_s3_uri(settings: ApiSettings, job_id: str) -> str:
    return f"s3://{settings.bucket}/{job_prefix(settings, job_id)}"


def status_s3_uri(settings: ApiSettings, job_id: str) -> str:
    return f"{output_s3_uri(settings, job_id)}/job_status.json"


def build_upload_targets(
    settings: ApiSettings,
    job_id: str,
    file_names: Dict[str, str],
    content_types: Dict[str, str],
) -> Dict[str, Dict[str, str]]:
    left_name = _sanitize_filename(file_names.get("left_video", ""), "left.mp4")
    right_name = _sanitize_filename(file_names.get("right_video", ""), "right.mp4")
    calib_name = _sanitize_filename(file_names.get("calibration_points", ""), "calibration_points.yaml")
    field_name = _sanitize_filename(file_names.get("field_spec", ""), "field_spec.yaml")

    keys = {
        "left_video": f"{settings.uploads_prefix.rstrip('/')}/{job_id}/left/{left_name}",
        "right_video": f"{settings.uploads_prefix.rstrip('/')}/{job_id}/right/{right_name}",
        "calibration_points": f"{settings.uploads_prefix.rstrip('/')}/{job_id}/calibration/{calib_name}",
        "field_spec": f"{settings.uploads_prefix.rstrip('/')}/{job_id}/field/{field_name}",
    }

    targets: Dict[str, Dict[str, str]] = {}
    for label, key in keys.items():
        ct = str(content_types.get(label, "application/octet-stream"))
        targets[label] = {
            "bucket": settings.bucket,
            "key": key,
            "content_type": ct,
            "s3_uri": f"s3://{settings.bucket}/{key}",
        }
    return targets


def presign_upload_targets(
    s3_client: Any,
    settings: ApiSettings,
    targets: Dict[str, Dict[str, str]],
) -> Dict[str, Dict[str, str]]:
    out: Dict[str, Dict[str, str]] = {}
    for label, item in targets.items():
        params = {"Bucket": item["bucket"], "Key": item["key"], "ContentType": item["content_type"]}
        upload_url = s3_client.generate_presigned_url(
            "put_object",
            Params=params,
            ExpiresIn=int(settings.presign_expiry_seconds),
        )
        row = dict(item)
        row["upload_url"] = str(upload_url)
        out[label] = row
    return out


def build_queue_payload(
    settings: ApiSettings,
    job_id: str,
    input_payload: Dict[str, Any],
    run_settings: Dict[str, Any] | None = None,
    output_uri: str | None = None,
) -> Dict[str, Any]:
    effective_output_uri = str(output_uri or output_s3_uri(settings, job_id))
    return {
        "job_id": job_id,
        "input": {
            "left_video_s3_uri": str(input_payload["left_video_s3_uri"]),
            "right_video_s3_uri": str(input_payload["right_video_s3_uri"]),
            "calibration_points_s3_uri": str(input_payload["calibration_points_s3_uri"]),
            "field_spec_s3_uri": str(input_payload["field_spec_s3_uri"]),
            "right_offset_frames": int(input_payload.get("right_offset_frames", 0)),
        },
        "output": {"s3_uri": effective_output_uri},
        "settings": dict(run_settings or {}),
    }


def enqueue_job(sqs_client: Any, queue_url: str, payload: Dict[str, Any]) -> str:
    response = sqs_client.send_message(
        QueueUrl=queue_url,
        MessageBody=json.dumps(payload),
    )
    return str(response.get("MessageId", ""))


def write_job_status(
    s3_client: Any,
    bucket: str,
    key: str,
    payload: Dict[str, Any],
) -> None:
    s3_client.put_object(
        Bucket=bucket,
        Key=key,
        Body=json.dumps(payload, indent=2).encode("utf-8"),
        ContentType="application/json",
    )


def write_queued_status(
    s3_client: Any,
    settings: ApiSettings,
    job_id: str,
    detail: Dict[str, Any],
) -> str:
    key = f"{job_prefix(settings, job_id)}/job_status.json"
    payload = {
        "job_id": job_id,
        "status": "QUEUED",
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "detail": detail,
    }
    write_job_status(s3_client=s3_client, bucket=settings.bucket, key=key, payload=payload)
    return f"s3://{settings.bucket}/{key}"


def _read_json_object(s3_client: Any, bucket: str, key: str) -> Dict[str, Any] | None:
    try:
        obj = s3_client.get_object(Bucket=bucket, Key=key)
    except Exception as exc:
        code = None
        if hasattr(exc, "response"):
            code = (exc.response or {}).get("Error", {}).get("Code")
        if code in {"NoSuchKey", "404", "NotFound"}:
            return None
        raise

    body = obj.get("Body")
    if body is None:
        return None
    if hasattr(body, "read"):
        raw = body.read()
    elif isinstance(body, (bytes, bytearray)):
        raw = bytes(body)
    elif isinstance(body, BytesIO):
        raw = body.getvalue()
    else:
        raw = str(body).encode("utf-8")
    text = raw.decode("utf-8") if isinstance(raw, (bytes, bytearray)) else str(raw)
    data = json.loads(text)
    return data if isinstance(data, dict) else None


def list_output_artifacts(
    s3_client: Any,
    settings: ApiSettings,
    job_id: str,
    include_download_urls: bool = True,
) -> List[Dict[str, str]]:
    prefix = f"{job_prefix(settings, job_id)}/outputs/"
    response = s3_client.list_objects_v2(Bucket=settings.bucket, Prefix=prefix)
    out: List[Dict[str, str]] = []
    for obj in response.get("Contents", []):
        key = str(obj.get("Key", ""))
        if not key or key.endswith("/"):
            continue
        name = key.split("/")[-1]
        row: Dict[str, str] = {
            "name": name,
            "key": key,
            "s3_uri": f"s3://{settings.bucket}/{key}",
        }
        if include_download_urls:
            row["download_url"] = s3_client.generate_presigned_url(
                "get_object",
                Params={"Bucket": settings.bucket, "Key": key},
                ExpiresIn=int(settings.presign_expiry_seconds),
            )
        out.append(row)
    return sorted(out, key=lambda x: x["name"])


def read_job_status_bundle(
    s3_client: Any,
    settings: ApiSettings,
    job_id: str,
    include_download_urls: bool = True,
) -> Dict[str, Any] | None:
    status_key = f"{job_prefix(settings, job_id)}/job_status.json"
    status = _read_json_object(s3_client, settings.bucket, status_key)
    if status is None:
        return None

    manifest_key = f"{job_prefix(settings, job_id)}/outputs/run_manifest.json"
    manifest = _read_json_object(s3_client, settings.bucket, manifest_key)

    return {
        "job_id": job_id,
        "status": status.get("status"),
        "updated_at_utc": status.get("updated_at_utc"),
        "detail": status.get("detail", {}),
        "status_s3_uri": f"s3://{settings.bucket}/{status_key}",
        "output_s3_uri": output_s3_uri(settings, job_id),
        "artifacts": list_output_artifacts(
            s3_client=s3_client,
            settings=settings,
            job_id=job_id,
            include_download_urls=include_download_urls,
        ),
        "manifest": manifest,
    }


def parse_output_uri(output_s3_uri: str) -> tuple[str, str]:
    return parse_s3_uri(output_s3_uri)


def read_job_status_bundle_from_output_uri(
    s3_client: Any,
    output_s3_uri: str,
    presign_expiry_seconds: int = 3600,
    include_download_urls: bool = True,
) -> Dict[str, Any] | None:
    bucket, prefix = parse_output_uri(output_s3_uri)
    prefix = prefix.rstrip("/")
    status_key = f"{prefix}/job_status.json"
    status = _read_json_object(s3_client, bucket, status_key)
    if status is None:
        return None

    manifest_key = f"{prefix}/outputs/run_manifest.json"
    manifest = _read_json_object(s3_client, bucket, manifest_key)

    list_response = s3_client.list_objects_v2(Bucket=bucket, Prefix=f"{prefix}/outputs/")
    artifacts: List[Dict[str, str]] = []
    for obj in list_response.get("Contents", []):
        key = str(obj.get("Key", ""))
        if not key or key.endswith("/"):
            continue
        row: Dict[str, str] = {
            "name": key.split("/")[-1],
            "key": key,
            "s3_uri": f"s3://{bucket}/{key}",
        }
        if include_download_urls:
            row["download_url"] = s3_client.generate_presigned_url(
                "get_object",
                Params={"Bucket": bucket, "Key": key},
                ExpiresIn=int(presign_expiry_seconds),
            )
        artifacts.append(row)

    return {
        "job_id": status.get("job_id"),
        "status": status.get("status"),
        "updated_at_utc": status.get("updated_at_utc"),
        "detail": status.get("detail", {}),
        "status_s3_uri": f"s3://{bucket}/{status_key}",
        "output_s3_uri": f"s3://{bucket}/{prefix}",
        "artifacts": sorted(artifacts, key=lambda x: x["name"]),
        "manifest": manifest,
    }
