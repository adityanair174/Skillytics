from __future__ import annotations

import json
import os
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List

from .artifact_access import (
    ARTIFACT_ACCESS_DEFAULT_SCOPE,
    ARTIFACT_ACCESS_POLICY_VERSION,
    CUSTOMER_ARTIFACT_RELEASE_STATUS,
    CUSTOMER_SAFE_ARTIFACTS,
    CUSTOMER_SAFE_STATUS_DETAIL_KEYS,
    SUPPORTED_ARTIFACT_AUDIENCES,
)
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
    job_input = {
        "left_video_s3_uri": str(input_payload["left_video_s3_uri"]),
        "right_video_s3_uri": str(input_payload["right_video_s3_uri"]),
        "calibration_points_s3_uri": str(input_payload["calibration_points_s3_uri"]),
        "field_spec_s3_uri": str(input_payload["field_spec_s3_uri"]),
        "right_offset_frames": int(input_payload.get("right_offset_frames", 0)),
    }
    if input_payload.get("camera_intrinsics_s3_uri"):
        job_input["camera_intrinsics_s3_uri"] = str(input_payload["camera_intrinsics_s3_uri"])
    if input_payload.get("frame_times_s3_uri"):
        job_input["frame_times_s3_uri"] = str(input_payload["frame_times_s3_uri"])
    return {
        "job_id": job_id,
        "input": job_input,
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
    allowed_relative_paths: set[str] | None = None,
) -> List[Dict[str, str]]:
    prefix = f"{job_prefix(settings, job_id)}/outputs/"
    return _list_artifacts(
        s3_client=s3_client,
        bucket=settings.bucket,
        outputs_prefix=prefix,
        presign_expiry_seconds=settings.presign_expiry_seconds,
        include_download_urls=include_download_urls,
        allowed_relative_paths=allowed_relative_paths,
    )


def _list_artifacts(
    s3_client: Any,
    bucket: str,
    outputs_prefix: str,
    presign_expiry_seconds: int,
    include_download_urls: bool,
    allowed_relative_paths: set[str] | None,
) -> List[Dict[str, str]]:
    # A denied or legacy customer request has an explicitly empty allowlist.
    # Avoid listing the operator bundle when no artifact could be returned.
    if allowed_relative_paths is not None and not allowed_relative_paths:
        return []

    response = s3_client.list_objects_v2(Bucket=bucket, Prefix=outputs_prefix)
    out: List[Dict[str, str]] = []
    for obj in response.get("Contents", []):
        key = str(obj.get("Key", ""))
        if not key or key.endswith("/"):
            continue
        relative_path = key[len(outputs_prefix) :] if key.startswith(outputs_prefix) else ""
        if allowed_relative_paths is not None and relative_path not in allowed_relative_paths:
            continue
        name = key.split("/")[-1]
        row: Dict[str, str] = {
            "name": name,
            "key": key,
            "s3_uri": f"s3://{bucket}/{key}",
        }
        if include_download_urls:
            row["download_url"] = s3_client.generate_presigned_url(
                "get_object",
                Params={"Bucket": bucket, "Key": key},
                ExpiresIn=int(presign_expiry_seconds),
            )
        out.append(row)
    return sorted(out, key=lambda x: x["name"])


def _validate_artifact_audience(artifact_audience: str) -> str:
    audience = str(artifact_audience).strip().lower()
    if audience not in SUPPORTED_ARTIFACT_AUDIENCES:
        allowed = ", ".join(sorted(SUPPORTED_ARTIFACT_AUDIENCES))
        raise ValueError(f"artifact_audience must be one of: {allowed}")
    return audience


def _customer_artifact_relative_paths(manifest: Dict[str, Any] | None) -> set[str]:
    access = _validated_artifact_access(manifest)
    if access is None or access.get("sharing_allowed") is not True:
        return set()
    catalog = access["customer_artifacts"]

    relative_paths: set[str] = set()
    for artifact_key, canonical_path in CUSTOMER_SAFE_ARTIFACTS:
        path = catalog.get(artifact_key)
        if not isinstance(path, str) or not path.strip():
            continue
        configured_name = path.rstrip("/\\").replace("\\", "/").rsplit("/", 1)[-1]
        if configured_name == canonical_path:
            relative_paths.add(canonical_path)
    return relative_paths


def _validated_artifact_access(manifest: Dict[str, Any] | None) -> Dict[str, Any] | None:
    access = (manifest or {}).get("artifact_access")
    if not isinstance(access, dict):
        return None
    if access.get("policy_version") != ARTIFACT_ACCESS_POLICY_VERSION:
        return None
    if access.get("default_scope") != ARTIFACT_ACCESS_DEFAULT_SCOPE:
        return None
    catalog = access.get("customer_artifacts")
    if not isinstance(catalog, dict):
        return None
    return access


def _manifest_for_audience(
    manifest: Dict[str, Any] | None,
    artifact_audience: str,
    allowed_relative_paths: set[str] | None,
) -> Dict[str, Any] | None:
    if artifact_audience == "operator":
        return manifest
    access = _validated_artifact_access(manifest)
    if access is None:
        return None
    access = dict(access)
    access.pop("operator_artifacts", None)
    # Customer callers receive the same status-gated catalog as the artifact
    # list. ``None`` is operator-only; for customers it therefore fails closed.
    allowed_paths = allowed_relative_paths or set()
    access["customer_artifacts"] = {
        artifact_key: canonical_path
        for artifact_key, canonical_path in CUSTOMER_SAFE_ARTIFACTS
        if canonical_path in allowed_paths
    }
    return {"artifact_access": access}


def _status_detail_for_audience(status: Dict[str, Any], artifact_audience: str) -> Dict[str, Any]:
    detail = status.get("detail")
    if not isinstance(detail, dict):
        return {}
    if artifact_audience == "operator":
        return dict(detail)
    return {key: detail[key] for key in CUSTOMER_SAFE_STATUS_DETAIL_KEYS if key in detail}


def _allowed_artifact_paths_for_audience(
    status: Dict[str, Any],
    manifest: Dict[str, Any] | None,
    artifact_audience: str,
) -> set[str] | None:
    if artifact_audience == "operator":
        return None
    if str(status.get("status", "")).strip().upper() != CUSTOMER_ARTIFACT_RELEASE_STATUS:
        return set()
    return _customer_artifact_relative_paths(manifest)


def read_job_status_bundle(
    s3_client: Any,
    settings: ApiSettings,
    job_id: str,
    include_download_urls: bool = True,
    artifact_audience: str = "customer",
) -> Dict[str, Any] | None:
    artifact_audience = _validate_artifact_audience(artifact_audience)
    status_key = f"{job_prefix(settings, job_id)}/job_status.json"
    status = _read_json_object(s3_client, settings.bucket, status_key)
    if status is None:
        return None

    manifest_key = f"{job_prefix(settings, job_id)}/outputs/run_manifest.json"
    manifest = _read_json_object(s3_client, settings.bucket, manifest_key)

    allowed_relative_paths = _allowed_artifact_paths_for_audience(status, manifest, artifact_audience)
    artifacts = list_output_artifacts(
        s3_client=s3_client,
        settings=settings,
        job_id=job_id,
        include_download_urls=include_download_urls,
        allowed_relative_paths=allowed_relative_paths,
    )
    return {
        "job_id": job_id,
        "status": status.get("status"),
        "updated_at_utc": status.get("updated_at_utc"),
        "detail": _status_detail_for_audience(status, artifact_audience),
        "status_s3_uri": f"s3://{settings.bucket}/{status_key}",
        "output_s3_uri": output_s3_uri(settings, job_id),
        "artifact_audience": artifact_audience,
        "artifacts": artifacts,
        "manifest": _manifest_for_audience(manifest, artifact_audience, allowed_relative_paths),
    }


def parse_output_uri(output_s3_uri: str) -> tuple[str, str]:
    return parse_s3_uri(output_s3_uri)


def read_job_status_bundle_from_output_uri(
    s3_client: Any,
    output_s3_uri: str,
    presign_expiry_seconds: int = 3600,
    include_download_urls: bool = True,
    artifact_audience: str = "customer",
) -> Dict[str, Any] | None:
    artifact_audience = _validate_artifact_audience(artifact_audience)
    bucket, prefix = parse_output_uri(output_s3_uri)
    prefix = prefix.rstrip("/")
    status_key = f"{prefix}/job_status.json"
    status = _read_json_object(s3_client, bucket, status_key)
    if status is None:
        return None

    manifest_key = f"{prefix}/outputs/run_manifest.json"
    manifest = _read_json_object(s3_client, bucket, manifest_key)

    outputs_prefix = f"{prefix}/outputs/"
    allowed_relative_paths = _allowed_artifact_paths_for_audience(status, manifest, artifact_audience)
    artifacts = _list_artifacts(
        s3_client=s3_client,
        bucket=bucket,
        outputs_prefix=outputs_prefix,
        presign_expiry_seconds=presign_expiry_seconds,
        include_download_urls=include_download_urls,
        allowed_relative_paths=allowed_relative_paths,
    )

    return {
        "job_id": status.get("job_id"),
        "status": status.get("status"),
        "updated_at_utc": status.get("updated_at_utc"),
        "detail": _status_detail_for_audience(status, artifact_audience),
        "status_s3_uri": f"s3://{bucket}/{status_key}",
        "output_s3_uri": f"s3://{bucket}/{prefix}",
        "artifact_audience": artifact_audience,
        "artifacts": artifacts,
        "manifest": _manifest_for_audience(manifest, artifact_audience, allowed_relative_paths),
    }
