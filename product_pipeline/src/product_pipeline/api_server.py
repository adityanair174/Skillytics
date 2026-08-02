from __future__ import annotations

import argparse
from typing import Any, Dict

from .api_service import (
    ApiSettings,
    build_queue_payload,
    build_upload_targets,
    enqueue_job,
    generate_job_id,
    output_s3_uri,
    parse_output_uri,
    presign_upload_targets,
    read_job_status_bundle,
    read_job_status_bundle_from_output_uri,
    write_job_status,
)
from .artifact_access import ArtifactAudience


def _queued_status_payload(job_id: str, queue_message_id: str, queue_url: str) -> Dict[str, Any]:
    from datetime import datetime, timezone

    return {
        "job_id": job_id,
        "status": "QUEUED",
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "detail": {
            "queue_message_id": queue_message_id,
            "queue_url": queue_url,
        },
    }


def create_app(
    settings: ApiSettings | None = None,
    s3_client: Any | None = None,
    sqs_client: Any | None = None,
    allow_origins: list[str] | None = None,
) -> Any:
    try:
        from fastapi import FastAPI, HTTPException
        from fastapi.middleware.cors import CORSMiddleware
    except Exception as exc:
        raise RuntimeError("fastapi is required to create the API app") from exc

    app = FastAPI(title="Product Pipeline API", version="0.1.0")
    app.state.settings = settings or ApiSettings.from_env()
    app.state.s3 = s3_client
    app.state.sqs = sqs_client
    cors_allow = allow_origins if allow_origins is not None else ["*"]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_allow,
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def get_s3() -> Any:
        if app.state.s3 is not None:
            return app.state.s3
        import boto3

        app.state.s3 = boto3.client("s3", region_name=app.state.settings.region)
        return app.state.s3

    def get_sqs() -> Any:
        if app.state.sqs is not None:
            return app.state.sqs
        import boto3

        app.state.sqs = boto3.client("sqs", region_name=app.state.settings.region)
        return app.state.sqs

    @app.get("/healthz")
    def healthz() -> Dict[str, str]:
        return {"status": "ok"}

    @app.post("/v1/jobs/presign-uploads")
    def presign_uploads(payload: Dict[str, Any]) -> Dict[str, Any]:
        s3 = get_s3()
        settings_obj: ApiSettings = app.state.settings
        payload = payload if isinstance(payload, dict) else {}
        raw_job_id = str(payload.get("job_id", "")).strip()
        job_id = raw_job_id if raw_job_id else generate_job_id()

        targets = build_upload_targets(
            settings=settings_obj,
            job_id=job_id,
            file_names={
                "left_video": str(payload.get("left_video_filename", "left.mp4")),
                "right_video": str(payload.get("right_video_filename", "right.mp4")),
                "calibration_points": str(payload.get("calibration_points_filename", "calibration_points.yaml")),
                "field_spec": str(payload.get("field_spec_filename", "field_spec.yaml")),
            },
            content_types={
                "left_video": str(payload.get("left_video_content_type", "video/mp4")),
                "right_video": str(payload.get("right_video_content_type", "video/mp4")),
                "calibration_points": str(payload.get("calibration_points_content_type", "application/x-yaml")),
                "field_spec": str(payload.get("field_spec_content_type", "application/x-yaml")),
            },
        )
        signed = presign_upload_targets(s3_client=s3, settings=settings_obj, targets=targets)
        return {
            "job_id": job_id,
            "upload_targets": signed,
            "suggested_create_job_payload": {
                "job_id": job_id,
                "input": {
                    "left_video_s3_uri": signed["left_video"]["s3_uri"],
                    "right_video_s3_uri": signed["right_video"]["s3_uri"],
                    "calibration_points_s3_uri": signed["calibration_points"]["s3_uri"],
                    "field_spec_s3_uri": signed["field_spec"]["s3_uri"],
                    "right_offset_frames": 0,
                },
                "output_s3_uri": output_s3_uri(settings_obj, job_id),
                "settings": {},
            },
        }

    @app.post("/v1/jobs")
    def create_job(payload: Dict[str, Any]) -> Dict[str, Any]:
        s3 = get_s3()
        sqs = get_sqs()
        settings_obj: ApiSettings = app.state.settings
        if not isinstance(payload, dict):
            raise HTTPException(status_code=422, detail="payload must be a JSON object")

        raw_job_id = str(payload.get("job_id", "")).strip()
        job_id = raw_job_id if raw_job_id else generate_job_id()
        input_payload = payload.get("input", {})
        if not isinstance(input_payload, dict):
            raise HTTPException(status_code=422, detail="input must be an object")

        required_fields = [
            "left_video_s3_uri",
            "right_video_s3_uri",
            "calibration_points_s3_uri",
            "field_spec_s3_uri",
        ]
        missing = [name for name in required_fields if not str(input_payload.get(name, "")).strip()]
        if missing:
            raise HTTPException(status_code=422, detail=f"missing input fields: {', '.join(missing)}")

        run_settings = payload.get("settings", {})
        if run_settings is None:
            run_settings = {}
        if not isinstance(run_settings, dict):
            raise HTTPException(status_code=422, detail="settings must be an object")

        output_s3 = payload.get("output_s3_uri")

        queue_payload = build_queue_payload(
            settings=settings_obj,
            job_id=job_id,
            input_payload=input_payload,
            run_settings=run_settings,
            output_uri=str(output_s3) if output_s3 is not None else None,
        )

        message_id = enqueue_job(
            sqs_client=sqs,
            queue_url=settings_obj.queue_url,
            payload=queue_payload,
        )

        output_uri = str(queue_payload["output"]["s3_uri"])
        status_bucket, status_prefix = parse_output_uri(output_uri)
        status_key = f"{status_prefix.rstrip('/')}/job_status.json"
        write_job_status(
            s3_client=s3,
            bucket=status_bucket,
            key=status_key,
            payload=_queued_status_payload(job_id, message_id, settings_obj.queue_url),
        )

        return {
            "job_id": job_id,
            "status": "QUEUED",
            "queue_message_id": message_id,
            "output_s3_uri": output_uri,
            "status_s3_uri": f"s3://{status_bucket}/{status_key}",
        }

    @app.get("/v1/jobs/{job_id}")
    def get_job_status(
        job_id: str,
        output_s3_uri: str | None = None,
        include_download_urls: bool = True,
        artifact_audience: ArtifactAudience = "customer",
    ) -> Dict[str, Any]:
        s3 = get_s3()
        settings_obj: ApiSettings = app.state.settings

        if output_s3_uri:
            bundle = read_job_status_bundle_from_output_uri(
                s3_client=s3,
                output_s3_uri=output_s3_uri,
                presign_expiry_seconds=settings_obj.presign_expiry_seconds,
                include_download_urls=include_download_urls,
                artifact_audience=artifact_audience,
            )
        else:
            bundle = read_job_status_bundle(
                s3_client=s3,
                settings=settings_obj,
                job_id=job_id,
                include_download_urls=include_download_urls,
                artifact_audience=artifact_audience,
            )

        if bundle is None:
            raise HTTPException(status_code=404, detail=f"job status not found for job_id={job_id}")
        return bundle

    return app


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run Product Pipeline FastAPI backend")
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--region", type=str, default="us-east-1")
    parser.add_argument("--queue-url", type=str, required=True)
    parser.add_argument("--bucket", type=str, required=True)
    parser.add_argument("--uploads-prefix", type=str, default="uploads")
    parser.add_argument("--jobs-prefix", type=str, default="jobs")
    parser.add_argument("--presign-expiry-seconds", type=int, default=3600)
    parser.add_argument(
        "--allow-origin",
        action="append",
        default=[],
        help="CORS allowed origin; pass multiple times. Defaults to '*' when omitted.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    settings = ApiSettings(
        queue_url=args.queue_url,
        bucket=args.bucket,
        region=args.region,
        uploads_prefix=args.uploads_prefix,
        jobs_prefix=args.jobs_prefix,
        presign_expiry_seconds=args.presign_expiry_seconds,
    )

    allow_origins = args.allow_origin if args.allow_origin else ["*"]
    app = create_app(settings=settings, allow_origins=allow_origins)

    try:
        import uvicorn
    except Exception as exc:
        raise RuntimeError("uvicorn is required to run api_server") from exc

    uvicorn.run(app, host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
