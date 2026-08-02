# Frontend Reference

This static client demonstrates the exact browser-side flow for the product pipeline:

1. Request pre-signed upload URLs from `/v1/jobs/presign-uploads`
2. Upload left/right videos + calibration YAML + field YAML directly to S3
3. Create the queue job via `/v1/jobs`
4. Poll `/v1/jobs/{job_id}` until `SUCCEEDED` or `FAILED`

The status endpoint defaults to the customer artifact audience. It returns no
customer artifacts before the job reaches `SUCCEEDED`, and then returns only
the report artifacts explicitly authorized by `run_manifest.artifact_access`.
Customer status detail is restricted to safe message/count fields. Current
prototype reports authorize no customer artifacts.

A trusted operator/debug deployment surface may request
`/v1/jobs/{job_id}?artifact_audience=operator` to inspect the complete raw
bundle and worker detail. The prototype API does not authenticate that audience
itself, so do not expose operator mode on a customer-reachable network or use
the operator catalog in a customer UI.

For calibration-point generation from cone clicks, use:
- `/Users/adityanair/Dev/skillytics/product_pipeline/web/calibration_tool/index.html`

## Run Locally

1. Start API backend with CORS enabled for your frontend origin:

```bash
./scripts/run_api.sh \
  --host 0.0.0.0 \
  --port 8080 \
  --region us-east-1 \
  --queue-url "<SQS_URL>" \
  --bucket "<S3_BUCKET>" \
  --allow-origin "http://localhost:5173"
```

2. Serve this frontend:

```bash
./scripts/run_frontend_demo.sh --app frontend_reference --port 5173
```

3. Open:

`http://localhost:5173`

Calibration tool:

```bash
./scripts/run_frontend_demo.sh --app calibration_tool --port 5174
```
