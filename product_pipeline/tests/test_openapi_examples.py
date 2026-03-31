from pathlib import Path

import yaml


def test_openapi_examples_contains_expected_paths() -> None:
    root = Path(__file__).resolve().parents[1]
    spec_path = root / "docs" / "openapi.examples.yaml"
    assert spec_path.exists()

    payload = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
    assert payload["openapi"] == "3.0.3"
    assert "/healthz" in payload["paths"]
    assert "/v1/jobs/presign-uploads" in payload["paths"]
    assert "/v1/jobs" in payload["paths"]
    assert "/v1/jobs/{job_id}" in payload["paths"]
