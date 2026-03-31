from pathlib import Path


def test_frontend_reference_files_exist() -> None:
    root = Path(__file__).resolve().parents[1]
    assert (root / "web" / "frontend_reference" / "index.html").exists()
    assert (root / "web" / "frontend_reference" / "styles.css").exists()
    assert (root / "web" / "frontend_reference" / "app.js").exists()
    assert (root / "web" / "calibration_tool" / "index.html").exists()
    assert (root / "web" / "calibration_tool" / "styles.css").exists()
    assert (root / "web" / "calibration_tool" / "app.js").exists()


def test_frontend_reference_mentions_pipeline_endpoints() -> None:
    root = Path(__file__).resolve().parents[1]
    js_path = root / "web" / "frontend_reference" / "app.js"
    content = js_path.read_text(encoding="utf-8")
    assert "/v1/jobs/presign-uploads" in content
    assert "/v1/jobs/" in content
