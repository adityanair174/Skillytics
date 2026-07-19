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


def test_calibration_tool_mentions_guidance_inputs_and_export_guard() -> None:
    root = Path(__file__).resolve().parents[1]
    html = (root / "web" / "calibration_tool" / "index.html").read_text(encoding="utf-8")
    js = (root / "web" / "calibration_tool" / "app.js").read_text(encoding="utf-8")

    assert 'id="guidanceFile"' in html
    assert 'id="btnNextTarget"' in html
    assert 'id="allowBadExport"' in html
    assert "parseGuidancePayloadText" in js
    assert "collectSuspiciousCones" in js
    assert "findNextTargetIndex" in js
    assert "image_sizes" in js
    assert "cone_ids" in js


def test_post_game_report_v2_assets_and_local_loader_exist() -> None:
    root = Path(__file__).resolve().parents[1]
    app_root = root / "web" / "post_game_report_v2"

    for filename in ("index.html", "styles.css", "app.js", "sample-report.js", "README.md"):
        assert (app_root / filename).exists()

    html = (app_root / "index.html").read_text(encoding="utf-8")
    app = (app_root / "app.js").read_text(encoding="utf-8")
    sample = (app_root / "sample-report.js").read_text(encoding="utf-8")

    assert 'id="report-file"' in html
    assert 'id="movement-map"' in html
    assert "nothing is uploaded" in html
    assert 'source.version === "post_game_report_v2"' in app
    assert "innerHTML" not in app
    # The bundled demo must never present a metric as released, in either the
    # legacy (publish) or current (available) status vocabulary.
    assert 'status: "publish"' not in sample
    assert 'status: "available"' not in sample
    assert "attacking direction unavailable" in sample
