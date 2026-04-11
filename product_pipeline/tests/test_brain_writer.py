from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from product_pipeline import brain_writer


SOURCE_REPO_ROOT = Path(__file__).resolve().parents[2]


def _copy_repo_fixtures(tmp_path: Path) -> Path:
    repo_root = tmp_path / "repo"
    repo_root.mkdir(parents=True, exist_ok=True)

    for manifest_path in sorted((SOURCE_REPO_ROOT / "output").glob("*/run_manifest.json")):
        target = repo_root / manifest_path.relative_to(SOURCE_REPO_ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(manifest_path, target)

    for source_rel in brain_writer.WIKI_MIRROR_ALLOWLIST:
        source = SOURCE_REPO_ROOT / source_rel
        target = repo_root / source_rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)

    return repo_root


def _parse_frontmatter(text: str) -> dict[str, object]:
    frontmatter, _body = brain_writer._split_frontmatter(text)
    return frontmatter


def test_bootstrap_builds_expected_brain_pages(tmp_path: Path) -> None:
    repo_root = _copy_repo_fixtures(tmp_path)

    changed = brain_writer.bootstrap_brain(repo_root)

    assert (repo_root / "brain" / "RESOLVER.md").exists()
    assert (repo_root / "brain" / "schema.md").exists()
    assert (repo_root / "brain" / "index.md").exists()
    assert (repo_root / "brain" / "log.md").exists()
    assert (repo_root / "brain" / "concepts" / "calibration-history.md").exists()
    assert (repo_root / "brain" / "concepts" / "model-history.md").exists()
    assert (repo_root / "brain" / "concepts" / "benchmark-history.md").exists()

    run_pages = sorted((repo_root / "brain" / "sources" / "pipeline-runs").glob("*.md"))
    wiki_pages = sorted((repo_root / "brain" / "concepts" / "wiki").glob("*.md"))

    assert len(run_pages) == 5
    assert len(wiki_pages) == 8
    assert repo_root / "brain" / "sources" / "pipeline-runs" / "smoke_30s_undistorted.md" in changed

    run_frontmatter = _parse_frontmatter(
        (repo_root / "brain" / "sources" / "pipeline-runs" / "smoke_30s_undistorted.md").read_text(encoding="utf-8")
    )
    assert run_frontmatter["type"] == "source"
    assert run_frontmatter["slug"] == "smoke_30s_undistorted"


def test_record_run_is_idempotent(tmp_path: Path) -> None:
    repo_root = _copy_repo_fixtures(tmp_path)
    manifest_path = repo_root / "output" / "smoke_30s_undistorted" / "run_manifest.json"

    first_changed = brain_writer.record_run(repo_root, manifest_path)
    page_path = repo_root / "brain" / "sources" / "pipeline-runs" / "smoke_30s_undistorted.md"
    first_bytes = page_path.read_bytes()

    second_changed = brain_writer.record_run(repo_root, manifest_path)
    second_bytes = page_path.read_bytes()

    assert first_changed
    assert second_changed == []
    assert first_bytes == second_bytes


def test_record_run_handles_missing_optional_sections(tmp_path: Path) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir(parents=True, exist_ok=True)

    for source_rel in brain_writer.WIKI_MIRROR_ALLOWLIST:
        source = SOURCE_REPO_ROOT / source_rel
        target = repo_root / source_rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)

    manifest = {
        "created_at_utc": "2026-04-12T00:00:00+00:00",
        "inputs": {
            "left_video": "left.mp4",
            "right_video": "right.mp4",
            "calibration_points": "product_pipeline/calibration/calibration_points.yaml",
            "field_spec": "product_pipeline/calibration/field_37_25x27_75.yaml",
            "right_offset_frames": 0,
        },
        "settings": {
            "model_name": "rfdetr-large",
            "detection_threshold": 0.35,
            "fusion_mode": "confidence_weighted",
        },
        "counts": {
            "aligned_frames": 900,
            "global_player_ids": 10,
            "player_metrics_rows": 8,
            "teams_detected": 2,
        },
        "distance_quality": {
            "calibration_gate_passed": True,
            "left_rmse_m": 0.201,
            "right_rmse_m": 0.303,
            "matched_point_count": 8,
            "field_point_spread": {
                "x_span_ratio": 1.0,
                "y_span_ratio": 0.72,
            },
            "quality_warnings": [],
        },
        "projection_support": {
            "exact_pct": 70.0,
            "degraded_pct": 20.0,
            "unsupported_pct": 10.0,
        },
        "outputs": {
            "run_manifest_json": "output/minimal_run/run_manifest.json",
            "player_metrics_csv": "output/minimal_run/player_metrics.csv",
            "player_metrics_json": "output/minimal_run/player_metrics.json",
        },
    }
    manifest_path = repo_root / "output" / "minimal_run" / "run_manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    brain_writer.record_run(repo_root, manifest_path)

    page_text = (repo_root / "brain" / "sources" / "pipeline-runs" / "minimal_run.md").read_text(encoding="utf-8")
    assert "Ball tracking and game analytics were not recorded for this run." in page_text
    assert "`minimal_run` used `calibration_points.yaml`" in page_text


def test_render_wiki_mirror_normalizes_frontmatter_and_body(tmp_path: Path) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir(parents=True, exist_ok=True)

    source_rel = "wiki/core/test-doc.md"
    source_path = repo_root / source_rel
    source_path.parent.mkdir(parents=True, exist_ok=True)
    source_path.write_text(
        """---
title: Test Doc
page_type: workflow
status: canonical
summary: Mirror me
source_paths:
  - product_pipeline/src/product_pipeline/brain_writer.py
---

# Test Doc

Intro

---

More detail
""",
        encoding="utf-8",
    )

    mirrored = brain_writer.render_wiki_mirror(repo_root, source_rel)
    frontmatter = _parse_frontmatter(mirrored)

    assert frontmatter["type"] == "concept"
    assert frontmatter["title"] == "Test Doc"
    assert frontmatter["slug"] == "wiki/core/test-doc"
    assert "workflow" in frontmatter["tags"]
    assert frontmatter["wiki_page_type"] == "workflow"
    assert frontmatter["wiki_summary"] == "Mirror me"
    assert frontmatter["wiki_source_paths"] == ["product_pipeline/src/product_pipeline/brain_writer.py"]
    assert "\n***\n" in mirrored
