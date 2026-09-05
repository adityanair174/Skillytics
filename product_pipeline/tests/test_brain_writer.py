from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from product_pipeline import brain_writer

SOURCE_REPO_ROOT = Path(__file__).resolve().parents[2]


def _copy_repo_fixtures(tmp_path: Path) -> Path:
    repo_root = tmp_path / "repo"
    repo_root.mkdir(parents=True, exist_ok=True)

    for manifest_path in sorted((SOURCE_REPO_ROOT / "evidence" / "pipeline-runs").glob("*/run_manifest.json")):
        target = repo_root / manifest_path.relative_to(SOURCE_REPO_ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(manifest_path, target)
        output_manifest = SOURCE_REPO_ROOT / "output" / manifest_path.parent.name / "run_manifest.json"
        if output_manifest.exists():
            output_target = repo_root / output_manifest.relative_to(SOURCE_REPO_ROOT)
            output_target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(output_manifest, output_target)

    for source_rel in brain_writer.WIKI_MIRROR_ALLOWLIST:
        source = SOURCE_REPO_ROOT / source_rel
        target = repo_root / source_rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)

    for decision_path in sorted((SOURCE_REPO_ROOT / "brain" / "decisions").glob("*.md")):
        if decision_path.name == "index.md":
            continue
        target = repo_root / decision_path.relative_to(SOURCE_REPO_ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(decision_path, target)

    return repo_root


def _parse_frontmatter(text: str) -> dict[str, object]:
    frontmatter, _body = brain_writer._split_frontmatter(text)
    return frontmatter


def test_bootstrap_builds_expected_brain_pages(tmp_path: Path) -> None:
    repo_root = _copy_repo_fixtures(tmp_path)
    expected_decision_records = len(
        [path for path in (SOURCE_REPO_ROOT / "brain" / "decisions").glob("*.md") if path.name != "index.md"]
    )

    changed = brain_writer.bootstrap_brain(repo_root)

    assert (repo_root / "brain" / "RESOLVER.md").exists()
    assert (repo_root / "brain" / "schema.md").exists()
    assert (repo_root / "brain" / "index.md").exists()
    assert (repo_root / "brain" / "log.md").exists()
    assert (repo_root / "brain" / "decisions" / "index.md").exists()
    assert (repo_root / "brain" / "concepts" / "calibration-history.md").exists()
    assert (repo_root / "brain" / "concepts" / "model-history.md").exists()
    assert (repo_root / "brain" / "concepts" / "benchmark-history.md").exists()

    run_pages = sorted((repo_root / "brain" / "sources" / "pipeline-runs").glob("*.md"))
    wiki_pages = sorted((repo_root / "brain" / "concepts" / "wiki").glob("*.md"))
    decision_pages = sorted((repo_root / "brain" / "decisions").glob("*.md"))

    assert len(run_pages) == 6
    assert len(wiki_pages) == 9
    assert len(decision_pages) == expected_decision_records + 1
    assert repo_root / "brain" / "sources" / "pipeline-runs" / "smoke_30s_undistorted.md" in changed
    assert (repo_root / "brain" / "concepts" / "wiki" / "core-team-identification.md").exists()
    assert (repo_root / "brain" / "decisions" / "DEC-2026-04-20-brain-first-decision-memory.md").exists()

    run_frontmatter = _parse_frontmatter(
        (repo_root / "brain" / "sources" / "pipeline-runs" / "smoke_30s_undistorted.md").read_text(encoding="utf-8")
    )
    assert run_frontmatter["type"] == "source"
    assert run_frontmatter["slug"] == "smoke_30s_undistorted"
    assert run_frontmatter["manifest_source_path"] == "evidence/pipeline-runs/smoke_30s_undistorted/run_manifest.json"
    # No local output/ dir for this slug (gitignored runtime output, absent on clean
    # checkouts/CI), so output_dir falls back to the evidence manifest parent. The
    # output/<slug> preference branch is covered by
    # test_collect_run_records_prefers_evidence_over_output_by_slug.
    assert run_frontmatter["output_dir"] == "evidence/pipeline-runs/smoke_30s_undistorted"

    index_frontmatter = _parse_frontmatter((repo_root / "brain" / "index.md").read_text(encoding="utf-8"))
    assert index_frontmatter["decision_page_count"] == expected_decision_records

    decision_index_frontmatter = _parse_frontmatter(
        (repo_root / "brain" / "decisions" / "index.md").read_text(encoding="utf-8")
    )
    assert decision_index_frontmatter["decision_page_count"] == expected_decision_records


def test_record_run_is_idempotent(tmp_path: Path) -> None:
    repo_root = _copy_repo_fixtures(tmp_path)
    manifest_path = repo_root / "evidence" / "pipeline-runs" / "smoke_30s_undistorted" / "run_manifest.json"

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
            "ball_timeline_display_json": "output/minimal_run/ball_timeline_display.json",
        },
    }
    manifest_path = repo_root / "evidence" / "pipeline-runs" / "minimal_run" / "run_manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    display_path = repo_root / "output" / "minimal_run" / "ball_timeline_display.json"
    display_path.parent.mkdir(parents=True, exist_ok=True)
    display_path.write_text("[]\n", encoding="utf-8")

    brain_writer.record_run(repo_root, manifest_path)

    page_text = (repo_root / "brain" / "sources" / "pipeline-runs" / "minimal_run.md").read_text(encoding="utf-8")
    assert "Ball tracking and game analytics were not recorded for this run." in page_text
    assert "`minimal_run` used `calibration_points.yaml`" in page_text
    assert "evidence/pipeline-runs/minimal_run/run_manifest.json" in page_text
    assert "output/minimal_run/player_metrics.csv" not in page_text
    assert "output/minimal_run/ball_timeline_display.json" in page_text


def test_collect_run_records_prefers_evidence_over_output_by_slug(tmp_path: Path) -> None:
    repo_root = tmp_path / "repo"
    (repo_root / "wiki" / "current-state.md").parent.mkdir(parents=True, exist_ok=True)

    evidence_manifest = {
        "created_at_utc": "2026-04-12T00:00:00+00:00",
        "inputs": {"calibration_points": "product_pipeline/calibration/evidence.yaml"},
        "settings": {"model_name": "evidence-model"},
    }
    output_manifest = {
        "created_at_utc": "2026-04-12T00:00:00+00:00",
        "inputs": {"calibration_points": "product_pipeline/calibration/output.yaml"},
        "settings": {"model_name": "output-model"},
    }

    evidence_path = repo_root / "evidence" / "pipeline-runs" / "same_slug" / "run_manifest.json"
    evidence_path.parent.mkdir(parents=True, exist_ok=True)
    evidence_path.write_text(json.dumps(evidence_manifest), encoding="utf-8")

    output_path = repo_root / "output" / "same_slug" / "run_manifest.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output_manifest), encoding="utf-8")

    record = brain_writer.collect_run_records(repo_root)[0]

    assert record.manifest_rel == "evidence/pipeline-runs/same_slug/run_manifest.json"
    assert record.manifest["settings"]["model_name"] == "evidence-model"
    assert record.output_rel == "output/same_slug"


def test_collect_run_records_prefers_explicit_manifest_over_evidence(tmp_path: Path) -> None:
    repo_root = tmp_path / "repo"

    evidence_manifest = {
        "created_at_utc": "2026-04-12T00:00:00+00:00",
        "inputs": {"calibration_points": "product_pipeline/calibration/evidence.yaml"},
        "settings": {"model_name": "evidence-model"},
    }
    explicit_manifest = {
        "created_at_utc": "2026-04-13T00:00:00+00:00",
        "inputs": {"calibration_points": "product_pipeline/calibration/explicit.yaml"},
        "settings": {"model_name": "explicit-model"},
    }

    evidence_path = repo_root / "evidence" / "pipeline-runs" / "same_slug" / "run_manifest.json"
    evidence_path.parent.mkdir(parents=True, exist_ok=True)
    evidence_path.write_text(json.dumps(evidence_manifest), encoding="utf-8")

    explicit_path = repo_root / "manual_runs" / "same_slug" / "run_manifest.json"
    explicit_path.parent.mkdir(parents=True, exist_ok=True)
    explicit_path.write_text(json.dumps(explicit_manifest), encoding="utf-8")

    record = brain_writer.collect_run_records(repo_root, extra_manifest=explicit_path)[0]

    assert record.manifest_rel == "manual_runs/same_slug/run_manifest.json"
    assert record.manifest["settings"]["model_name"] == "explicit-model"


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


def test_collect_decision_records_reads_brain_decisions(tmp_path: Path) -> None:
    repo_root = _copy_repo_fixtures(tmp_path)

    decisions = brain_writer.collect_decision_records(repo_root)

    # The fixture copies the live brain/ pages, so the count grows as real
    # decisions are recorded; assert the floor and ordering, not an exact count.
    assert len(decisions) >= 10
    assert decisions[0].decision_id == "ADR-0001"
    assert any(record.decision_id == "DEC-2026-04-20-BRAIN-FIRST" for record in decisions)


def test_load_env_assignments_supports_export_and_quotes(tmp_path: Path) -> None:
    env_path = tmp_path / "gbrain.env"
    env_path.write_text(
        """# comment
export OPENAI_API_KEY="sk-test"
GBRAIN_PROFILE='local'
""",
        encoding="utf-8",
    )

    assignments = brain_writer.load_env_assignments([env_path])

    assert assignments["OPENAI_API_KEY"] == "sk-test"
    assert assignments["GBRAIN_PROFILE"] == "local"


def test_build_gbrain_environment_prefers_repo_local_override(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir(parents=True, exist_ok=True)

    global_env_path = tmp_path / "home" / ".config" / "skillytics" / "gbrain.env"
    global_env_path.parent.mkdir(parents=True, exist_ok=True)
    global_env_path.write_text("OPENAI_API_KEY=global-key\n", encoding="utf-8")

    repo_env_path = repo_root / ".env.gbrain.local"
    repo_env_path.write_text("OPENAI_API_KEY=repo-key\n", encoding="utf-8")

    monkeypatch.setattr(brain_writer, "GBRAIN_GLOBAL_ENV_PATH", global_env_path)

    env, loaded_paths = brain_writer.build_gbrain_environment(repo_root)

    assert env["OPENAI_API_KEY"] == "repo-key"
    assert loaded_paths == [global_env_path, repo_env_path]


def test_import_gbrain_embed_stale_requires_openai_api_key(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo_root = tmp_path / "repo"
    (repo_root / "brain").mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(brain_writer, "resolve_gbrain_command", lambda: "/usr/bin/true")

    with pytest.raises(SystemExit) as excinfo:
        brain_writer.import_gbrain(repo_root, embed_stale=True)

    assert "OPENAI_API_KEY is required for gBrain embeddings." in str(excinfo.value)


def test_sync_memory_skips_missing_gbrain_when_allowed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir(parents=True, exist_ok=True)

    changed_path = repo_root / "brain" / "index.md"

    def fake_bootstrap(root: Path | None = None) -> list[Path]:
        assert root == repo_root
        return [changed_path]

    def fake_import(root: Path | None = None, embed_stale: bool = False) -> None:
        assert root == repo_root
        assert embed_stale is True
        raise SystemExit("Missing required tool for gBrain import: gbrain.")

    monkeypatch.setattr(brain_writer, "bootstrap_brain", fake_bootstrap)
    monkeypatch.setattr(brain_writer, "import_gbrain", fake_import)

    result = brain_writer.sync_memory(
        repo_root,
        allow_missing_gbrain=True,
        allow_missing_embedding_key=True,
    )

    assert result["status"] == "ok"
    assert result["gbrain_status"] == "skipped"
    assert result["brain_changed_files"] == ["brain/index.md"]
    assert result["warnings"]


def test_sync_memory_skips_broken_gbrain_command_when_allowed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir(parents=True, exist_ok=True)

    changed_path = repo_root / "brain" / "index.md"

    monkeypatch.setattr(brain_writer, "bootstrap_brain", lambda root=None: [changed_path])

    def fake_import(root: Path | None = None, embed_stale: bool = False) -> None:
        del root, embed_stale
        raise SystemExit("Command failed with exit code 1: /Users/test/.bun/bin/gbrain import brain --no-embed")

    monkeypatch.setattr(brain_writer, "import_gbrain", fake_import)

    result = brain_writer.sync_memory(
        repo_root,
        allow_missing_gbrain=True,
    )

    assert result["gbrain_status"] == "skipped"
    assert result["warnings"]


def test_sync_memory_records_manifest_then_imports_gbrain(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir(parents=True, exist_ok=True)
    manifest_path = repo_root / "output" / "demo" / "run_manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text("{}", encoding="utf-8")

    changed_path = repo_root / "brain" / "sources" / "pipeline-runs" / "demo.md"
    calls: list[str] = []

    def fake_record(root: Path | None, manifest: Path) -> list[Path]:
        assert root == repo_root
        assert manifest == manifest_path
        calls.append("record")
        return [changed_path]

    def fake_import(root: Path | None = None, embed_stale: bool = False) -> None:
        assert root == repo_root
        assert embed_stale is False
        calls.append("import")

    monkeypatch.setattr(brain_writer, "record_run", fake_record)
    monkeypatch.setattr(brain_writer, "import_gbrain", fake_import)

    result = brain_writer.sync_memory(
        repo_root,
        manifest_path=manifest_path,
        embed_stale=False,
    )

    assert calls == ["record", "import"]
    assert result["gbrain_status"] == "ok"
    assert result["brain_changed_files"] == ["brain/sources/pipeline-runs/demo.md"]


def test_residual_label_marks_historical_manifests_as_unverified() -> None:
    """Requirement: do not retro-label old rollups as accuracy evidence."""
    from product_pipeline.brain_writer import _residual_semantics_label

    # Historical manifest: recorded an RMSE, never recorded what it measured.
    assert _residual_semantics_label({"left_rmse_m": 0.0}) == "unverified-semantics"
    assert _residual_semantics_label({}) == "unverified-semantics"
    assert _residual_semantics_label(None) == "unverified-semantics"

    # New manifests carry the semantics and are labelled honestly.
    assert "not accuracy" in _residual_semantics_label({"calibration_gate_semantics": "bridge_consistency"})
    assert _residual_semantics_label({"calibration_gate_semantics": "in_sample_reprojection"}) == "in-sample"
