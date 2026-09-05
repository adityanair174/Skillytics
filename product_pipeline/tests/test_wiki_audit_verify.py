from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from product_pipeline.wiki_audit_verify import (
    _is_externalized_reference,
    run_verification,
    verify_major_change_guard,
)


def test_repo_wiki_audit_contract() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    summary = run_verification(repo_root, skip_diff_check=True)
    assert summary["status"] == "ok"
    assert summary["decision_pages"] >= 5
    assert summary["changelog_pages"] == 2


def test_major_product_change_requires_wiki_and_audit_updates() -> None:
    errors = verify_major_change_guard(
        [
            "product_pipeline/src/product_pipeline/run_game.py",
            "wiki/core/outputs-and-data-contract.md",
            "wiki/audit/product-change-log.md",
        ]
    )
    assert errors == []


def test_major_infra_change_fails_without_infra_audit_update() -> None:
    errors = verify_major_change_guard(
        [
            "product_pipeline/src/product_pipeline/api_service.py",
            "wiki/core/api-and-worker-flow.md",
        ]
    )
    assert any("infra change" in error for error in errors)


def test_product_decisions_change_requires_adr_update() -> None:
    errors = verify_major_change_guard(
        [
            "product_pipeline/PRODUCT_DECISIONS.md",
            "wiki/current-state.md",
            "wiki/audit/product-change-log.md",
        ]
    )
    assert any("ADR update" in error for error in errors)


def test_externalized_artifacts_are_allowed_to_be_absent_from_clean_checkout(tmp_path: Path) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()

    assert _is_externalized_reference(repo_root, repo_root / "data_output/benchmark/report.json")
    assert _is_externalized_reference(repo_root, repo_root / "models/player-detector.pth")
    assert not _is_externalized_reference(repo_root, repo_root / "product_pipeline/missing.py")
