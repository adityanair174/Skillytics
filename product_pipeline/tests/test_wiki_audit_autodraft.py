from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from product_pipeline.wiki_audit_autodraft import (
    build_draft_markdown,
    classify_changed_paths,
)


def test_classify_product_change_targets_product_log() -> None:
    plan = classify_changed_paths(
        [
            "product_pipeline/src/product_pipeline/run_game.py",
            "product_pipeline/tests/test_e2e_smoke.py",
        ]
    )
    assert plan.is_major is True
    assert plan.has_product_major is True
    assert plan.has_infra_major is False
    assert plan.requires_adr is False
    assert "wiki/audit/product-change-log.md" in plan.target_logs
    assert "wiki/core/canonical-two-camera-pipeline.md" in plan.suggested_pages


def test_classify_infra_and_decision_change_requires_adr() -> None:
    plan = classify_changed_paths(
        [
            "product_pipeline/src/product_pipeline/api_service.py",
            "product_pipeline/PRODUCT_DECISIONS.md",
        ]
    )
    assert plan.is_major is True
    assert plan.has_infra_major is True
    assert plan.requires_adr is True
    assert "wiki/audit/infra-change-log.md" in plan.target_logs
    assert "wiki/audit/product-change-log.md" in plan.target_logs
    assert "wiki/audit/decision-register.md" in plan.suggested_pages


def test_build_draft_markdown_is_review_gated() -> None:
    plan = classify_changed_paths(["product_pipeline/src/product_pipeline/run_game.py"])
    text = build_draft_markdown(plan, generated_at=datetime(2026, 4, 6, 12, 0, 0), source_ref="abc123")
    assert "not an authoritative record" in text
    assert "[product_pipeline/src/product_pipeline/run_game.py]" in text
    assert "[[wiki/audit/index]]" in text
