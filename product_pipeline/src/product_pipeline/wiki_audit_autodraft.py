from __future__ import annotations

import argparse
import json
import subprocess
from dataclasses import dataclass
from datetime import datetime
from hashlib import sha1
from pathlib import Path

from .wiki_audit_verify import (
    DECISION_TRIGGER_FILES,
    INFRA_MAJOR_PREFIXES,
    PRODUCT_MAJOR_PREFIXES,
    REPO_ROOT,
    _matches_prefix,
    collect_changed_paths,
)

DRAFT_ROOT = REPO_ROOT / "wiki" / "audit" / "drafts"
AUDIT_INDEX = "wiki/audit/index.md"
PRODUCT_CHANGE_LOG = "wiki/audit/product-change-log.md"
INFRA_CHANGE_LOG = "wiki/audit/infra-change-log.md"
DECISION_REGISTER = "wiki/audit/decision-register.md"
CURRENT_STATE = "wiki/current-state.md"

RELATED_PAGE_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "product_pipeline/src/product_pipeline/run_game.py",
        (
            "wiki/core/canonical-two-camera-pipeline.md",
            "wiki/core/outputs-and-data-contract.md",
            CURRENT_STATE,
        ),
    ),
    (
        "product_pipeline/calibration/",
        (
            "wiki/core/calibration.md",
            "wiki/research/calibration-evolution.md",
            CURRENT_STATE,
        ),
    ),
    (
        "product_pipeline/src/product_pipeline/calibration_guidance.py",
        (
            "wiki/core/calibration.md",
            "wiki/research/calibration-evolution.md",
            CURRENT_STATE,
        ),
    ),
    (
        "product_pipeline/src/product_pipeline/ball_tracking.py",
        (
            "wiki/core/ball-tracker-and-game-analytics.md",
            "wiki/research/ball-tracker-program.md",
            "wiki/catalogs/models-and-weights.md",
            CURRENT_STATE,
        ),
    ),
    (
        "product_pipeline/BALL_TRACKER_HYBRID_MODERATE.md",
        (
            "wiki/research/ball-tracker-program.md",
            "wiki/catalogs/models-and-weights.md",
            "wiki/catalogs/benchmarks-and-gt.md",
            CURRENT_STATE,
        ),
    ),
    (
        "data/finetune/cam1_open_ground_v1/",
        (
            "wiki/research/ball-tracker-program.md",
            "wiki/catalogs/models-and-weights.md",
            "wiki/catalogs/datasets-and-training-artifacts.md",
            CURRENT_STATE,
        ),
    ),
    (
        "data_output/ball_track_v2_gt/",
        (
            "wiki/research/ball-tracker-program.md",
            "wiki/catalogs/benchmarks-and-gt.md",
            CURRENT_STATE,
        ),
    ),
    (
        "product_pipeline/src/product_pipeline/api_service.py",
        (
            "wiki/core/api-and-worker-flow.md",
            "wiki/core/outputs-and-data-contract.md",
            CURRENT_STATE,
        ),
    ),
    (
        "product_pipeline/src/product_pipeline/job_worker.py",
        (
            "wiki/core/api-and-worker-flow.md",
            "wiki/core/outputs-and-data-contract.md",
            CURRENT_STATE,
        ),
    ),
    (
        "product_pipeline/src/product_pipeline/api_server.py",
        (
            "wiki/core/api-and-worker-flow.md",
            CURRENT_STATE,
        ),
    ),
    (
        "product_pipeline/docs/",
        (
            "wiki/core/api-and-worker-flow.md",
            "wiki/core/outputs-and-data-contract.md",
            CURRENT_STATE,
        ),
    ),
    (
        "product_pipeline/web/frontend_reference/",
        (
            "wiki/core/api-and-worker-flow.md",
            CURRENT_STATE,
        ),
    ),
    (
        "product_pipeline/PRODUCT_DECISIONS.md",
        (
            "wiki/core/architecture-and-finalized-approach.md",
            CURRENT_STATE,
            DECISION_REGISTER,
        ),
    ),
)


@dataclass(frozen=True)
class DraftPlan:
    changed_paths: list[str]
    has_product_major: bool
    has_infra_major: bool
    has_decision_trigger: bool
    requires_adr: bool
    target_logs: list[str]
    suggested_pages: list[str]
    title: str
    slug: str
    source_mode: str

    @property
    def is_major(self) -> bool:
        return self.has_product_major or self.has_infra_major or self.has_decision_trigger


def collect_last_commit_paths(repo_root: Path, commit_ref: str = "HEAD") -> list[str]:
    output = subprocess.check_output(
        ["git", "diff-tree", "--no-commit-id", "--name-only", "-r", commit_ref],
        cwd=repo_root,
        text=True,
    )
    return [line.strip() for line in output.splitlines() if line.strip()]


def collect_changed_paths_for_range(repo_root: Path, diff_range: str) -> list[str]:
    output = subprocess.check_output(
        ["git", "diff", "--name-only", diff_range, "--"],
        cwd=repo_root,
        text=True,
    )
    return [line.strip() for line in output.splitlines() if line.strip()]


def classify_changed_paths(changed_paths: list[str]) -> DraftPlan:
    normalized = sorted({path for path in changed_paths if path})
    has_product_major = any(_matches_prefix(path, PRODUCT_MAJOR_PREFIXES) for path in normalized)
    has_infra_major = any(_matches_prefix(path, INFRA_MAJOR_PREFIXES) for path in normalized)
    has_decision_trigger = any(path in DECISION_TRIGGER_FILES for path in normalized)
    requires_adr = bool(has_decision_trigger)

    target_logs: list[str] = []
    if has_product_major or has_decision_trigger:
        target_logs.append(PRODUCT_CHANGE_LOG)
    if has_infra_major:
        target_logs.append(INFRA_CHANGE_LOG)

    suggested_pages = infer_related_pages(normalized)
    title = build_title(has_product_major, has_infra_major, has_decision_trigger)
    slug = build_slug(normalized, has_product_major, has_infra_major, has_decision_trigger)
    source_mode = "major" if (has_product_major or has_infra_major or has_decision_trigger) else "minor"

    return DraftPlan(
        changed_paths=normalized,
        has_product_major=has_product_major,
        has_infra_major=has_infra_major,
        has_decision_trigger=has_decision_trigger,
        requires_adr=requires_adr,
        target_logs=target_logs,
        suggested_pages=suggested_pages,
        title=title,
        slug=slug,
        source_mode=source_mode,
    )


def build_title(has_product_major: bool, has_infra_major: bool, has_decision_trigger: bool) -> str:
    kinds: list[str] = []
    if has_product_major:
        kinds.append("product")
    if has_infra_major:
        kinds.append("infra")
    if has_decision_trigger:
        kinds.append("decision")
    if not kinds:
        return "Auto Audit Draft For Non-Major Change"
    return "Auto Audit Draft For " + " + ".join(kind.title() for kind in kinds) + " Change"


def build_slug(
    changed_paths: list[str], has_product_major: bool, has_infra_major: bool, has_decision_trigger: bool
) -> str:
    parts: list[str] = []
    if has_product_major:
        parts.append("product")
    if has_infra_major:
        parts.append("infra")
    if has_decision_trigger:
        parts.append("decision")
    if not parts:
        parts.append("minor")
    fingerprint = sha1("\n".join(changed_paths).encode("utf-8")).hexdigest()[:8]
    parts.append(fingerprint)
    return "-".join(parts)


def infer_related_pages(changed_paths: list[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for path in changed_paths:
        for prefix, pages in RELATED_PAGE_RULES:
            if path == prefix or path.startswith(prefix):
                for page in pages:
                    if page not in seen:
                        out.append(page)
                        seen.add(page)
    for fallback in (AUDIT_INDEX, CURRENT_STATE):
        if fallback not in seen:
            out.append(fallback)
            seen.add(fallback)
    return out


def _link_for_path(path: str) -> str:
    clean = path.replace("\\", "/")
    abs_path = REPO_ROOT / clean
    if abs_path.exists():
        return f"- [{clean}](../../{clean})"
    return f"- `{clean}`"


def _wikilink(path: str) -> str:
    clean = Path(path).with_suffix("").as_posix()
    return f"[[{clean}]]"


def build_draft_markdown(
    plan: DraftPlan,
    *,
    generated_at: datetime,
    source_ref: str,
) -> str:
    updated = generated_at.strftime("%Y-%m-%d")
    kinds: list[str] = []
    if plan.has_product_major:
        kinds.append("product")
    if plan.has_infra_major:
        kinds.append("infra")
    if plan.has_decision_trigger:
        kinds.append("decision")
    kind_label = ", ".join(kinds) if kinds else "minor"

    target_logs = "\n".join(f"- {_wikilink(path)}" for path in plan.target_logs) or "- none"
    suggested_pages = "\n".join(f"- {_wikilink(path)}" for path in plan.suggested_pages)
    changed_paths = "\n".join(_link_for_path(path) for path in plan.changed_paths)
    adr_line = (
        "- write or update an ADR under [[wiki/audit/decisions]]"
        if plan.requires_adr
        else "- ADR likely not required unless this change resets a locked default"
    )

    return f"""---
title: {plan.title}
page_type: overview
status: local-only
updated: {updated}
summary: Auto-generated audit draft for {kind_label} changes, pending review before promotion into the official record.
source_paths:
  - scripts/generate_wiki_audit_draft.py
  - product_pipeline/src/product_pipeline/wiki_audit_autodraft.py
  - wiki/maintenance/change-classification.md
artifact_paths:
---

# {plan.title}

## Current Truth

This note was auto-generated from `{source_ref}`. It is a draft helper, not an authoritative record. Promote only the reviewed parts into the official changelogs, ADRs, and knowledge pages.

## Classification

- change_kind: `{kind_label}`
- major_change: `{str(plan.is_major).lower()}`
- requires_adr: `{str(plan.requires_adr).lower()}`
- target_logs:
{target_logs}

## Changed Paths

{changed_paths}

## Suggested Knowledge Pages

{suggested_pages}

## Suggested Audit Actions

- review the changed paths and refine the actual summary before copying anything into the official record
- append a reviewed entry to the correct changelog(s)
{adr_line}
- update [[wiki/current-state]] if the active truth changed
- run `python3 scripts/verify_wiki_audit.py --base-ref HEAD`

## Suggested Changelog Seed

- summary seed: replace this with a reviewed one-sentence explanation of what materially changed
- affected areas seed: start from the suggested knowledge pages above
- evidence seed: use the changed paths list above and add the strongest code, docs, or artifact anchors

## Review Checklist

- confirm the change is actually major
- confirm whether it is product, infra, or both
- confirm whether a new ADR is required
- remove any incorrect suggested pages before promoting the update

## Read Next

- [[wiki/audit/index]]
- [[wiki/maintenance/change-classification]]
- [[wiki/maintenance/definition-of-done]]
"""


def build_draft_path(repo_root: Path, plan: DraftPlan, *, generated_at: datetime, source_ref: str) -> Path:
    safe_ref = source_ref.replace("/", "-").replace(":", "-").replace(" ", "-")
    stem = f"{generated_at.strftime('%Y-%m-%d')}-{safe_ref}-{plan.slug}.md"
    return repo_root / "wiki" / "audit" / "drafts" / stem


def write_draft(
    repo_root: Path,
    plan: DraftPlan,
    *,
    generated_at: datetime,
    source_ref: str,
) -> Path:
    draft_path = build_draft_path(repo_root, plan, generated_at=generated_at, source_ref=source_ref)
    draft_path.parent.mkdir(parents=True, exist_ok=True)
    draft_path.write_text(
        build_draft_markdown(plan, generated_at=generated_at, source_ref=source_ref),
        encoding="utf-8",
    )
    return draft_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate safe audit drafts for major Skillytics changes")
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument("--base-ref", type=str, default="HEAD")
    parser.add_argument("--diff-range", type=str, default=None, help="Git diff range to inspect for changes")
    parser.add_argument("--last-commit", action="store_true", help="Generate a draft from the last commit")
    parser.add_argument("--staged", action="store_true", help="Inspect staged changes instead of working tree diff")
    parser.add_argument("--stdout-only", action="store_true", help="Print the draft instead of writing it")
    parser.add_argument(
        "--changed-path",
        action="append",
        default=[],
        help="Explicit changed path to evaluate. Repeat for multiple paths.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    repo_root = args.repo_root.resolve()

    if args.changed_path:
        changed_paths = args.changed_path
        source_ref = "explicit-paths"
    elif args.diff_range:
        changed_paths = collect_changed_paths_for_range(repo_root, args.diff_range)
        source_ref = args.diff_range
    elif args.last_commit:
        source_ref = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=repo_root, text=True).strip()
        changed_paths = collect_last_commit_paths(repo_root, "HEAD")
    else:
        changed_paths = collect_changed_paths(repo_root, base_ref=args.base_ref, staged=bool(args.staged))
        source_ref = "staged" if args.staged else args.base_ref

    plan = classify_changed_paths(changed_paths)
    if not plan.is_major:
        print(
            json.dumps(
                {"status": "skipped", "reason": "no major change detected", "changed_paths": changed_paths}, indent=2
            )
        )
        return 0

    generated_at = datetime.now()
    if args.stdout_only:
        print(build_draft_markdown(plan, generated_at=generated_at, source_ref=source_ref))
        return 0

    draft_path = write_draft(repo_root, plan, generated_at=generated_at, source_ref=source_ref)
    print(
        json.dumps(
            {
                "status": "ok",
                "draft_path": str(draft_path),
                "target_logs": plan.target_logs,
                "requires_adr": plan.requires_adr,
                "changed_paths": plan.changed_paths,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
