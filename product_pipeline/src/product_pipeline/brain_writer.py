from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
BRAIN_ROOT_NAME = "brain"
EVIDENCE_ROOT_NAME = "evidence"
OUTPUT_ROOT_NAME = "output"
WIKI_ROOT_NAME = "wiki"
DECISIONS_ROOT_NAME = "decisions"
GBRAIN_GLOBAL_ENV_PATH = Path.home() / ".config" / "skillytics" / "gbrain.env"
GBRAIN_REPO_ENV_NAME = ".env.gbrain.local"
GBRAIN_EXAMPLE_ENV_NAME = ".env.gbrain.example"

WIKI_MIRROR_ALLOWLIST: tuple[str, ...] = (
    "wiki/current-state.md",
    "wiki/core/architecture-and-finalized-approach.md",
    "wiki/core/calibration.md",
    "wiki/core/canonical-two-camera-pipeline.md",
    "wiki/core/outputs-and-data-contract.md",
    "wiki/core/team-identification.md",
    "wiki/research/experiment-history.md",
    "wiki/research/calibration-evolution.md",
    "wiki/audit/decision-register.md",
)


def _static_resolver_text() -> str:
    return render_markdown(
        {
            "type": "concept",
            "title": "Skillytics Brain Resolver",
            "slug": "brain/resolver",
            "tags": ["skillytics", "brain", "resolver"],
        },
        """# Skillytics Brain Resolver

## Purpose

This brain is the canonical decision-memory layer for Skillytics. It is the surface that GPT, Claude, Codex, and Obsidian should read first when the question is "what did we decide, why did we decide it, and what evidence supported it?"

## Filing Rules

1. `brain/decisions/`
   Store human-authored canonical decision pages. Every major product, infra, model, benchmark, or workflow decision should land here first, with the winning choice, rejected alternatives, and evidence links.
2. `brain/sources/pipeline-runs/`
   Store one generated page per run manifest. These pages are the searchable record of what a run did, which calibration it used, and what quality signals it produced.
3. `brain/concepts/`
   Store generated rollups that summarize trends across runs, models, calibrations, and benchmarks.
4. `brain/concepts/wiki/`
   Store normalized mirrors of selected wiki pages as backup/reference pages. They help retrieval, but they are not the authority when a canonical decision page exists in `brain/decisions/`.
5. `evidence/pipeline-runs/`
   Store the tracked manifest seed set for canonical smoke and validation runs. These manifests feed the generated brain and keep the repo truth stable even when local `output/` folders are absent.

## Boundaries

- `brain/` is the canonical human-maintained plus generated memory layer.
- `gBrain` is the main query surface over `brain/`; it should answer from `brain/` first.
- `wiki/` is backup/explainer documentation and can mirror or summarize `brain/`, but it should not outrank a canonical decision page in `brain/decisions/`.
- `evidence/` is a small tracked manifest seed set, not a replacement for the full local artifact bundles.
- `run_game.py` stays the system of record for pipeline execution; this brain is updated after the fact through `product-brain`.

## Operating Rule

- If a change resets project truth, update or add a page under `brain/decisions/` first.
- Then update wiki backup pages, explainers, or audit logs as needed.
""",
        "",
    )


def _static_schema_text() -> str:
    return render_markdown(
        {
            "type": "concept",
            "title": "Skillytics Brain Schema",
            "slug": "brain/schema",
            "tags": ["skillytics", "brain", "schema"],
        },
        """# Skillytics Brain Schema

## Page Families

- Decision pages use `type: decision` and live under `brain/decisions/`.
- Run pages use `type: source` and one stable slug per output directory.
- Generated rollups, indexes, and wiki mirrors use `type: concept`.

## Decision Page Contract

Each canonical decision page should include:

- the winning choice
- the problem or context that forced the decision
- why this option beat the alternatives
- the options rejected, deferred, or explicitly kept non-canonical
- evidence anchors such as code, manifests, benchmarks, or run pages
- review triggers for reopening the choice

Decision pages are human-authored and should never be overwritten by `product-brain` refreshes.

## Run Page Contract

Each generated run page includes:

- an executive summary of the run outcome
- inputs and settings summary
- calibration quality summary
- model and config summary
- counts and analytics summary
- one canonical manifest link into `evidence/pipeline-runs/` when tracked
- optional links back to local exported outputs when those files exist in the workspace
- one deterministic evidence entry in the timeline

## Wiki Mirror Contract

Each mirrored wiki page:

- keeps the original page title
- uses `type: concept`
- carries normalized `tags`
- preserves original frontmatter as `wiki_*` keys
- rewrites standalone body `---` separators to `***` so gBrain does not treat them as timeline splits

## Refresh Commands

- `product-brain bootstrap`
- `product-brain record-run --manifest <path>`
- `product-brain import-gbrain [--embed-stale]`
- `product-brain sync-memory [--embed-stale]`
""",
        "",
    )


SCAFFOLD_FILES: dict[str, Callable[[], str]] = {
    "RESOLVER.md": _static_resolver_text,
    "schema.md": _static_schema_text,
}


@dataclass(frozen=True)
class RunRecord:
    slug: str
    manifest_path: Path
    manifest_rel: str
    output_dir: Path
    output_rel: str
    manifest: dict[str, Any]

    @property
    def created_at(self) -> str:
        value = self.manifest.get("created_at_utc")
        return str(value) if value else ""


@dataclass(frozen=True)
class DecisionRecord:
    path: Path
    rel_path: str
    title: str
    slug: str
    decision_id: str
    decision_type: str
    decision_status: str
    updated: str
    summary: str


def repo_root_for(path: Path | None = None) -> Path:
    return path.resolve() if path is not None else REPO_ROOT


def gbrain_env_paths(repo_root: Path | None = None) -> tuple[Path, Path]:
    resolved_root = repo_root_for(repo_root)
    return (
        GBRAIN_GLOBAL_ENV_PATH,
        resolved_root / GBRAIN_REPO_ENV_NAME,
    )


def gbrain_example_env_path(repo_root: Path | None = None) -> Path:
    return repo_root_for(repo_root) / GBRAIN_EXAMPLE_ENV_NAME


def _strip_optional_quotes(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
        return value[1:-1]
    return value


def load_env_assignments(paths: Iterable[Path]) -> dict[str, str]:
    assignments: dict[str, str] = {}
    for path in paths:
        if not path.exists():
            continue
        for lineno, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[len("export ") :].strip()
            if "=" not in line:
                raise ValueError(f"Invalid env assignment in {path}:{lineno}: {raw_line}")
            key, value = line.split("=", 1)
            key = key.strip()
            value = _strip_optional_quotes(value.strip())
            if not key:
                raise ValueError(f"Missing env key in {path}:{lineno}")
            assignments[key] = value
    return assignments


def build_gbrain_environment(repo_root: Path | None = None) -> tuple[dict[str, str], list[Path]]:
    paths = list(gbrain_env_paths(repo_root))
    loaded_paths = [path for path in paths if path.exists()]
    env = os.environ.copy()
    env.update(load_env_assignments(paths))
    return env, loaded_paths


def gbrain_embedding_key_help(repo_root: Path | None = None) -> str:
    global_env_path, repo_env_path = gbrain_env_paths(repo_root)
    example_path = gbrain_example_env_path(repo_root)
    return (
        "OPENAI_API_KEY is required for gBrain embeddings.\n"
        "Add it once to one of these local env files, then rerun:\n"
        f"- {global_env_path} (recommended machine-level location)\n"
        f"- {repo_env_path} (repo-local fallback, ignored by git)\n"
        f"Use {example_path} as a format reference."
    )


def brain_root_for(repo_root: Path) -> Path:
    return repo_root / BRAIN_ROOT_NAME


def decisions_root_for(repo_root: Path) -> Path:
    return brain_root_for(repo_root) / DECISIONS_ROOT_NAME


def evidence_root_for(repo_root: Path) -> Path:
    return repo_root / EVIDENCE_ROOT_NAME


def evidence_pipeline_runs_root_for(repo_root: Path) -> Path:
    return evidence_root_for(repo_root) / "pipeline-runs"


def output_root_for(repo_root: Path) -> Path:
    return repo_root / OUTPUT_ROOT_NAME


def wiki_root_for(repo_root: Path) -> Path:
    return repo_root / WIKI_ROOT_NAME


def _to_repo_relative(repo_root: Path, path: Path) -> str:
    try:
        return path.resolve().relative_to(repo_root.resolve()).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def _normalize_repo_pathish(repo_root: Path, value: Any) -> str:
    text = str(value) if value is not None else ""
    if not text:
        return "n/a"
    candidate = Path(text)
    if candidate.is_absolute():
        try:
            return candidate.resolve().relative_to(repo_root.resolve()).as_posix()
        except ValueError:
            return candidate.as_posix()
    return candidate.as_posix()


def _slug_title(slug: str) -> str:
    return " ".join(part.capitalize() for part in slug.replace("_", " ").replace("-", " ").split())


def _markdown_link(from_path: Path, target_path: Path, label: str) -> str:
    rel_path = Path(os.path.relpath(target_path, start=from_path.parent))
    return f"[{label}]({rel_path.as_posix()})"


def _yaml_text(data: dict[str, Any]) -> str:
    return yaml.safe_dump(
        data,
        sort_keys=False,
        default_flow_style=False,
        allow_unicode=False,
        width=1000,
    ).strip()


def render_markdown(frontmatter: dict[str, Any], compiled_truth: str, timeline: str) -> str:
    parts = ["---", _yaml_text(frontmatter), "---", "", compiled_truth.strip()]
    if timeline.strip():
        parts.extend(["", "---", "", timeline.strip()])
    return "\n".join(parts).rstrip() + "\n"


def _write_text(path: Path, text: str) -> bool:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.read_text(encoding="utf-8") == text:
        return False
    path.write_text(text, encoding="utf-8")
    return True


def _ensure_scaffold(repo_root: Path) -> None:
    brain_root = brain_root_for(repo_root)
    for rel_path, builder in SCAFFOLD_FILES.items():
        path = brain_root / rel_path
        _write_text(path, builder())
    (brain_root / "sources" / "pipeline-runs").mkdir(parents=True, exist_ok=True)
    (brain_root / "concepts" / "wiki").mkdir(parents=True, exist_ok=True)
    decisions_root_for(repo_root).mkdir(parents=True, exist_ok=True)


def _manifest_candidates(repo_root: Path, extra_manifest: Path | None = None) -> list[tuple[str, Path]]:
    candidates: list[tuple[str, Path]] = []
    if extra_manifest is not None:
        candidates.append(("explicit", extra_manifest.resolve()))

    evidence_root = evidence_pipeline_runs_root_for(repo_root)
    if evidence_root.exists():
        candidates.extend(("evidence", path.resolve()) for path in sorted(evidence_root.glob("**/run_manifest.json")))

    output_root = output_root_for(repo_root)
    if output_root.exists():
        candidates.extend(("output", path.resolve()) for path in sorted(output_root.glob("**/run_manifest.json")))

    return candidates


def collect_run_records(repo_root: Path, extra_manifest: Path | None = None) -> list[RunRecord]:
    records: list[RunRecord] = []
    seen_by_source: dict[tuple[str, str], str] = {}
    selected_by_slug: dict[str, RunRecord] = {}
    for source_kind, manifest_path in _manifest_candidates(repo_root, extra_manifest=extra_manifest):
        slug = manifest_path.parent.name
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest_rel = _to_repo_relative(repo_root, manifest_path)
        source_key = (source_kind, slug)
        if source_key in seen_by_source and seen_by_source[source_key] != manifest_rel:
            raise ValueError(
                f"Duplicate run slug '{slug}' within source '{source_kind}' for manifests "
                f"{seen_by_source[source_key]} and {manifest_rel}"
            )
        seen_by_source[source_key] = manifest_rel
        if slug in selected_by_slug:
            continue

        local_output_dir = output_root_for(repo_root) / slug
        output_dir = local_output_dir if local_output_dir.exists() else manifest_path.parent
        output_rel = _to_repo_relative(repo_root, output_dir)
        selected_by_slug[slug] = RunRecord(
            slug=slug,
            manifest_path=manifest_path.resolve(),
            manifest_rel=manifest_rel,
            output_dir=output_dir.resolve(),
            output_rel=output_rel,
            manifest=manifest,
        )
    records.extend(selected_by_slug.values())
    records.sort(key=lambda record: (record.created_at, record.slug))
    return records


def _format_float(value: Any, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


_RESIDUAL_LABELS = {
    "bridge_consistency": "bridge-consistency, not accuracy",
    "in_sample_reprojection": "in-sample",
}


def _residual_semantics_label(distance_quality: Mapping[str, Any] | None) -> str:
    """Describe what a rolled-up residual measured.

    Manifests written before the calibration evidence contract carry no
    semantics field. They are labelled ``unverified-semantics`` rather than
    being retroactively presented as accuracy evidence, because nothing in
    those artifacts establishes which kind of residual was recorded.
    """
    semantics = (distance_quality or {}).get("calibration_gate_semantics")
    if not semantics:
        return "unverified-semantics"
    return _RESIDUAL_LABELS.get(str(semantics), str(semantics))


def _format_pct(value: Any, digits: int = 1) -> str:
    if value is None:
        return "n/a"
    try:
        return f"{float(value):.{digits}f}%"
    except (TypeError, ValueError):
        return str(value)


def _list_block(items: Iterable[str]) -> str:
    cleaned = [item for item in items if item]
    if not cleaned:
        return "- none"
    return "\n".join(f"- {item}" for item in cleaned)


def _relative_artifact_link(page_path: Path, repo_root: Path, artifact: str) -> str:
    target = repo_root / artifact
    return _markdown_link(page_path, target, artifact)


def _maybe_relative_artifact_link(page_path: Path, repo_root: Path, artifact: Any) -> str | None:
    artifact_rel = _normalize_repo_pathish(repo_root, artifact)
    if artifact_rel == "n/a":
        return None
    target = repo_root / artifact_rel
    if not target.exists():
        return None
    return _markdown_link(page_path, target, artifact_rel)


def _run_tags(record: RunRecord) -> list[str]:
    manifest = record.manifest
    tags = [
        "skillytics",
        "pipeline-run",
        record.slug,
        Path(str(manifest.get("inputs", {}).get("calibration_points", ""))).stem or "unknown-calibration",
        str(manifest.get("settings", {}).get("model_name", "unknown-model")),
    ]
    if record.slug.startswith("smoke_"):
        tags.append("smoke-run")
    if manifest.get("ball_tracking"):
        tags.append("ball-tracking")
    if manifest.get("game_analytics_summary"):
        tags.append("game-analytics")
    return _unique(tags)


def _unique(items: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if item and item not in seen:
            seen.add(item)
            out.append(item)
    return out


def _manifest_summary_line(record: RunRecord) -> str:
    manifest = record.manifest
    calibration = manifest.get("distance_quality", {})
    counts = manifest.get("counts", {})
    analytics = manifest.get("game_analytics_summary", {})
    summary = (
        f"`{record.slug}` used `{Path(str(manifest.get('inputs', {}).get('calibration_points', 'unknown'))).name}` "
        f"with `{manifest.get('settings', {}).get('model_name', 'unknown-model')}`. "
        f"Calibration residual gate {'passed' if calibration.get('calibration_gate_passed') else 'failed'} "
        f"at left `{_format_float(calibration.get('left_rmse_m'))}m` and right "
        f"`{_format_float(calibration.get('right_rmse_m'))}m` "
        f"(`{_residual_semantics_label(calibration)}`; accuracy "
        f"`{(calibration.get('calibration_accuracy_validation') or {}).get('status', 'unknown')}`). "
        f"It produced `{counts.get('global_player_ids', 'n/a')}` global player IDs and "
        f"`{counts.get('player_metrics_rows', 'n/a')}` player metric rows."
    )
    if analytics:
        summary += (
            f" Game analytics recorded `{analytics.get('total_passes', 'n/a')}` passes, "
            f"`{analytics.get('total_touches', 'n/a')}` touches, and "
            f"`{analytics.get('turnovers', 'n/a')}` turnovers."
        )
    return summary


def render_run_page(repo_root: Path, record: RunRecord) -> str:
    page_path = brain_root_for(repo_root) / "sources" / "pipeline-runs" / f"{record.slug}.md"
    manifest = record.manifest
    inputs = manifest.get("inputs", {})
    settings = manifest.get("settings", {})
    counts = manifest.get("counts", {})
    calibration = manifest.get("distance_quality", {})
    projection_support = manifest.get("projection_support", {})
    outputs = manifest.get("outputs", {})
    warnings = calibration.get("quality_warnings", []) or []
    field_spread = calibration.get("field_point_spread", {}) or {}
    ball = manifest.get("ball_tracking", {}) or {}
    analytics = manifest.get("game_analytics_summary", {}) or {}

    key_output_lines = [_relative_artifact_link(page_path, repo_root, record.manifest_rel)]
    for artifact in (
        outputs.get("run_manifest_json"),
        outputs.get("player_metrics_csv"),
        outputs.get("player_metrics_json"),
        outputs.get("field_map_timeline_json"),
        outputs.get("field_map_overlay_mp4"),
        outputs.get("ball_timeline_json"),
        outputs.get("ball_timeline_display_json"),
        outputs.get("game_analytics_json"),
    ):
        artifact_link = _maybe_relative_artifact_link(page_path, repo_root, artifact)
        if artifact_link and artifact_link not in key_output_lines:
            key_output_lines.append(artifact_link)

    compiled_truth = "\n\n".join(
        [
            "# Executive Summary\n\n" + _manifest_summary_line(record),
            "## Inputs\n\n"
            + _list_block(
                [
                    f"`left_video`: `{_normalize_repo_pathish(repo_root, inputs.get('left_video', 'n/a'))}`",
                    f"`right_video`: `{_normalize_repo_pathish(repo_root, inputs.get('right_video', 'n/a'))}`",
                    f"`calibration_points`: `{_normalize_repo_pathish(repo_root, inputs.get('calibration_points', 'n/a'))}`",
                    f"`field_spec`: `{_normalize_repo_pathish(repo_root, inputs.get('field_spec', 'n/a'))}`",
                    f"`right_offset_frames`: `{inputs.get('right_offset_frames', 'n/a')}`",
                ]
            ),
            "## Calibration Summary\n\n"
            + _list_block(
                [
                    f"gate_passed: `{calibration.get('calibration_gate_passed', False)}`",
                    f"left_rmse_m: `{_format_float(calibration.get('left_rmse_m'))}`",
                    f"right_rmse_m: `{_format_float(calibration.get('right_rmse_m'))}`",
                    f"matched_point_count: `{calibration.get('matched_point_count', 'n/a')}`",
                    f"x_coverage_ratio: `{_format_float(field_spread.get('x_span_ratio'))}`",
                    f"y_coverage_ratio: `{_format_float(field_spread.get('y_span_ratio'))}`",
                    f"quality_warnings: `{', '.join(warnings) if warnings else 'none'}`",
                ]
            ),
            "## Model And Config Summary\n\n"
            + _list_block(
                [
                    f"player_model: `{settings.get('model_name', 'n/a')}`",
                    f"detection_threshold: `{settings.get('detection_threshold', 'n/a')}`",
                    f"fusion_mode: `{settings.get('fusion_mode', 'n/a')}`",
                    f"ball_model: `{ball.get('model_name', 'not recorded')}`",
                    f"ball_config_path: `{_normalize_repo_pathish(repo_root, ball.get('config_path', 'not recorded'))}`",
                    f"ball_weights_path: `{_normalize_repo_pathish(repo_root, ball.get('weights_path', 'not recorded'))}`",
                ]
            ),
            "## Counts And Quality Signals\n\n"
            + _list_block(
                [
                    f"aligned_frames: `{counts.get('aligned_frames', 'n/a')}`",
                    f"global_player_ids: `{counts.get('global_player_ids', 'n/a')}`",
                    f"player_metrics_rows: `{counts.get('player_metrics_rows', 'n/a')}`",
                    f"teams_detected: `{counts.get('teams_detected', 'n/a')}`",
                    f"projection_exact_pct: `{_format_pct(projection_support.get('exact_pct'))}`",
                    f"projection_degraded_pct: `{_format_pct(projection_support.get('degraded_pct'))}`",
                    f"projection_unsupported_pct: `{_format_pct(projection_support.get('unsupported_pct'))}`",
                ]
            ),
            "## Analytics\n\n"
            + (
                _list_block(
                    [
                        f"ball_detected_frames: `{analytics.get('ball_detected_frames', 'n/a')}`",
                        f"total_passes: `{analytics.get('total_passes', 'n/a')}`",
                        f"successful_passes: `{analytics.get('successful_passes', 'n/a')}`",
                        f"total_touches: `{analytics.get('total_touches', 'n/a')}`",
                        f"turnovers: `{analytics.get('turnovers', 'n/a')}`",
                    ]
                )
                if analytics
                else "Ball tracking and game analytics were not recorded for this run."
            ),
            "## Key Outputs\n\n" + _list_block(key_output_lines),
        ]
    )

    timeline = "\n".join(
        [
            f"## {record.created_at or 'unknown-date'} | `{record.manifest_rel}`",
            "",
            "- Imported manifest into the Skillytics Brain run history.",
            f"- Calibration: left `{_format_float(calibration.get('left_rmse_m'))}m`, right `{_format_float(calibration.get('right_rmse_m'))}m`, warnings `{', '.join(warnings) if warnings else 'none'}`.",
            f"- Counts: `{counts.get('global_player_ids', 'n/a')}` global players, `{counts.get('player_metrics_rows', 'n/a')}` metric rows, `{analytics.get('total_passes', 'n/a') if analytics else 'n/a'}` passes.",
        ]
    )

    frontmatter = {
        "type": "source",
        "title": f"Pipeline Run: {_slug_title(record.slug)}",
        "slug": record.slug,
        "tags": _run_tags(record),
        "run_slug": record.slug,
        "manifest_source_path": record.manifest_rel,
        "output_dir": record.output_rel,
        "created_at_utc": record.created_at or "unknown",
    }
    return render_markdown(frontmatter, compiled_truth, timeline)


def _best_float(values: Iterable[Any]) -> str:
    parsed: list[float] = []
    for value in values:
        try:
            parsed.append(float(value))
        except (TypeError, ValueError):
            continue
    if not parsed:
        return "n/a"
    return _format_float(min(parsed))


def render_calibration_history(repo_root: Path, records: Sequence[RunRecord]) -> str:
    grouped: dict[str, list[RunRecord]] = defaultdict(list)
    for record in records:
        calibration_path = _normalize_repo_pathish(
            repo_root, record.manifest.get("inputs", {}).get("calibration_points", "unknown")
        )
        grouped[calibration_path].append(record)

    rows = [
        "| Calibration | Runs | Best Left RMSE | Best Right RMSE | Warning-Free Runs | Latest Run |",
        "| --- | ---: | ---: | ---: | ---: | --- |",
    ]
    details: list[str] = []
    for calibration_path in sorted(grouped):
        entries = sorted(grouped[calibration_path], key=lambda record: (record.created_at, record.slug))
        warning_free = sum(
            1 for entry in entries if not (entry.manifest.get("distance_quality", {}).get("quality_warnings", []) or [])
        )
        rows.append(
            "| `{name}` | {runs} | {left}m | {right}m | {warning_free} | `{latest}` |".format(
                name=Path(calibration_path).name,
                runs=len(entries),
                left=_best_float(entry.manifest.get("distance_quality", {}).get("left_rmse_m") for entry in entries),
                right=_best_float(entry.manifest.get("distance_quality", {}).get("right_rmse_m") for entry in entries),
                warning_free=warning_free,
                latest=entries[-1].slug,
            )
        )
        details.append(
            "## `{name}`\n\n{runs}".format(
                name=Path(calibration_path).name,
                runs=_list_block(
                    [
                        f"`{entry.slug}` | left `{_format_float(entry.manifest.get('distance_quality', {}).get('left_rmse_m'))}m` | right `{_format_float(entry.manifest.get('distance_quality', {}).get('right_rmse_m'))}m` | residual `{_residual_semantics_label(entry.manifest.get('distance_quality'))}` | warnings `{', '.join(entry.manifest.get('distance_quality', {}).get('quality_warnings', []) or []) or 'none'}`"
                        for entry in reversed(entries)
                    ]
                ),
            )
        )

    compiled_truth = "# Current Calibration Landscape\n\n" + "\n".join(rows)
    if details:
        compiled_truth += "\n\n" + "\n\n".join(details)

    timeline = "\n".join(
        [
            f"## {records[-1].created_at if records else 'unknown-date'} | calibration-rollup",
            "",
            f"- Aggregated `{len(records)}` run manifests into calibration history.",
            f"- Unique calibration inputs tracked: `{len(grouped)}`.",
        ]
    )
    frontmatter = {
        "type": "concept",
        "title": "Calibration History",
        "slug": "calibration-history",
        "tags": ["skillytics", "brain", "calibration-history"],
        "run_count": len(records),
        "calibration_count": len(grouped),
    }
    return render_markdown(frontmatter, compiled_truth, timeline)


def render_model_history(repo_root: Path, records: Sequence[RunRecord]) -> str:
    player_models: dict[str, list[RunRecord]] = defaultdict(list)
    ball_models: dict[str, list[RunRecord]] = defaultdict(list)
    for record in records:
        player_model = str(record.manifest.get("settings", {}).get("model_name", "unknown-model"))
        player_models[player_model].append(record)
        ball_model = str(record.manifest.get("ball_tracking", {}).get("model_name", "not-recorded"))
        ball_models[ball_model].append(record)

    player_rows = [
        "| Player Model | Runs | Latest Run | Calibration Inputs |",
        "| --- | ---: | --- | --- |",
    ]
    for model_name in sorted(player_models):
        entries = sorted(player_models[model_name], key=lambda record: (record.created_at, record.slug))
        calibration_names = _unique(
            Path(
                _normalize_repo_pathish(
                    repo_root, entry.manifest.get("inputs", {}).get("calibration_points", "unknown")
                )
            ).name
            for entry in entries
        )
        player_rows.append(
            f"| `{model_name}` | {len(entries)} | `{entries[-1].slug}` | `{', '.join(calibration_names)}` |"
        )

    ball_rows = [
        "| Ball Model | Runs | Latest Run | Config Paths |",
        "| --- | ---: | --- | --- |",
    ]
    for model_name in sorted(ball_models):
        entries = sorted(ball_models[model_name], key=lambda record: (record.created_at, record.slug))
        config_paths = _unique(
            _normalize_repo_pathish(
                repo_root, entry.manifest.get("ball_tracking", {}).get("config_path", "not-recorded")
            )
            for entry in entries
        )
        ball_rows.append(f"| `{model_name}` | {len(entries)} | `{entries[-1].slug}` | `{', '.join(config_paths)}` |")

    compiled_truth = "\n\n".join(
        [
            "# Player Detector History\n\n" + "\n".join(player_rows),
            "# Ball Model History\n\n" + "\n".join(ball_rows),
        ]
    )
    timeline = "\n".join(
        [
            f"## {records[-1].created_at if records else 'unknown-date'} | model-rollup",
            "",
            f"- Aggregated `{len(records)}` run manifests into model history.",
            f"- Player models tracked: `{len(player_models)}`; ball models tracked: `{len(ball_models)}`.",
        ]
    )
    frontmatter = {
        "type": "concept",
        "title": "Model History",
        "slug": "model-history",
        "tags": ["skillytics", "brain", "model-history"],
        "run_count": len(records),
        "player_model_count": len(player_models),
        "ball_model_count": len(ball_models),
    }
    return render_markdown(frontmatter, compiled_truth, timeline)


def render_benchmark_history(repo_root: Path, records: Sequence[RunRecord]) -> str:
    rows = [
        "| Run | Created | Calibration | Left RMSE | Right RMSE | Global Players | Metrics Rows | Passes | Touches |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for record in sorted(records, key=lambda item: (item.created_at, item.slug), reverse=True):
        manifest = record.manifest
        calibration = manifest.get("distance_quality", {})
        counts = manifest.get("counts", {})
        analytics = manifest.get("game_analytics_summary", {})
        calibration_name = Path(str(manifest.get("inputs", {}).get("calibration_points", "unknown"))).name
        rows.append(
            "| `{run}` | `{created}` | `{calibration}` | {left}m | {right}m | {players} | {rows_count} | {passes} | {touches} |".format(
                run=record.slug,
                created=record.created_at or "unknown",
                calibration=calibration_name,
                left=_format_float(calibration.get("left_rmse_m")),
                right=_format_float(calibration.get("right_rmse_m")),
                players=counts.get("global_player_ids", "n/a"),
                rows_count=counts.get("player_metrics_rows", "n/a"),
                passes=analytics.get("total_passes", "n/a") if analytics else "n/a",
                touches=analytics.get("total_touches", "n/a") if analytics else "n/a",
            )
        )

    quality_tags = Counter()
    for record in records:
        warnings = record.manifest.get("distance_quality", {}).get("quality_warnings", []) or []
        if not warnings:
            quality_tags["warning-free"] += 1
        for warning in warnings:
            quality_tags[str(warning)] += 1

    compiled_truth = "\n\n".join(
        [
            "# Benchmark Run Table\n\n" + "\n".join(rows),
            "## Quality Warning Totals\n\n"
            + _list_block([f"`{warning}`: `{count}` runs" for warning, count in sorted(quality_tags.items())]),
        ]
    )
    timeline = "\n".join(
        [
            f"## {records[-1].created_at if records else 'unknown-date'} | benchmark-rollup",
            "",
            f"- Aggregated `{len(records)}` run manifests into the benchmark history page.",
            f"- Warning categories tracked: `{len(quality_tags)}`.",
        ]
    )
    frontmatter = {
        "type": "concept",
        "title": "Benchmark History",
        "slug": "benchmark-history",
        "tags": ["skillytics", "brain", "benchmark-history"],
        "run_count": len(records),
    }
    return render_markdown(frontmatter, compiled_truth, timeline)


def _split_frontmatter(text: str) -> tuple[dict[str, Any], str]:
    if not text.startswith("---\n"):
        return {}, text
    lines = text.splitlines()
    if len(lines) < 3:
        return {}, text
    try:
        end_idx = lines[1:].index("---") + 1
    except ValueError:
        return {}, text
    frontmatter_text = "\n".join(lines[1:end_idx])
    body = "\n".join(lines[end_idx + 1 :])
    data = yaml.safe_load(frontmatter_text) or {}
    return dict(data), body


def collect_decision_records(repo_root: Path) -> list[DecisionRecord]:
    records: list[DecisionRecord] = []
    for path in sorted(decisions_root_for(repo_root).glob("*.md")):
        if path.name == "index.md" or path.name.startswith("."):
            continue
        frontmatter, _body = _split_frontmatter(path.read_text(encoding="utf-8"))
        rel_path = _to_repo_relative(repo_root, path)
        records.append(
            DecisionRecord(
                path=path,
                rel_path=rel_path,
                title=str(frontmatter.get("title") or _slug_title(path.stem)),
                slug=str(frontmatter.get("slug") or rel_path.removesuffix(".md")),
                decision_id=str(frontmatter.get("decision_id") or path.stem),
                decision_type=str(frontmatter.get("decision_type") or "unknown"),
                decision_status=str(frontmatter.get("decision_status") or "unknown"),
                updated=str(frontmatter.get("updated") or ""),
                summary=str(frontmatter.get("summary") or ""),
            )
        )
    records.sort(key=lambda record: (record.decision_id, record.title))
    return records


def mirror_target_name(source_rel: str) -> str:
    rel = Path(source_rel)
    if rel.parts and rel.parts[0] == "wiki":
        rel = Path(*rel.parts[1:])
    if len(rel.parts) == 1:
        return rel.name
    stem = "-".join(rel.with_suffix("").parts)
    return f"{stem}.md"


def _rewrite_body_separators(body: str) -> str:
    return "\n".join("***" if line.strip() == "---" else line for line in body.splitlines())


def _mirror_tags(source_rel: str, frontmatter: dict[str, Any]) -> list[str]:
    rel = Path(source_rel)
    tags = ["skillytics", "wiki"]
    tags.extend(part for part in rel.parts[1:-1])
    page_type = frontmatter.get("page_type")
    status = frontmatter.get("status")
    if page_type:
        tags.append(str(page_type))
    if status:
        tags.append(str(status))
    return _unique(tags)


def render_wiki_mirror(repo_root: Path, source_rel: str) -> str:
    source_path = repo_root / source_rel
    frontmatter, body = _split_frontmatter(source_path.read_text(encoding="utf-8"))
    title = str(frontmatter.get("title") or _slug_title(source_path.stem))
    normalized_frontmatter: dict[str, Any] = {
        "type": "concept",
        "title": title,
        "slug": source_rel.removesuffix(".md"),
        "tags": _mirror_tags(source_rel, frontmatter),
    }
    for key, value in frontmatter.items():
        normalized_frontmatter[f"wiki_{key}"] = value
    normalized_frontmatter["wiki_source_path"] = source_rel

    compiled_truth = _rewrite_body_separators(body).strip()
    return render_markdown(normalized_frontmatter, compiled_truth, "")


def _mirror_output_path(repo_root: Path, source_rel: str) -> Path:
    return brain_root_for(repo_root) / "concepts" / "wiki" / mirror_target_name(source_rel)


def render_decision_index_page(repo_root: Path, decisions: Sequence[DecisionRecord]) -> str:
    page_path = decisions_root_for(repo_root) / "index.md"
    status_counts = Counter(record.decision_status for record in decisions)
    type_counts = Counter(record.decision_type for record in decisions)
    rows = [
        "| ID | Title | Type | Status | Updated | Summary |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for record in decisions:
        title_link = _markdown_link(page_path, record.path, record.title)
        rows.append(
            f"| `{record.decision_id}` | {title_link} | `{record.decision_type}` | "
            f"`{record.decision_status}` | `{record.updated or 'unknown'}` | {record.summary or 'n/a'} |"
        )

    compiled_truth = "\n\n".join(
        [
            "# Skillytics Decision Memory\n\n"
            + _list_block(
                [
                    "This directory is the canonical decision surface for the repo.",
                    "When a decision page here conflicts with a wiki explainer, trust the decision page here.",
                    "Use wiki pages as secondary explanation and backup context.",
                ]
            ),
            "## Counts\n\n"
            + _list_block(
                [
                    f"`decision_pages`: `{len(decisions)}`",
                    *[f"`status:{status}`: `{count}`" for status, count in sorted(status_counts.items())],
                    *[f"`type:{kind}`: `{count}`" for kind, count in sorted(type_counts.items())],
                ]
            ),
            "## Decision Pages\n\n" + "\n".join(rows),
            "## Operating Rule\n\n"
            + _list_block(
                [
                    "Add or update a page under `brain/decisions/` whenever the project chooses a new default, rejects a path, or promotes a benchmark/model/workflow.",
                    "Link to evidence and code in the decision page itself so future model queries can answer from one place.",
                    "Refresh gBrain after decision changes so GPT, Claude, and Codex can retrieve the updated memory.",
                ]
            ),
        ]
    )
    latest_update = max((record.updated for record in decisions if record.updated), default="unknown-date")
    timeline = "\n".join(
        [
            f"## {latest_update} | decision-index-refresh",
            "",
            f"- Indexed `{len(decisions)}` canonical decision pages.",
            f"- Decision types tracked: `{len(type_counts)}`.",
        ]
    )
    frontmatter = {
        "type": "concept",
        "title": "Skillytics Decision Index",
        "slug": "brain/decisions/index",
        "tags": ["skillytics", "brain", "decisions", "index"],
        "decision_page_count": len(decisions),
    }
    return render_markdown(frontmatter, compiled_truth, timeline)


def render_index_page(repo_root: Path, records: Sequence[RunRecord], decisions: Sequence[DecisionRecord]) -> str:
    brain_root = brain_root_for(repo_root)
    run_links = [
        _markdown_link(
            brain_root / "index.md", brain_root / "sources" / "pipeline-runs" / f"{record.slug}.md", record.slug
        )
        for record in sorted(records, key=lambda item: (item.created_at, item.slug), reverse=True)
    ]
    decision_links = [
        _markdown_link(brain_root / "index.md", decisions_root_for(repo_root) / "index.md", "brain/decisions/index.md"),
        *[
            _markdown_link(brain_root / "index.md", record.path, f"{record.decision_id} {record.title}")
            for record in decisions
        ],
    ]
    mirror_links = [
        _markdown_link(brain_root / "index.md", _mirror_output_path(repo_root, source_rel), source_rel)
        for source_rel in WIKI_MIRROR_ALLOWLIST
    ]
    compiled_truth = "\n\n".join(
        [
            "# Skillytics Brain Index\n\n"
            + _list_block(
                [
                    f"`decision_pages`: `{len(decisions)}`",
                    f"`pipeline_run_pages`: `{len(records)}`",
                    "`rollup_pages`: `3`",
                    f"`wiki_mirror_pages`: `{len(WIKI_MIRROR_ALLOWLIST)}`",
                ]
            ),
            "## Decision Memory\n\n" + _list_block(decision_links),
            "## Rollups\n\n"
            + _list_block(
                [
                    _markdown_link(
                        brain_root / "index.md",
                        brain_root / "concepts" / "calibration-history.md",
                        "brain/concepts/calibration-history.md",
                    ),
                    _markdown_link(
                        brain_root / "index.md",
                        brain_root / "concepts" / "model-history.md",
                        "brain/concepts/model-history.md",
                    ),
                    _markdown_link(
                        brain_root / "index.md",
                        brain_root / "concepts" / "benchmark-history.md",
                        "brain/concepts/benchmark-history.md",
                    ),
                ]
            ),
            "## Run Pages\n\n" + _list_block(run_links),
            "## Wiki Mirrors\n\n" + _list_block(mirror_links),
        ]
    )
    timeline = "\n".join(
        [
            f"## {records[-1].created_at if records else 'unknown-date'} | index-refresh",
            "",
            f"- Indexed `{len(decisions)}` decision pages, `{len(records)}` run pages, and `{len(WIKI_MIRROR_ALLOWLIST)}` wiki mirrors.",
        ]
    )
    frontmatter = {
        "type": "concept",
        "title": "Skillytics Brain Index",
        "slug": "brain/index",
        "tags": ["skillytics", "brain", "index"],
        "decision_page_count": len(decisions),
        "run_count": len(records),
        "wiki_mirror_count": len(WIKI_MIRROR_ALLOWLIST),
    }
    return render_markdown(frontmatter, compiled_truth, timeline)


def render_log_page(records: Sequence[RunRecord]) -> str:
    compiled_truth = "\n\n".join(
        [
            "# Brain Refresh Log\n\n"
            + _list_block(
                [
                    "This page is regenerated from run manifests and selected wiki mirrors.",
                    "The timeline below is deterministic and summarizes the currently known run set.",
                ]
            )
        ]
    )
    entries: list[str] = []
    for record in sorted(records, key=lambda item: (item.created_at, item.slug), reverse=True):
        calibration = record.manifest.get("distance_quality", {})
        entries.extend(
            [
                f"## {record.created_at or 'unknown-date'} | `{record.slug}`",
                "",
                f"- Source: `{record.manifest_rel}`",
                f"- Calibration residual (`{_residual_semantics_label(calibration)}`): left "
                f"`{_format_float(calibration.get('left_rmse_m'))}m`, right `{_format_float(calibration.get('right_rmse_m'))}m`.",
                "",
            ]
        )
    timeline = "\n".join(entries).strip()
    frontmatter = {
        "type": "concept",
        "title": "Skillytics Brain Log",
        "slug": "brain/log",
        "tags": ["skillytics", "brain", "log"],
        "run_count": len(records),
    }
    return render_markdown(frontmatter, compiled_truth, timeline)


def _write_rollups(repo_root: Path, records: Sequence[RunRecord], decisions: Sequence[DecisionRecord]) -> list[Path]:
    brain_root = brain_root_for(repo_root)
    outputs = [
        (brain_root / "concepts" / "calibration-history.md", render_calibration_history(repo_root, records)),
        (brain_root / "concepts" / "model-history.md", render_model_history(repo_root, records)),
        (brain_root / "concepts" / "benchmark-history.md", render_benchmark_history(repo_root, records)),
        (decisions_root_for(repo_root) / "index.md", render_decision_index_page(repo_root, decisions)),
        (brain_root / "index.md", render_index_page(repo_root, records, decisions)),
        (brain_root / "log.md", render_log_page(records)),
    ]
    changed: list[Path] = []
    for path, text in outputs:
        if _write_text(path, text):
            changed.append(path)
    return changed


def _write_wiki_mirrors(repo_root: Path) -> list[Path]:
    changed: list[Path] = []
    for source_rel in WIKI_MIRROR_ALLOWLIST:
        target = _mirror_output_path(repo_root, source_rel)
        if _write_text(target, render_wiki_mirror(repo_root, source_rel)):
            changed.append(target)
    return changed


def bootstrap_brain(repo_root: Path | None = None) -> list[Path]:
    resolved_root = repo_root_for(repo_root)
    _ensure_scaffold(resolved_root)
    records = collect_run_records(resolved_root)
    decisions = collect_decision_records(resolved_root)
    changed: list[Path] = []
    for record in records:
        page_path = brain_root_for(resolved_root) / "sources" / "pipeline-runs" / f"{record.slug}.md"
        if _write_text(page_path, render_run_page(resolved_root, record)):
            changed.append(page_path)
    changed.extend(_write_rollups(resolved_root, records, decisions))
    changed.extend(_write_wiki_mirrors(resolved_root))
    return changed


def record_run(repo_root: Path | None, manifest_path: Path) -> list[Path]:
    resolved_root = repo_root_for(repo_root)
    _ensure_scaffold(resolved_root)
    records = collect_run_records(resolved_root, extra_manifest=manifest_path)
    decisions = collect_decision_records(resolved_root)
    record_map = {record.manifest_path.resolve(): record for record in records}
    target_record = record_map.get(manifest_path.resolve())
    if target_record is None:
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")
    changed: list[Path] = []
    page_path = brain_root_for(resolved_root) / "sources" / "pipeline-runs" / f"{target_record.slug}.md"
    if _write_text(page_path, render_run_page(resolved_root, target_record)):
        changed.append(page_path)
    changed.extend(_write_rollups(resolved_root, records, decisions))
    changed.extend(_write_wiki_mirrors(resolved_root))
    return changed


def resolve_gbrain_command() -> str:
    found = shutil.which("gbrain")
    if found:
        return found

    bun_local = Path.home() / ".bun" / "bin" / "gbrain"
    if bun_local.exists():
        return str(bun_local)

    raise SystemExit(
        "Missing required tool for gBrain import: gbrain. "
        "Install gBrain or make it available on PATH, then rerun `product-brain import-gbrain`."
    )


def import_gbrain(repo_root: Path | None = None, embed_stale: bool = False) -> None:
    resolved_root = repo_root_for(repo_root)
    gbrain_command = resolve_gbrain_command()
    brain_root = brain_root_for(resolved_root)
    if not brain_root.exists():
        raise SystemExit("brain/ does not exist yet. Run `product-brain bootstrap` first.")
    env, _loaded_env_paths = build_gbrain_environment(resolved_root)
    if embed_stale and not env.get("OPENAI_API_KEY"):
        raise SystemExit(gbrain_embedding_key_help(resolved_root))

    commands = [
        [gbrain_command, "import", BRAIN_ROOT_NAME, "--no-embed"],
    ]
    if embed_stale:
        commands.append([gbrain_command, "embed", "--stale"])

    for command in commands:
        try:
            subprocess.run(command, cwd=resolved_root, check=True, env=env)
        except subprocess.CalledProcessError as exc:
            raise SystemExit(f"Command failed with exit code {exc.returncode}: {' '.join(command)}") from exc


def sync_memory(
    repo_root: Path | None = None,
    *,
    manifest_path: Path | None = None,
    embed_stale: bool = True,
    allow_missing_gbrain: bool = False,
    allow_missing_embedding_key: bool = False,
) -> dict[str, Any]:
    resolved_root = repo_root_for(repo_root)
    if manifest_path is not None:
        changed = record_run(resolved_root, manifest_path)
    else:
        changed = bootstrap_brain(resolved_root)

    warnings: list[str] = []
    gbrain_status = "ok"
    try:
        import_gbrain(resolved_root, embed_stale=embed_stale)
    except SystemExit as exc:
        message = str(exc)
        missing_key = "OPENAI_API_KEY is required for gBrain embeddings." in message
        if (missing_key and allow_missing_embedding_key) or (allow_missing_gbrain and not missing_key):
            gbrain_status = "skipped"
            warnings.append(message)
        else:
            raise

    return {
        "status": "ok",
        "command": "sync-memory",
        "brain_changed_files": [str(path.relative_to(resolved_root)) for path in changed],
        "gbrain_status": gbrain_status,
        "warnings": warnings,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate and import the Skillytics experiment brain")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("bootstrap", help="Create or refresh the repo-local brain from existing outputs and wiki docs")

    record_parser = sub.add_parser("record-run", help="Regenerate one run page and refresh rollups")
    record_parser.add_argument("--manifest", required=True, type=Path, help="Path to a run_manifest.json file")

    import_parser = sub.add_parser("import-gbrain", help="Import the generated brain into gBrain")
    import_parser.add_argument(
        "--embed-stale",
        action="store_true",
        help="Run `gbrain embed --stale` after import",
    )

    sync_parser = sub.add_parser("sync-memory", help="Refresh generated brain pages and then refresh gBrain")
    sync_parser.add_argument(
        "--manifest", type=Path, default=None, help="Optional manifest path to record before refreshing gBrain"
    )
    sync_parser.add_argument(
        "--no-embed-stale",
        action="store_true",
        help="Import into gBrain without running `gbrain embed --stale`.",
    )
    sync_parser.add_argument(
        "--allow-missing-gbrain",
        action="store_true",
        help="Do not fail if the gBrain CLI is unavailable; return a skipped warning instead.",
    )
    sync_parser.add_argument(
        "--allow-missing-key",
        action="store_true",
        help="Do not fail if OPENAI_API_KEY is missing for embeddings; return a skipped warning instead.",
    )

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "bootstrap":
        changed = bootstrap_brain()
        print(
            json.dumps(
                {
                    "status": "ok",
                    "command": "bootstrap",
                    "changed_files": [str(path.relative_to(REPO_ROOT)) for path in changed],
                },
                indent=2,
            )
        )
        return 0

    if args.command == "record-run":
        changed = record_run(None, args.manifest)
        print(
            json.dumps(
                {
                    "status": "ok",
                    "command": "record-run",
                    "changed_files": [str(path.relative_to(REPO_ROOT)) for path in changed],
                },
                indent=2,
            )
        )
        return 0

    if args.command == "import-gbrain":
        import_gbrain(None, embed_stale=bool(args.embed_stale))
        print(json.dumps({"status": "ok", "command": "import-gbrain"}, indent=2))
        return 0

    if args.command == "sync-memory":
        result = sync_memory(
            None,
            manifest_path=args.manifest,
            embed_stale=not bool(args.no_embed_stale),
            allow_missing_gbrain=bool(args.allow_missing_gbrain),
            allow_missing_embedding_key=bool(args.allow_missing_key),
        )
        print(json.dumps(result, indent=2))
        return 0

    raise ValueError(f"Unknown command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
