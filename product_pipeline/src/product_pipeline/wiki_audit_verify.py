from __future__ import annotations

import argparse
import json
import re
import subprocess
from pathlib import Path
from typing import Iterable

REPO_ROOT = Path(__file__).resolve().parents[3]
WIKI_ROOT = REPO_ROOT / "wiki"
AUDIT_ROOT = WIKI_ROOT / "audit"
ROOT_OBSIDIAN = REPO_ROOT / ".obsidian"
CHANGELOG_FILES = (
    AUDIT_ROOT / "product-change-log.md",
    AUDIT_ROOT / "infra-change-log.md",
)
TEMPLATE_SNIPPETS = {
    "adr-note-template.md",
    "product-change-log-entry-template.md",
    "infra-change-log-entry-template.md",
    "daily-capture-template.md",
}
COMMON_REQUIRED_KEYS = (
    "title",
    "page_type",
    "status",
    "updated",
    "summary",
    "source_paths",
)
DECISION_REQUIRED_KEYS = (
    "decision_id",
    "decision_date",
    "decision_type",
    "decision_status",
    "supersedes",
    "superseded_by",
    "related_pages",
    "source_paths",
    "artifact_paths",
)
CHANGELOG_REQUIRED_PREFIXES = (
    "- change_type:",
    "- summary:",
    "- affected_areas:",
    "- decision_refs:",
    "- evidence:",
)
PRODUCT_MAJOR_PREFIXES = (
    "product_pipeline/src/product_pipeline/",
    "product_pipeline/configs/",
    "product_pipeline/calibration/",
    "product_pipeline/BALL_TRACKER_HYBRID_MODERATE.md",
    "data/finetune/cam1_open_ground_v1/",
    "data_output/ball_track_v2_gt/",
)
INFRA_MAJOR_PREFIXES = (
    "product_pipeline/src/product_pipeline/api_server.py",
    "product_pipeline/src/product_pipeline/api_service.py",
    "product_pipeline/src/product_pipeline/job_worker.py",
    "product_pipeline/docs/",
    "product_pipeline/web/frontend_reference/",
    "product_pipeline/scripts/api_",
    "product_pipeline/scripts/run_api.sh",
    "product_pipeline/scripts/run_worker.sh",
    "product_pipeline/Dockerfile",
)
DECISION_TRIGGER_FILES = {
    "product_pipeline/PRODUCT_DECISIONS.md",
}
EXTERNALIZED_PATH_PREFIXES = (
    "data/finetune/",
    "data/test_videos/",
    "data_output/",
    "datasets/",
    "models/",
    "notebooks/",
    "pipelines/",
    # Legacy workspaces removed from version control. Research pages still cite
    # them as the historical record of rejected approaches, and those citations
    # stay meaningful even though the files are no longer in the repo.
    "metric_conversion/",
    "multi-cam-tracker/",
)


class VerificationFailure(Exception):
    def __init__(self, errors: list[str]) -> None:
        super().__init__("\n".join(errors))
        self.errors = errors


def _split_frontmatter(text: str, path: Path) -> tuple[list[str], str]:
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        raise ValueError(f"{path}: missing frontmatter start delimiter")
    for idx in range(1, len(lines)):
        if lines[idx].strip() == "---":
            return lines[1:idx], "\n".join(lines[idx + 1 :])
    raise ValueError(f"{path}: missing frontmatter end delimiter")


def _strip_quotes(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
        return value[1:-1]
    return value


def parse_frontmatter(text: str, path: Path) -> tuple[dict[str, object], str]:
    block, body = _split_frontmatter(text, path)
    data: dict[str, object] = {}
    current_key: str | None = None
    for raw_line in block:
        if not raw_line.strip():
            continue
        if raw_line.startswith("  - "):
            if current_key is None or not isinstance(data.get(current_key), list):
                raise ValueError(f"{path}: list item without list key: {raw_line}")
            cast_list = data[current_key]
            assert isinstance(cast_list, list)
            cast_list.append(_strip_quotes(raw_line[4:].strip()))
            continue
        if raw_line.startswith(" ") or raw_line.startswith("\t"):
            raise ValueError(f"{path}: unsupported indented frontmatter line: {raw_line}")
        if ":" not in raw_line:
            raise ValueError(f"{path}: malformed frontmatter line: {raw_line}")
        key, raw_value = raw_line.split(":", 1)
        key = key.strip()
        value = raw_value.strip()
        if not value:
            data[key] = []
            current_key = key
        else:
            data[key] = _strip_quotes(value)
            current_key = None
    return data, body


def iter_wiki_pages(repo_root: Path) -> Iterable[Path]:
    for path in sorted((repo_root / "wiki").rglob("*.md")):
        if ".obsidian" in path.parts:
            continue
        if path.parent == repo_root / "wiki" / "templates" and path.name in TEMPLATE_SNIPPETS:
            continue
        yield path


def build_wikilink_index(repo_root: Path) -> dict[str, list[Path]]:
    index: dict[str, list[Path]] = {}
    for path in iter_wiki_pages(repo_root):
        key = path.stem
        index.setdefault(key, []).append(path.resolve())
        relative = path.relative_to(repo_root).as_posix()
        no_suffix = str(Path(relative).with_suffix(""))
        index.setdefault(no_suffix, []).append(path.resolve())
    return index


def _resolve_repo_reference(repo_root: Path, raw_path: str) -> Path:
    path = Path(raw_path)
    return path if path.is_absolute() else repo_root / path


def _is_externalized_reference(repo_root: Path, path: Path) -> bool:
    try:
        relative = path.resolve().relative_to(repo_root.resolve()).as_posix()
    except ValueError:
        return False
    return any(relative.startswith(prefix) for prefix in EXTERNALIZED_PATH_PREFIXES)


def verify_root_obsidian_settings(repo_root: Path) -> list[str]:
    errors: list[str] = []
    core_plugins_path = repo_root / ".obsidian" / "core-plugins.json"
    templates_path = repo_root / ".obsidian" / "templates.json"
    daily_notes_path = repo_root / ".obsidian" / "daily-notes.json"
    for path in (core_plugins_path, templates_path, daily_notes_path):
        if not path.exists():
            errors.append(f"Missing Obsidian config file: {path.relative_to(repo_root)}")
    if errors:
        return errors

    core_plugins = json.loads(core_plugins_path.read_text(encoding="utf-8"))
    for plugin_name in ("templates", "daily-notes"):
        if not core_plugins.get(plugin_name):
            errors.append(
                f"Obsidian core plugin '{plugin_name}' is not enabled in {core_plugins_path.relative_to(repo_root)}"
            )

    templates_cfg = json.loads(templates_path.read_text(encoding="utf-8"))
    if templates_cfg.get("folder") != "wiki/templates":
        errors.append("Obsidian templates folder must be 'wiki/templates'")

    daily_cfg = json.loads(daily_notes_path.read_text(encoding="utf-8"))
    if daily_cfg.get("folder") != "wiki/audit/daily":
        errors.append("Obsidian daily notes folder must be 'wiki/audit/daily'")
    if daily_cfg.get("template") != "wiki/templates/daily-capture-template.md":
        errors.append("Obsidian daily notes template must be 'wiki/templates/daily-capture-template.md'")

    return errors


def verify_wiki_pages(repo_root: Path) -> list[str]:
    errors: list[str] = []
    for path in iter_wiki_pages(repo_root):
        text = path.read_text(encoding="utf-8")
        try:
            frontmatter, body = parse_frontmatter(text, path)
        except ValueError as exc:
            errors.append(str(exc))
            continue

        for key in COMMON_REQUIRED_KEYS:
            if key not in frontmatter:
                errors.append(f"{path.relative_to(repo_root)}: missing frontmatter key '{key}'")
        source_paths = frontmatter.get("source_paths")
        if not isinstance(source_paths, list):
            errors.append(f"{path.relative_to(repo_root)}: 'source_paths' must be a list")
        else:
            for raw_ref in source_paths:
                ref_path = _resolve_repo_reference(repo_root, str(raw_ref))
                if not ref_path.exists() and not _is_externalized_reference(repo_root, ref_path):
                    errors.append(f"{path.relative_to(repo_root)}: source_paths entry does not exist: {raw_ref}")

        artifact_paths = frontmatter.get("artifact_paths", [])
        if artifact_paths and not isinstance(artifact_paths, list):
            errors.append(f"{path.relative_to(repo_root)}: 'artifact_paths' must be a list when present")
        elif isinstance(artifact_paths, list):
            for raw_ref in artifact_paths:
                ref_path = _resolve_repo_reference(repo_root, str(raw_ref))
                if not ref_path.exists() and not _is_externalized_reference(repo_root, ref_path):
                    errors.append(f"{path.relative_to(repo_root)}: artifact_paths entry does not exist: {raw_ref}")

        if "## Read Next" not in body:
            errors.append(f"{path.relative_to(repo_root)}: missing '## Read Next' section")

    return errors


def verify_decision_pages(repo_root: Path) -> list[str]:
    errors: list[str] = []
    decisions_dir = repo_root / "wiki" / "audit" / "decisions"
    for path in sorted(decisions_dir.glob("*.md")):
        frontmatter, _body = parse_frontmatter(path.read_text(encoding="utf-8"), path)
        for key in DECISION_REQUIRED_KEYS:
            if key not in frontmatter:
                errors.append(f"{path.relative_to(repo_root)}: missing decision frontmatter key '{key}'")
        related_pages = frontmatter.get("related_pages")
        if related_pages is not None and not isinstance(related_pages, list):
            errors.append(f"{path.relative_to(repo_root)}: 'related_pages' must be a list")
        elif isinstance(related_pages, list):
            for raw_ref in related_pages:
                related_path = _resolve_repo_reference(repo_root, str(raw_ref))
                if not related_path.exists():
                    errors.append(f"{path.relative_to(repo_root)}: related_pages entry does not exist: {raw_ref}")
    return errors


def _extract_markdown_links(text: str) -> list[str]:
    return re.findall(r"(?<!!)\[[^\]]+\]\(([^)]+)\)", text)


def _extract_wikilinks(text: str) -> list[str]:
    return re.findall(r"\[\[([^\]]+)\]\]", text)


def _resolve_markdown_link(repo_root: Path, page_path: Path, target: str) -> Path | None:
    target_path = target.split("#", 1)[0].strip()
    if not target_path or re.match(r"^[a-z]+://", target_path):
        return None
    path = Path(target_path)
    if not path.is_absolute():
        path = (page_path.parent / path).resolve()
    return path


def _resolve_wikilink(repo_root: Path, target: str, index: dict[str, list[Path]]) -> Path:
    clean = target.split("|", 1)[0].split("#", 1)[0].strip()
    if not clean:
        raise ValueError("Empty wikilink target")
    if "/" in clean:
        path = repo_root / clean
        if path.suffix != ".md":
            path = path.with_suffix(".md")
        if path.exists():
            return path.resolve()
        raise ValueError(f"Unresolved wikilink target: {clean}")

    candidates = index.get(clean, [])
    if len(candidates) == 1:
        return candidates[0]
    raise ValueError(f"Unresolved or ambiguous wikilink target: {clean}")


def _iter_changelog_sections(text: str) -> list[tuple[str, str]]:
    matches = list(re.finditer(r"^## \[(\d{4}-\d{2}-\d{2})\].*$", text, flags=re.MULTILINE))
    sections: list[tuple[str, str]] = []
    for idx, match in enumerate(matches):
        start = match.start()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        sections.append((match.group(1), text[start:end].strip()))
    return sections


def _find_prefixed_line(section: str, prefix: str) -> str | None:
    for line in section.splitlines():
        if line.startswith(prefix):
            return line
    return None


def verify_changelog_pages(repo_root: Path) -> list[str]:
    errors: list[str] = []
    wikilink_index = build_wikilink_index(repo_root)
    for path in CHANGELOG_FILES:
        text = path.read_text(encoding="utf-8")
        sections = _iter_changelog_sections(text)
        if not sections:
            errors.append(f"{path.relative_to(repo_root)}: changelog has no dated entries")
            continue
        for _date, section in sections:
            for prefix in CHANGELOG_REQUIRED_PREFIXES:
                if prefix not in section:
                    errors.append(f"{path.relative_to(repo_root)}: changelog entry missing '{prefix}'")
            affected_line = _find_prefixed_line(section, "- affected_areas:")
            evidence_line = _find_prefixed_line(section, "- evidence:")
            if affected_line and "[[" not in affected_line and "](" not in affected_line:
                errors.append(f"{path.relative_to(repo_root)}: affected_areas line must contain at least one link")
            if evidence_line and "[[" not in evidence_line and "](" not in evidence_line:
                errors.append(f"{path.relative_to(repo_root)}: evidence line must contain at least one link")
            decision_line = _find_prefixed_line(section, "- decision_refs:")
            if (
                decision_line
                and "none" not in decision_line
                and "[[" not in decision_line
                and "](" not in decision_line
            ):
                errors.append(f"{path.relative_to(repo_root)}: decision_refs must contain a link or 'none'")

            for link in _extract_markdown_links(section):
                resolved = _resolve_markdown_link(repo_root, path, link)
                if (
                    resolved is not None
                    and not resolved.exists()
                    and not _is_externalized_reference(repo_root, resolved)
                ):
                    errors.append(f"{path.relative_to(repo_root)}: unresolved markdown link target: {link}")
            for wikilink in _extract_wikilinks(section):
                try:
                    _resolve_wikilink(repo_root, wikilink, wikilink_index)
                except ValueError as exc:
                    errors.append(f"{path.relative_to(repo_root)}: {exc}")
    return errors


def _matches_prefix(path: str, prefixes: tuple[str, ...]) -> bool:
    return any(path == prefix or path.startswith(prefix) for prefix in prefixes)


def verify_major_change_guard(changed_paths: list[str]) -> list[str]:
    normalized = sorted({path for path in changed_paths if path})
    errors: list[str] = []
    has_product_major = any(_matches_prefix(path, PRODUCT_MAJOR_PREFIXES) for path in normalized)
    has_infra_major = any(_matches_prefix(path, INFRA_MAJOR_PREFIXES) for path in normalized)
    has_decision_trigger = any(path in DECISION_TRIGGER_FILES for path in normalized)
    if not (has_product_major or has_infra_major or has_decision_trigger):
        return errors

    has_wiki_update = any(path.startswith("wiki/") for path in normalized)
    has_audit_update = any(path.startswith("wiki/audit/") for path in normalized)
    if not has_wiki_update:
        errors.append("Major change detected but no wiki page update was found under wiki/")
    if not has_audit_update:
        errors.append("Major change detected but no audit update was found under wiki/audit/")
    if has_product_major and "wiki/audit/product-change-log.md" not in normalized:
        errors.append("Major product change detected but wiki/audit/product-change-log.md was not updated")
    if has_infra_major and "wiki/audit/infra-change-log.md" not in normalized:
        errors.append("Major infra change detected but wiki/audit/infra-change-log.md was not updated")
    if has_decision_trigger and not any(path.startswith("wiki/audit/decisions/") for path in normalized):
        errors.append("Decision change detected but no ADR update was found under wiki/audit/decisions/")
    return errors


def collect_changed_paths(repo_root: Path, base_ref: str = "HEAD", staged: bool = False) -> list[str]:
    if staged:
        diff_cmd = ["git", "diff", "--name-only", "--cached", "--"]
    else:
        diff_cmd = ["git", "diff", "--name-only", base_ref, "--"]
    diff_output = subprocess.check_output(diff_cmd, cwd=repo_root, text=True)
    untracked_output = subprocess.check_output(
        ["git", "ls-files", "--others", "--exclude-standard"],
        cwd=repo_root,
        text=True,
    )
    paths = {line.strip() for line in diff_output.splitlines() if line.strip()}
    paths.update(line.strip() for line in untracked_output.splitlines() if line.strip())
    return sorted(paths)


def collect_changed_paths_for_range(repo_root: Path, diff_range: str) -> list[str]:
    diff_output = subprocess.check_output(
        ["git", "diff", "--name-only", diff_range, "--"],
        cwd=repo_root,
        text=True,
    )
    return sorted({line.strip() for line in diff_output.splitlines() if line.strip()})


def run_verification(
    repo_root: Path,
    *,
    changed_paths: list[str] | None = None,
    base_ref: str = "HEAD",
    diff_range: str | None = None,
    staged: bool = False,
    skip_diff_check: bool = False,
) -> dict[str, object]:
    errors: list[str] = []
    errors.extend(verify_root_obsidian_settings(repo_root))
    errors.extend(verify_wiki_pages(repo_root))
    errors.extend(verify_decision_pages(repo_root))
    errors.extend(verify_changelog_pages(repo_root))

    checked_paths: list[str] = []
    if not skip_diff_check:
        if changed_paths is not None:
            checked_paths = changed_paths
        elif diff_range is not None:
            checked_paths = collect_changed_paths_for_range(repo_root, diff_range)
        else:
            checked_paths = collect_changed_paths(repo_root, base_ref=base_ref, staged=staged)
        errors.extend(verify_major_change_guard(checked_paths))

    if errors:
        raise VerificationFailure(errors)

    decision_pages = sorted((repo_root / "wiki" / "audit" / "decisions").glob("*.md"))
    return {
        "status": "ok",
        "checked_pages": sum(1 for _ in iter_wiki_pages(repo_root)),
        "decision_pages": len(decision_pages),
        "changelog_pages": len(CHANGELOG_FILES),
        "changed_paths_checked": checked_paths,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Verify the Skillytics wiki audit contract")
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument("--base-ref", type=str, default="HEAD")
    parser.add_argument(
        "--diff-range", type=str, default=None, help="Git diff range to inspect for major-change guardrails"
    )
    parser.add_argument("--staged", action="store_true", help="Only inspect staged changes for major-change guardrails")
    parser.add_argument(
        "--changed-path",
        action="append",
        default=[],
        help="Explicit changed path to evaluate for guardrails. Repeat for multiple paths.",
    )
    parser.add_argument("--skip-diff-check", action="store_true", help="Skip major-change diff guardrail checks")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        summary = run_verification(
            args.repo_root.resolve(),
            changed_paths=args.changed_path or None,
            base_ref=args.base_ref,
            diff_range=args.diff_range,
            staged=bool(args.staged),
            skip_diff_check=bool(args.skip_diff_check),
        )
    except VerificationFailure as exc:
        print(json.dumps({"status": "error", "errors": exc.errors}, indent=2))
        return 1

    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
