#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Install the repo-local Skillytics Codex skill into the local Codex skills directory.

Usage:
  ./scripts/install_codex_skill.sh [--copy] [--force]

Options:
  --copy   Copy the skill instead of creating a symlink.
  --force  Replace an existing target at the install path.
  --help   Show this help message.
EOF
}

MODE="symlink"
FORCE="false"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --copy)
      MODE="copy"
      shift
      ;;
    --force)
      FORCE="true"
      shift
      ;;
    --help|-h)
      usage
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage >&2
      exit 1
      ;;
  esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
SKILL_NAME="skillytics-product-pipeline"
SOURCE_DIR="${REPO_ROOT}/skills/${SKILL_NAME}"
CODEX_HOME_DIR="${CODEX_HOME:-${HOME}/.codex}"
TARGET_ROOT="${CODEX_HOME_DIR}/skills"
TARGET_DIR="${TARGET_ROOT}/${SKILL_NAME}"

if [[ ! -d "${SOURCE_DIR}" ]]; then
  echo "Skill source not found: ${SOURCE_DIR}" >&2
  exit 1
fi

mkdir -p "${TARGET_ROOT}"

if [[ -e "${TARGET_DIR}" || -L "${TARGET_DIR}" ]]; then
  if [[ "${FORCE}" != "true" ]]; then
    echo "Target already exists: ${TARGET_DIR}" >&2
    echo "Re-run with --force to replace it." >&2
    exit 1
  fi
  rm -rf "${TARGET_DIR}"
fi

if [[ "${MODE}" == "copy" ]]; then
  cp -R "${SOURCE_DIR}" "${TARGET_DIR}"
  echo "Copied skill to ${TARGET_DIR}"
else
  ln -s "${SOURCE_DIR}" "${TARGET_DIR}"
  echo "Symlinked skill to ${TARGET_DIR}"
fi

echo "Source of truth remains in the repo at ${SOURCE_DIR}"
