#!/bin/zsh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
GLOBAL_ENV_PATH="$HOME/.config/skillytics/gbrain.env"
REPO_ENV_PATH="$REPO_ROOT/.env.gbrain.local"
EXAMPLE_ENV_PATH="$REPO_ROOT/.env.gbrain.example"

load_env_file() {
  local env_path="$1"
  if [ -f "$env_path" ]; then
    set -a
    . "$env_path"
    set +a
  fi
}

load_env_file "$GLOBAL_ENV_PATH"
load_env_file "$REPO_ENV_PATH"

if command -v gbrain >/dev/null 2>&1; then
  GBRAIN_BIN="$(command -v gbrain)"
elif [ -x "$HOME/.bun/bin/gbrain" ]; then
  GBRAIN_BIN="$HOME/.bun/bin/gbrain"
else
  echo "gBrain is not installed. Install it or add it to PATH before starting the MCP server." >&2
  exit 1
fi

if [ "$#" -eq 0 ]; then
  set -- serve
fi

if [ "${1:-}" = "embed" ] && [ -z "${OPENAI_API_KEY:-}" ]; then
  cat >&2 <<EOF
OPENAI_API_KEY is required for gBrain embeddings.
Add it once to one of these local env files, then rerun:
- $GLOBAL_ENV_PATH (recommended machine-level location)
- $REPO_ENV_PATH (repo-local fallback, ignored by git)

Use $EXAMPLE_ENV_PATH as a format reference.
EOF
  exit 1
fi

exec "$GBRAIN_BIN" "$@"
