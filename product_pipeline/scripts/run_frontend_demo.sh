#!/usr/bin/env bash
set -euo pipefail

PORT=5173
APP="frontend_reference"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --port)
      PORT="${2:-5173}"
      shift 2
      ;;
    --app)
      APP="${2:-frontend_reference}"
      shift 2
      ;;
    *)
      echo "Unknown argument: $1"
      exit 1
      ;;
  esac
done

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
FRONTEND_DIR="${ROOT_DIR}/web/${APP}"

if [[ ! -d "$FRONTEND_DIR" ]]; then
  echo "Frontend directory not found: $FRONTEND_DIR"
  echo "Available apps: frontend_reference, calibration_tool, post_game_report_v2"
  exit 1
fi

echo "Serving frontend from ${FRONTEND_DIR} on http://localhost:${PORT}"
if command -v python3 >/dev/null 2>&1; then
  python3 -m http.server "$PORT" --directory "$FRONTEND_DIR"
elif command -v python >/dev/null 2>&1; then
  python -m http.server "$PORT" --directory "$FRONTEND_DIR"
else
  echo "Neither python3 nor python is available on PATH."
  exit 1
fi
