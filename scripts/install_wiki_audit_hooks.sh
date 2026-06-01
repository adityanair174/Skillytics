#!/bin/sh
set -eu

REPO_ROOT="$(git rev-parse --show-toplevel 2>/dev/null || pwd)"
HOOK_DIR="$REPO_ROOT/.git/hooks"

mkdir -p "$HOOK_DIR"

cat > "$HOOK_DIR/post-commit" <<'EOF'
#!/bin/sh
set -eu
REPO_ROOT="$(git rev-parse --show-toplevel 2>/dev/null || exit 0)"
cd "$REPO_ROOT" || exit 0
if command -v python3 >/dev/null 2>&1; then
  python3 scripts/generate_wiki_audit_draft.py --last-commit >/dev/null 2>&1 || true
  ./scripts/sync_repo_memory.sh sync-memory --allow-missing-gbrain --allow-missing-key >/dev/null 2>&1 || true
fi
EOF

cat > "$HOOK_DIR/post-merge" <<'EOF'
#!/bin/sh
set -eu
REPO_ROOT="$(git rev-parse --show-toplevel 2>/dev/null || exit 0)"
cd "$REPO_ROOT" || exit 0
if command -v python3 >/dev/null 2>&1; then
  python3 scripts/generate_wiki_audit_draft.py --base-ref ORIG_HEAD >/dev/null 2>&1 || true
  ./scripts/sync_repo_memory.sh sync-memory --allow-missing-gbrain --allow-missing-key >/dev/null 2>&1 || true
fi
EOF

cat > "$HOOK_DIR/pre-push" <<'EOF'
#!/bin/sh
set -eu
REPO_ROOT="$(git rev-parse --show-toplevel 2>/dev/null || exit 0)"
cd "$REPO_ROOT" || exit 0

status=0
while read local_ref local_sha remote_ref remote_sha
do
  [ -z "${local_sha:-}" ] && continue
  case "$local_sha" in
    0000000000000000000000000000000000000000) continue ;;
  esac

  if [ "${remote_sha:-}" = "0000000000000000000000000000000000000000" ]; then
    if git rev-parse --verify origin/HEAD >/dev/null 2>&1; then
      base_sha="$(git merge-base "$local_sha" origin/HEAD)"
      range="$base_sha..$local_sha"
    else
      range="$local_sha^..$local_sha"
    fi
  else
    range="$remote_sha..$local_sha"
  fi

  if ! python3 scripts/verify_wiki_audit.py --diff-range "$range"; then
    echo "wiki-audit: push blocked because the wiki/audit contract is not satisfied for $range" >&2
    status=1
  fi
done

exit "$status"
EOF

chmod +x "$HOOK_DIR/post-commit" "$HOOK_DIR/post-merge" "$HOOK_DIR/pre-push"
echo "Installed wiki audit hooks into $HOOK_DIR"
