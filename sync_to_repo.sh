#!/usr/bin/env bash
# Rebuild the explorer's data from the saved results, copy the page into the
# standalone GitHub Pages repo, then commit and push if anything changed.
#
# Usage:  ./sync_to_repo.sh [--no-build] [--no-push] [-m "commit message"]
# Repo:   $EXPLORER_REPO (default ~/code/sic-forcefield-explorer)
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="${EXPLORER_REPO:-$HOME/code/sic-forcefield-explorer}"
PY="${EXPLORER_PYTHON:-/opt/anaconda3/envs/ffd-roleC/bin/python}"
# Tests need only pytest; use the first Python that has it.
TESTPY=""
for c in "${EXPLORER_TEST_PYTHON:-}" "$PY" /opt/anaconda3/bin/python python3; do
  [ -n "$c" ] && "$c" -c "import pytest" 2>/dev/null && { TESTPY="$c"; break; }
done
BUILD=1 PUSH=1 MSG="Update explorer data"
while [ $# -gt 0 ]; do
  case "$1" in
    --no-build) BUILD=0 ;;
    --no-push)  PUSH=0 ;;
    -m)         MSG="$2"; shift ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
  shift
done

[ -d "$REPO/.git" ] || { echo "No git repo at $REPO" >&2; exit 1; }

if [ "$BUILD" = 1 ]; then
  echo "Rebuilding data..."
  (cd "$HERE" && "$PY" build_data.py 2>&1 | grep -v -i warning)
fi

echo "Running tests..."
if [ -n "$TESTPY" ]; then
  (cd "$HERE" && "$TESTPY" -m pytest -q -p no:cacheprovider tests) || { echo "Tests failed; nothing copied." >&2; exit 1; }
else
  echo "pytest not found; skipping tests (pip install pytest to run them)." >&2
fi

echo "Copying to ${REPO}..."
# Everything in explorer/ (page, data, exports, tests, CI workflow). Files that exist only
# in the repo, such as a LICENSE, are left alone; stale frames are removed.
rsync -a --exclude .git --exclude __pycache__ --exclude .pytest_cache --exclude .DS_Store \
  "$HERE/" "$REPO/"
rsync -a --delete "$HERE/frames/" "$REPO/frames/"
touch "$REPO/.nojekyll"

cd "$REPO"
git add -A
if git diff --cached --quiet; then
  echo "No changes to commit."
else
  git commit -q -m "$MSG"
  echo "Committed: $(git log -1 --oneline)"
fi
if [ "$PUSH" = 1 ]; then
  git push -q
  echo "Pushed to $(git remote get-url origin)"
fi
