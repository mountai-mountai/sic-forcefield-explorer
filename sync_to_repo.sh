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

echo "Copying to ${REPO}..."
rsync -a --delete "$HERE/frames/" "$REPO/frames/"
cp "$HERE"/{index.html,data.json,atoms.json,build_data.py,sync_to_repo.sh,README.md} "$REPO/"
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
