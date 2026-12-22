#!/usr/bin/env bash
# Finishes a Renovate pull request. Renovate updates pyproject.toml and uv.lock but not
# requirements.txt, so its pull requests fail CI until the file is exported again (CONTRIBUTING.md §
# Check). This checks out the branch, locks and exports with the uv CI uses, runs CI's checks, then
# commits and pushes the result.
# Usage: scripts/finish_renovate_pr.sh [BRANCH]; the default is renovate/dependencies.
set -euo pipefail
cd "$(dirname "$0")/.."
branch=${1:-renovate/dependencies}
say() { echo "finish: $*"; }
fail() { echo "finish: $*" >&2; exit 1; }

[ -z "$(git status --porcelain)" ] || fail "the working tree has changes; commit or stash them first"
git fetch --quiet origin
git rev-parse --verify --quiet "refs/remotes/origin/$branch" >/dev/null ||
  fail "origin has no branch $branch; has Renovate opened its pull request yet?"
if git rev-parse --verify --quiet "refs/heads/$branch" >/dev/null; then
  git switch --quiet "$branch"
  # Renovate rewrites its branches; a local copy that is not an ancestor holds commits it dropped.
  git merge --quiet --ff-only "origin/$branch" ||
    fail "local $branch differs from origin's; delete it (git switch main && git branch -D $branch) and rerun"
else
  git switch --quiet --track "origin/$branch"
fi
[ "$(git rev-list --count "origin/$branch..HEAD")" = 0 ] ||
  fail "local $branch has commits that origin's lacks; push or drop them first"

# CI's uv, the version Renovate moves together with the image's (renovate.json).
uv_version=$(awk '/depName=ghcr.io\/astral-sh\/uv/ { getline; if (match($0, /"[0-9.]+"/)) print substr($0, RSTART + 1, RLENGTH - 2); exit }' \
  .gitea/workflows/ci.yml)
[ -n "$uv_version" ] || fail "found no uv version in .gitea/workflows/ci.yml"
say "$branch at $(git rev-parse --short HEAD), with uv $uv_version"

# uv puts the requested uv first on PATH, so the export and the checks run with it. The publication
# screen runs with the generic patterns only, unless PUBLICATION_SCREEN_PATTERNS is set.
uv run --no-project --quiet --with "uv==$uv_version" bash -c '
  set -e
  unset VIRTUAL_ENV # it names the wrapper environment, which the project commands should ignore
  uv lock
  scripts/export_requirements.sh
  uv sync --frozen --quiet
  uv run ruff check .
  uv run ruff format --check .
  uv run pytest -p no:warnings
  uv run python scripts/publication_screen.py
'

if git diff --quiet -- requirements.txt uv.lock; then
  say "requirements.txt and uv.lock already match; nothing to push"
  exit 0
fi
git diff --stat -- requirements.txt uv.lock
git add requirements.txt uv.lock
git commit --quiet -m "fix(deps): export requirements.txt again"
git push --quiet origin "HEAD:refs/heads/$branch"
say "pushed $(git rev-parse --short HEAD) to $branch; merge once CI is green"
