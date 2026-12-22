#!/usr/bin/env bash
# Writes requirements.txt, the image's hash-locked runtime dependencies, from uv.lock (ADR-0002).
# CI runs it and fails when the committed requirements.txt differs from what it writes; it fails itself when
# uv.lock no longer matches pyproject.toml, which --frozen would export unchecked.
set -euo pipefail
cd "$(dirname "$0")/.."
uv export --locked --no-dev --no-emit-project --quiet --output-file requirements.txt
