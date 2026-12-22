#!/usr/bin/env bash
# Idempotent LabRat install: clone @ pinned SHA, apply labrat.patch, build py3.12 venv with pins.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
V="$HERE/../../vendor"; mkdir -p "$V"; cd "$V"
[ -d labrat/.git ] || git clone https://github.com/esagduyu/labrat.git labrat
cd labrat
git checkout -q "$(cat "$HERE/LABRAT_SHA")"
if git apply --check "$HERE/labrat.patch" 2>/dev/null; then git apply "$HERE/labrat.patch"; else echo "patch already applied (or tree modified)"; fi
[ -d .venv ] || python3.12 -m venv .venv
.venv/bin/pip install -q -e . -r "$HERE/pins.txt"
echo "LabRat ready: $(pwd)"
