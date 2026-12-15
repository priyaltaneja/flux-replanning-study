#!/usr/bin/env bash
set -eu
test -d flux-action/src || { echo 'Prepare DROID with setup.sh first' >&2; exit 1; }
export GIT_LFS_SKIP_SMUDGE=1
test -d openpi || git clone --filter=blob:none https://github.com/Physical-Intelligence/openpi.git
git -C openpi checkout --detach 215abfb217dbac7d5f1273282331b9b1866c0479
(cd openpi && uv sync --frozen --no-dev --python 3.11)
source openpi/.venv/bin/activate
export PYTHONPATH="$PWD/flux-action/src${PYTHONPATH:+:$PYTHONPATH}"
