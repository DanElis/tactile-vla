#!/usr/bin/env bash
# Linux GPU server only. No robot interface. No implicit training.
set -Eeuo pipefail
repo="$(cd "$(dirname "$0")/.." && pwd)"
cd "$repo"
rev=7fd9bcaf39406aac03b161bef148c10770cc49cc
sim="$repo/external/OpenViTac"
envs="$repo/external/venvs"
py="$envs/openvitac-train/bin/python"
raw="$repo/external/stage1/episodes"
export PYTHONPATH="$repo/vtla_touch${PYTHONPATH:+:$PYTHONPATH}"
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export UV_PROJECT_ENVIRONMENT="$envs/openvitac"
export UV_HTTP_TIMEOUT="${UV_HTTP_TIMEOUT:-180}"
export UV_CONCURRENT_DOWNLOADS="${UV_CONCURRENT_DOWNLOADS:-6}"
mode="${1:-pilot}"
case "$mode" in
    pilot|collect|audit|train|test|setup) ;;
    *) echo "usage: bash scripts/openvitac_stage1.sh [pilot|collect|audit|train|test|setup]"; exit 2 ;;
esac
out="$repo/runs/$(date -u +%Y%m%d_%H%M%S)_ovt_$mode"
mkdir -p "$out" "$envs"
exec > >(tee "$out/server.log") 2>&1
echo "[VTLA] mode=$mode out=$out"
git rev-parse HEAD
git status --short -- vtla_touch scripts/openvitac_stage1.sh
check_sim() {
    [[ "$(git -C "$sim" rev-parse HEAD)" == "$rev" ]] || {
        echo "[VTLA] Expected clean OpenViTac at $rev in $sim"; exit 1;
    }
    git -C "$sim" diff --quiet HEAD -- packages uv.lock pyproject.toml
}
sync_sim() (
    cd "$sim"
    # Frozen wheel URLs bypass index selection. Keep the pinned versions and
    # SHA-256 digests, and restore the original lock even if uv fails.
    if grep -qF 'https://pypi.nvidia.cn/' uv.lock; then
        backup="$(mktemp ./uv.lock.original.XXXXXXXX)"
        cp -p uv.lock "$backup"
        trap 'mv -f -- "$backup" uv.lock' EXIT
        echo "[VTLA] Using pypi.nvidia.com for pinned NVIDIA downloads"
        sed 's|https://pypi\.nvidia\.cn/|https://pypi.nvidia.com/|g' "$backup" > uv.lock
    fi
    uv sync --frozen --no-dev --python 3.12
)
setup() {
    if [[ ! -d "$sim" ]]; then
        git clone --no-checkout https://github.com/FVL-Repo/OpenViTac.git "$sim"
        git -C "$sim" checkout --detach "$rev"
    fi
    check_sim
    sync_sim
    if [[ ! -x "$py" ]]; then uv venv --python 3.12 "$envs/openvitac-train"; fi
    uv pip install --python "$py" torch==2.8.0 numpy==2.2.6 pytest==8.4.2 pyyaml==6.0.2
}
tests() {
    "$py" -m pytest -q vtla_touch/tests/test_openvitac.py
}
record() {
    check_sim
    (cd "$sim" && uv run --no-sync python -m vtla_touch.stage1.collect "$raw" "$@")
}
offline() {
    uv pip freeze --python "$py" > "$out/packages.txt"
    "$py" -m vtla_touch.stage1.run "$mode" "$raw" "$out" "$@"
}
case "$mode" in
    setup) setup ;;
    test) tests ;;
    pilot) setup; tests; record --pilot; offline ;;
    collect) record; mode=audit; offline ;;
    audit) offline ;;
    train) tests; offline --store "$repo/external/stage1/${out##*/}" ;;
esac
