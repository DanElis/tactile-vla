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
    pilot|retry|screen|layout|collect|audit|train|test|setup) ;;
    *) echo "usage: bash scripts/openvitac_stage1.sh [pilot|retry|screen|layout|collect|audit|train|test|setup]"; exit 2 ;;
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
check_cuda() {
    local simpy="$envs/openvitac/bin/python" driver backend python
    check_sim
    nvidia-smi --query-gpu=name,driver_version --format=csv
    driver="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | sed -n '1s/\..*//p')"
    [[ "$driver" =~ ^[0-9]+$ ]] || { echo '[VTLA] Cannot identify NVIDIA driver'; exit 1; }
    backend="$("$simpy" -c 'import torch; print(torch.version.cuda)')"
    echo "[VTLA] driver branch=$driver simulation torch CUDA=$backend"
    if (( driver >= 525 && driver < 580 )) && [[ "$backend" == 13.* ]]; then
        # OpenViTac pins the CUDA 13 build. Keep the same PyTorch release.
        # record uses --no-sync so the lock cannot undo this environment override.
        uv pip install --python "$simpy" --index https://download.pytorch.org/whl/cu128 \
            'torch==2.11.0+cu128' 'torchvision==0.26.0+cu128' 'torchaudio==2.11.0+cu128'
    fi
    for python in "$simpy" "$py"; do
        "$python" - <<'PY'
import sys
import torch
print(f"[VTLA] {sys.executable} torch={torch.__version__} CUDA={torch.version.cuda}")
torch.cuda.init()
print(f"[VTLA] {torch.cuda.get_device_name()} CUDA smoke={torch.ones(1, device='cuda').item()}")
PY
    done
}
setup() {
    if [[ ! -d "$sim" ]]; then
        git clone --no-checkout https://github.com/FVL-Repo/OpenViTac.git "$sim"
        git -C "$sim" checkout --detach "$rev"
    fi
    check_sim
    sync_sim
    if [[ ! -x "$py" ]]; then uv venv --python 3.12 "$envs/openvitac-train"; fi
    uv pip install --python "$py" torch==2.8.0 numpy==2.2.6 pytest==8.4.2 pyyaml==6.0.2
    check_cuda
}
tests() {
    "$py" -m pytest -q vtla_touch/tests/test_openvitac.py
}
cache_extensions() {
    # OpenViTac pins isaacsim[all] without the optional offline Kit extensions.
    # Add only the three cache wheels, preserving the selected CUDA backend.
    local simpy="$envs/openvitac/bin/python"
    echo "[VTLA] Checking Isaac Sim 6.1 extension cache"
    uv pip install --python "$simpy" --no-deps --index-url https://pypi.nvidia.com \
        isaacsim-extscache-kit==6.1.0.0 isaacsim-extscache-kit-sdk==6.1.0.0 \
        isaacsim-extscache-physics==6.1.0.0
    "$simpy" - <<'PY'
from importlib.metadata import distribution

for name in ("kit", "kit-sdk", "physics"):
    dist = distribution("isaacsim-extscache-" + name)
    print(f"[VTLA] {dist.name} {dist.version}")
    for path in dist.files or ():
        if "omni.ujitso.default" in str(path) and path.name == "extension.toml":
            print(f"[VTLA] local Kit extension: {dist.locate_file(path)}")
PY
}
record() {
    check_sim
    cache_extensions
    # Avoid exposing the same A100 twice to Kit via multiple Vulkan ICDs.
    if [[ -z "${VK_ICD_FILENAMES:-}${VK_DRIVER_FILES:-}" ]]; then
        local icd
        for icd in /etc/vulkan/icd.d/nvidia_icd.json /usr/share/vulkan/icd.d/nvidia_icd.json \
                   "$HOME/.local/share/vulkan/icd.d/nvidia_icd.json"; do
            if [[ -f "$icd" ]]; then export VK_ICD_FILENAMES="$icd" VK_DRIVER_FILES="$icd"; break; fi
        done
    fi
    if [[ "$mode" == layout ]]; then
        (cd "$sim" && uv run --no-sync python -m vtla_touch.stage1.randomization \
            "$out" "$repo/external/stage1/layout-v1")
    else
        (cd "$sim" && uv run --no-sync python -m vtla_touch.stage1.collect "$raw" "$@")
    fi
}
offline() {
    uv pip freeze --python "$py" > "$out/packages.txt"
    "$py" -m vtla_touch.stage1.run "$mode" "$raw" "$out" "$@"
}
case "$mode" in
    setup) setup ;;
    test) tests ;;
    pilot) setup; tests; record --pilot; offline ;;
    retry) check_cuda; tests; record --pilot; mode=pilot; offline ;;
    layout) check_cuda; tests; record ;;
    screen)
        check_cuda
        tests
        record --screen
        "$py" scripts/inspect_openvitac.py --screen | tee "$out/screen.txt"
        ;;
    collect) check_cuda; record; mode=audit; offline ;;
    audit) offline ;;
    train) tests; offline --store "$repo/external/stage1/${out##*/}" ;;
esac
