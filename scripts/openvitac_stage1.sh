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
    night|ae|solo|fg|hl|mr)
        out="$repo/runs/ovt_${mode}_v1"
        store="$repo/external/stage1/$mode-v1"
        mkdir -p "$out" "$store"
        if [[ "$mode" == night ]]; then
            mkdir -p "$store/raw"
        else
            raw="$repo/external/stage1/night-v1/raw"
            [[ -d "$raw" && -x "$py" ]] || {
                echo "Expected recorded data at $raw and training environment at $py"; exit 1;
            }
        fi
        if [[ "${2:-}" != --worker ]]; then
            exec 9>"$store/lock"
            flock -n 9 || { echo "Already running. See $out/server.log"; exit 1; }
            echo "STARTING" > "$out/state.txt"
            nohup bash "$repo/scripts/openvitac_stage1.sh" "$mode" --worker \
                >> "$out/server.log" 2>&1 </dev/null &
            echo "[VTLA] pid=$! log=$out/server.log status=$out/state.txt"
            exit 0
        fi
        flock -n 9
        trap 'rc=$?; if (( rc != 0 )); then echo "[VTLA] FAILED rc=$rc at ${phase:-startup}" | tee "$out/state.txt"; fi' EXIT
        ;;
    pilot|retry|screen|layout|properties|touch|collect|audit|train|test|setup) ;;
    *) echo "usage: bash scripts/openvitac_stage1.sh [pilot|retry|screen|layout|night|ae|solo|fg|hl|mr|properties|touch|collect|audit|train|test|setup]"; exit 2 ;;
esac
if [[ "$mode" != night && "$mode" != ae && "$mode" != solo && "$mode" != fg && "$mode" != hl && "$mode" != mr ]]; then
    out="$repo/runs/$(date -u +%Y%m%d_%H%M%S)_ovt_$mode"
    mkdir -p "$out" "$envs"
    exec > >(tee "$out/server.log") 2>&1
fi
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
prepare_record() {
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
}
record() {
    prepare_record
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
progress() {
    phase="$*"
    echo "[VTLA] $(date -u +%FT%TZ) pid=$$ $phase" | tee "$out/state.txt"
}
block_complete() {
    "$py" - "$out/block-$1.json" "$store/raw" "$1" <<'PY'
import json
from pathlib import Path
import sys
from vtla_touch.stage1.protocol import PAIR_LABELS, REV, TASKS, paired_seeds

manifest, raw, block = sys.argv[1:]
if not Path(manifest).exists():
    sys.exit(1)
report = json.loads(Path(manifest).read_text())
if report["revision"] != REV:
    sys.exit(1)
for task in TASKS:
    for seed in paired_seeds(task, int(block)):
        key = f"{task}-{seed}"
        item = report["pairs"].get(key, {})
        if "pair" not in item or set(item["cases"]) != set(PAIR_LABELS[task]):
            sys.exit(1)
        for label in PAIR_LABELS[task]:
            if not (Path(raw) / f"{key}-{label}.npz").is_file():
                sys.exit(1)
PY
}
night() {
    local block attempt
    progress "Preflight"
    command -v timeout
    export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
    df -h "$store"
    if [[ -f "$store/source.sha256" ]]; then
        sha256sum --check --quiet "$store/source.sha256"
    else
        sha256sum scripts/openvitac_stage1.sh vtla_touch/vtla_touch/{*.py,model/*.py,stage1/*.py} > "$store/source.tmp"
    fi
    check_cuda
    tests
    uv pip freeze --python "$py" > "$out/packages.txt"
    "$py" -m vtla_touch.stage1.run smoke "$repo/external/stage1/layout-v1" "$out"
    prepare_record
    if [[ ! -f "$store/source.sha256" ]]; then
        mv "$store/source.tmp" "$store/source.sha256"
    fi
    for block in {0..9}; do
        if ! block_complete "$block"; then
            for attempt in 1 2; do
                progress "Collect block $((block+1))/10 attempt $attempt"
                sha256sum --check --quiet "$store/source.sha256"
                if (cd "$sim" && timeout -k 60s 150m uv run --no-sync python \
                    -m vtla_touch.stage1.randomization "$out" "$store/raw" --block "$block") \
                    && block_complete "$block"; then
                    break
                fi
                echo "[VTLA] block $block did not finish cleanly"
                if (( attempt == 2 )); then return 1; fi
                sleep 15
            done
        fi
        progress "Recorded $(((block+1)*50))/500"
        if (( block == 0 )); then
            progress "Audit first 50 episodes"
            "$py" -m vtla_touch.stage1.run first-block "$store/raw" "$out"
        fi
    done
    progress "Audit and train K=1 vs K=6"
    sha256sum --check --quiet "$store/source.sha256"
    "$py" -m vtla_touch.stage1.run paired "$store/raw" "$out" --store "$store/models"
    progress "DONE $(grep -m1 '"verdict"' "$out/summary.json")"
}
compare_heads() {
    progress "A-E tests"
    export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
    uv pip freeze --python "$py" > "$out/packages.txt"
    "$py" -m pytest -q vtla_touch/tests/test_openvitac.py vtla_touch/tests/test_compare.py
    progress "A-E grouped cross-validation"
    "$py" -m vtla_touch.stage1.compare "$raw" "$out" "$store/models"
    progress "DONE $(grep -m1 '"verdict"' "$out/summary.json")"
}
case "$mode" in
    properties|touch)
        export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
        checks=(vtla_touch/tests/test_properties.py)
        options=()
        if [[ "$mode" == touch ]]; then
            checks+=(vtla_touch/tests/test_touch_probe.py)
            options=(--plot-seed "${2:-0}")
        fi
        "$py" -m pytest -q "${checks[@]}"
        "$py" -m "vtla_touch.stage1.analysis.$mode" "$repo/external/stage1/night-v1/raw" \
            "$repo/runs/ovt_ae_v1" "$repo/external/stage1/ae-v1/models" "$out" "${options[@]}"
        if [[ "$mode" == touch ]]; then
            cp "$out/report.html" "$out/latest.tmp"
            mv "$out/latest.tmp" "$repo/runs/ovt_touch_latest.html"
            echo "[VTLA] Download and open runs/ovt_touch_latest.html"
        fi
        ;;
    fg|hl|mr)
        progress "Tests for $mode"
        export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
        uv pip freeze --python "$py" > "$out/packages.txt"
        "$py" -m pytest -q vtla_touch/tests/test_openvitac.py vtla_touch/tests/test_compare.py \
            vtla_touch/tests/test_properties.py vtla_touch/tests/test_solo.py "vtla_touch/tests/test_${mode}.py"
        progress "Training $mode"
        "$py" -m "vtla_touch.stage1.analysis.$mode" "$raw" "$repo/runs/ovt_ae_v1" \
            "$repo/runs/ovt_solo_v1" "$out" "$store/models"
        progress "DONE $mode"
        ;;
    solo)
        progress "Single-task tests"
        export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
        uv pip freeze --python "$py" > "$out/packages.txt"
        "$py" -m pytest -q vtla_touch/tests/test_openvitac.py vtla_touch/tests/test_compare.py \
            vtla_touch/tests/test_properties.py vtla_touch/tests/test_solo.py
        progress "Single-task B D E"
        "$py" -m vtla_touch.stage1.analysis.solo "$raw" "$repo/runs/ovt_ae_v1" \
            "$repo/external/stage1/ae-v1/models" "$out" "$store/models"
        progress "DONE $(grep -m1 '"verdict"' "$out/summary.json")"
        ;;
    ae) compare_heads ;;
    night) night ;;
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
