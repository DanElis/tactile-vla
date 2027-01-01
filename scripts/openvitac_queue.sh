#!/usr/bin/env bash
# Existing server uv environments only. No package changes, no hardware control.
set -Eeuo pipefail
repo="$(cd "$(dirname "$0")/.." && pwd)"
cd "$repo"
out="$repo/runs/ovt_queue_v1"
store="$repo/external/stage1/queue-v1"
sim="$repo/external/OpenViTac"
py="$repo/external/venvs/openvitac-train/bin/python"
export UV_PROJECT_ENVIRONMENT="$repo/external/venvs/openvitac"
export PYTHONPATH="$repo/vtla_touch${PYTHONPATH:+:$PYTHONPATH}"
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
module=vtla_touch.stage1.analysis
mkdir -p "$out" "$store"
if [[ "${1:-}" != --worker ]]; then
    [[ -x "$py" && -d external/stage1/night-v1/raw ]] || { echo "Missing train env or night data"; exit 1; }
    command -v flock >/dev/null
    exec 9>"$store/lock"
    flock -n 9 || { echo "Queue already active, see $out/state.txt"; exit 1; }
    echo STARTING > "$out/state.txt"
    nohup bash "$repo/scripts/openvitac_queue.sh" --worker >> "$out/server.log" 2>&1 </dev/null &
    echo "[VTLA] pid=$! log=$out/server.log status=$out/state.txt"
    exit 0
fi
flock -n 9
phase=startup
progress() {
    phase="$*"
    echo "[VTLA] $(date -u +%FT%TZ) $phase" | tee "$out/state.txt" >> "$out/history.txt"
    cat "$out/state.txt"
}
trap 'rc=$?; if (( rc != 0 )); then progress "FAILED rc=$rc at $phase"; fi' EXIT
git rev-parse HEAD
if [[ ! -s "$store/source.sha256" ]]; then
    sha256sum scripts/openvitac_queue.sh vtla_touch/vtla_touch/{*.py,model/*.py,stage1/*.py,stage1/analysis/*.py} \
        vtla_touch/tests/test_queue.py > "$store/source.tmp"
    mv "$store/source.tmp" "$store/source.sha256"
fi
check() { sha256sum --quiet --check "$store/source.sha256"; }
check
progress "Unit tests"
"$py" -m pytest -q vtla_touch/tests/test_queue.py
for job in hl mr; do
    progress "Waiting for $job"
    lock="$repo/external/stage1/$job-v1/lock"
    if [[ -f "$lock" ]]; then flock -s "$lock" true; fi
    if ! grep -q "DONE $job" "runs/ovt_${job}_v1/state.txt"; then
        echo "[VTLA] $job did not finish normally. Checking available archives in S."
    fi
done
failed=()
run_job() {
    local job="$1"
    check
    progress "Running $job"
    if "$py" -m "$module.sweep" "$job"; then
        progress "Completed $job"
    else
        failed+=("$job")
        progress "ERROR $job. Continuing independent jobs"
    fi
}
record() {
    local block attempt
    [[ "$(git -C "$sim" rev-parse HEAD)" == 7fd9bcaf39406aac03b161bef148c10770cc49cc ]] || return 1
    git -C "$sim" diff --quiet HEAD -- packages uv.lock pyproject.toml || return 1
    if [[ -z "${VK_ICD_FILENAMES:-}${VK_DRIVER_FILES:-}" ]]; then
        local icd
        for icd in /etc/vulkan/icd.d/nvidia_icd.json /usr/share/vulkan/icd.d/nvidia_icd.json \
                   "$HOME/.local/share/vulkan/icd.d/nvidia_icd.json"; do
            if [[ -f "$icd" ]]; then export VK_ICD_FILENAMES="$icd" VK_DRIVER_FILES="$icd"; break; fi
        done
    fi
    for block in -1 {0..9}; do
        check || return 1
        if "$py" -m "$module.replay" "$store/raw" "$block" --check; then
            continue
        elif [[ $? != 3 ]]; then
            return 1
        fi
        for attempt in 1 2; do
            progress "T replay block=$block (-1 pilot, 0..9 evaluation) attempt=$attempt"
            df -h "$store"
            if (cd "$sim" && timeout -k 60s 240m uv run --no-sync python -m "$module.replay" \
                "$store/raw" "$block") && "$py" -m "$module.replay" "$store/raw" "$block" --check; then
                break
            fi
            if (( attempt == 2 )); then return 1; fi
            sleep 15
        done
    done
}
run_job S
run_job transfer
run_job context
if record; then
    run_job T
else
    failed+=("replay")
fi
if (( ${#failed[@]} )); then
    phase="incomplete: ${failed[*]}"
    exit 1
fi
progress "DONE S, transfer, context, T. Check T/U.json for event availability. Stop for stage 1 review."
