#!/usr/bin/env bash
# Independent follow-up to openvitac_queue.sh. Do not edit the parent's pinned files.
set -Eeuo pipefail
repo="$(cd "$(dirname "$0")/.." && pwd)"
cd "$repo"
parent="$repo/external/stage1/queue-v1"
out="$repo/runs/ovt_queue_hk_v1"
store="$repo/external/stage1/queue-hk-v1"
py="$repo/external/venvs/openvitac-train/bin/python"
export PYTHONPATH="$repo/vtla_touch${PYTHONPATH:+:$PYTHONPATH}"
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
if [[ "${1:-}" != --worker ]]; then
    command -v flock >/dev/null
    [[ -x "$py" && -f "$parent/lock" && -d external/stage1/hl-v1/models ]] || {
        echo "[VTLA] Expected existing queue-v1, H-L models and uv training environment"; exit 1;
    }
    mkdir -p "$out" "$store"
    exec 9>"$store/lock"
    flock -n 9 || { echo "[VTLA] Already queued, see $out/state.txt"; exit 1; }
    echo STARTING > "$out/state.txt"
    nohup bash "$repo/scripts/openvitac_queue_hk.sh" --worker >> "$out/server.log" 2>&1 </dev/null &
    echo "[VTLA] pid=$! log=$out/server.log status=$out/state.txt"
    exit 0
fi
flock -n 9
phase=startup
progress() {
    phase="$*"
    echo "[VTLA] $(date -u +%FT%TZ) $phase" | tee "$out/state.txt"
}
trap 'rc=$?; if (( rc != 0 )); then progress "FAILED rc=$rc at $phase"; fi' EXIT
git rev-parse HEAD
if [[ ! -s "$store/source.sha256" ]]; then
    sha256sum scripts/openvitac_queue_hk.sh vtla_touch/tests/test_queue_hk.py \
        vtla_touch/vtla_touch/stage1/analysis/hk/*.py > "$store/source.tmp"
    mv "$store/source.tmp" "$store/source.sha256"
fi
sha256sum --quiet --check "$store/source.sha256"
progress "CPU tests"
"$py" -m pytest -q vtla_touch/tests/test_hl.py vtla_touch/tests/test_queue.py vtla_touch/tests/test_queue_hk.py
progress "Waiting for queue-v1"
# Hold the shared lock while reading the parent's immutable raw archives.
exec 8<"$parent/lock"
flock -s 8
cat runs/ovt_queue_v1/state.txt
sha256sum --quiet --check "$parent/source.sha256"
sha256sum --quiet --check "$store/source.sha256"
progress "Training B-time and comparing historical folds"
"$py" -m vtla_touch.stage1.analysis.hk train
progress "Evaluating frozen models on common-action scenes"
"$py" -m vtla_touch.stage1.analysis.hk evaluate
progress "DONE see $out/summary.txt"
