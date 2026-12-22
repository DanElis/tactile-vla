#!/usr/bin/env bash
# Серия экспериментов с n0_VTLA_insert_hole: одно изменение за раз, одни и те же seed. Описание: docs/EXPERIMENTS.md
#   bash scripts/experiments.sh                    # всё подряд (N=20 эпизодов на условие)
#   bash scripts/experiments.sh base chunk25       # только эти условия
#   N=3 bash scripts/experiments.sh base speed2    # короткая проба
# Уже посчитанное с тем же N пропускается (после обрыва просто запустить снова); FORCE=1 — пересчитать.
set -uo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
export N="${N:-20}" TIMEOUT_MIN="${TIMEOUT_MIN:-150}"
# чужие значения из окружения не должны попасть в «базовый» прогон
unset N0VTLA_EXEC_STEPS N0VTLA_STEP_LIM N0VTLA_SPEED N0VTLA_CAM_NOISE N0VTLA_AIM_SHIFT_MM N0VTLA_UIPC_FRICTION
TAG="${N0VTLA_RENDER:+-$N0VTLA_RENDER}"  # другой рендер — отдельная серия и таблица (runs/experiments-<рендер>.md)
ALL=(base chunk25 chunk10 chunk10long speed05 speed2 fric025 noise25 aim5)
params() {
  case "$1" in
    base)    ;;
    chunk25) echo N0VTLA_EXEC_STEPS=25 ;;
    chunk10) echo N0VTLA_EXEC_STEPS=10 ;;
    chunk10long) echo N0VTLA_EXEC_STEPS=10 N0VTLA_STEP_LIM=900 ;;
    speed05) echo N0VTLA_SPEED=0.5 ;;
    speed2)  echo N0VTLA_SPEED=2 ;;
    fric025) echo N0VTLA_UIPC_FRICTION=0.25 ;;
    noise25) echo N0VTLA_CAM_NOISE=25 ;;
    aim5)    echo N0VTLA_AIM_SHIFT_MM=5 ;;
    *) return 1 ;;
  esac
}
[ $# -gt 0 ] || set -- "${ALL[@]}"
for e in "$@"; do params "$e" >/dev/null || { echo "[N0VTLA] нет условия '$e'; есть: ${ALL[*]}"; exit 2; }; done
mkdir -p "$REPO/runs"
for e in "$@"; do
  label="exp_${e}_n$N$TAG"
  if [ "${FORCE:-0}" != 1 ] && grep -qs "Final Result" "$REPO"/runs/*_"$label"/log.log; then
    echo "[N0VTLA] === $e: уже есть, пропускаю (FORCE=1 — пересчитать)"; continue
  fi
  echo "[N0VTLA] === $e ($(params "$e")) $(date +%H:%M)"
  # shellcheck disable=SC2046
  env LABEL="$label" $(params "$e") bash "$REPO/scripts/eval_n0vtla.sh" > "$REPO/runs/$label.out" 2>&1 < /dev/null
  code=$?
  grep -a "Final Result" "$REPO/runs/$label.out" | tail -1
  if [ "$code" != 0 ]; then
    echo "[N0VTLA] === $e: код $code, хвост runs/$label.out:"; tail -15 "$REPO/runs/$label.out"
  fi
done
python3 "$REPO/scripts/summarize_runs.py" "$REPO/runs" --n "$N$TAG"
python3 "$REPO/scripts/explain_failures.py" "$N$TAG"
