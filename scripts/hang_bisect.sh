#!/usr/bin/env bash
# Бисекция зависания UniVTAC в SimulationContext.play(): минимальные сцены Isaac Lab по вариантам.
#   bash scripts/hang_bisect.sh 2>&1 | tee runs/hang_bisect.log
# Каждый вариант — отдельный процесс под timeout (по умолчанию 5 мин, VARIANT_MIN), лог в runs/bisect_<имя>.log.
# Варианты: VARIANTS="cpu_none cuda_none ..." чтобы гонять не все.
set -uo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
VARIANT_MIN="${VARIANT_MIN:-5}"
mkdir -p "$REPO/runs"
# shellcheck disable=SC1091
source "$REPO/scripts/univtac_env.sh"
cd "$REPO"
declare -A ARGS=(
  [cpu_none]="--device cpu --camera none"
  [cuda_none]="--device cuda:0 --camera none"
  [cuda_ccd_none]="--device cuda:0 --ccd --camera none"
  [cpu_rgb]="--device cpu --camera rgb"
  [cpu_rgbd]="--device cpu --camera rgbd"
  [cuda_ccd_rgbd]="--device cuda:0 --ccd --camera rgbd"
)
ORDER=(${VARIANTS:-cpu_none cuda_none cuda_ccd_none cpu_rgb cpu_rgbd cuda_ccd_rgbd})
declare -A RES
for v in "${ORDER[@]}"; do
  log="runs/bisect_$v.log"
  echo "[N0VTLA] ===== $v: ${ARGS[$v]}  (timeout ${VARIANT_MIN} мин, лог $log)"
  t0=$SECONDS
  PYTHONUNBUFFERED=1 PYSTACK_FILE="runs/bisect_${v}_pystack.log" PYSTACK_EVERY=60 \
  timeout -k 60 "${VARIANT_MIN}m" python scripts/pystack_run.py scripts/hang_bisect.py ${ARGS[$v]} > "$log" 2>&1
  code=$?
  dt=$((SECONDS - t0))
  grep '^\[BISECT\]' "$log" | cut -c1-200
  if grep -q 'VERDICT OK' "$log"; then RES[$v]="OK (${dt}s)"
  elif [ $code -eq 124 ] || [ $code -eq 137 ]; then
    RES[$v]="HANG (timeout, ${dt}s)"
    echo "[N0VTLA] последний стек главного потока:"
    awk '/^Timeout \(/{buf=""} {buf=buf"\n"$0} END{print buf}' "runs/bisect_${v}_pystack.log" | grep -v '^$' | sed -n '1,12p' | cut -c1-200
  else
    RES[$v]="FAIL (code $code, ${dt}s)"
    grep -nE 'Traceback|Error|error:|Segmentation' "$log" | grep -vE 'Failed to read texture|libGLU|asset.browser|omni.kit.registry' | head -8 | cut -c1-300
  fi
done
echo "[N0VTLA] ===== итог:"
for v in "${ORDER[@]}"; do printf '[N0VTLA]   %-14s %s\n' "$v" "${RES[$v]}"; done
