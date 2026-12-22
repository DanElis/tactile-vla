#!/usr/bin/env bash
# Подбор рендера камер: на A100 картинка зернистая (нет DLSS-RR, UniVTAC issue #16). По одному эпизоду на вариант
# N0VTLA_RENDER (см. pystack_run.py), первый кадр и видео складываются в runs/<время>_render_<вариант>/.
#   bash scripts/render_probe.sh            # off q1 q16 q64 n16
#   bash scripts/render_probe.sh q32
set -uo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
[ $# -gt 0 ] || set -- off q1 q16 q64 n16
unset N0VTLA_EXEC_STEPS N0VTLA_STEP_LIM N0VTLA_SPEED N0VTLA_CAM_NOISE N0VTLA_AIM_SHIFT_MM N0VTLA_UIPC_FRICTION
for v in "$@"; do
  r="$v"; [ "$v" = off ] && r=""
  rm -rf "$REPO/external/UniVTAC/eval_result/N0VTLA/first_obs"  # иначе при падении попадёт кадр прошлого варианта
  o="$REPO/runs/render_$v.out"
  N0VTLA_RENDER="$r" N=1 LABEL="render_$v" bash "$REPO/scripts/eval_n0vtla.sh" > "$o" 2>&1 < /dev/null
  code=$?
  echo "[N0VTLA] === рендер $v: код $code; $(grep -a 'eval exit code' "$o"); $(grep -a 'Final Result' "$o" | tail -1)"
  grep -a 'override render' "$o" | head -1
  [ "$code" = 0 ] || tail -15 "$o"
  out="$(sed -n 's/^==> //p' "$o" | tail -1)"
  src="$(sed -n 's/^\[N0VTLA\] видео: //p' "$o" | tail -1)"
  [ -n "$out" ] && [ -n "$src" ] && cp "$src"/*.mp4 "$out/" 2>/dev/null
done
echo "Дальше: git add -f runs/*_render_* && git commit -m 'run: render probe' -- runs && git pull --no-rebase --no-edit && git push"
