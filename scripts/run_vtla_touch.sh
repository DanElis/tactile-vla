#!/usr/bin/env bash
# vtla_touch, этап 1: установка, тесты, короткая проверка, подбор tau, 5 seed x {K = 6, K = 1}, критерии и графики.
#   bash scripts/run_vtla_touch.sh                        # всё сразу
#   bash scripts/run_vtla_touch.sh env test smoke         # только установка и проверка, без длинных обучений
#   RESUME=<время> bash scripts/run_vtla_touch.sh tau final eval   # продолжить прерванный прогон, готовое пропускается
# Шаги: env test smoke tau final eval; отдельно, по готовым весам: peaks (что за лишние пики)
# Настройки: GPU (0; GPU=cpu — без карты), WORKERS — обучений одновременно (5), THREADS — потоков на обучение (2).
# Isaac Sim не нужен, univtac_env.sh и forcebench_env.sh не подключать.
set -Eeuo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO/vtla_touch"
VENV="$REPO/external/venvs/vtla_touch"; PY="$VENV/bin/python"
WORKERS="${WORKERS:-5}"; THREADS="${THREADS:-2}"
GPU="${GPU:-0}"; [ "$GPU" = cpu ] && GPU=""
export CUDA_VISIBLE_DEVICES="$GPU" PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1
STAMP="${RESUME:-$(date +%Y%m%d_%H%M%S)}"
OUT="$REPO/runs/${STAMP}_vtla_touch_stage1"
log() { echo "[VTLA_TOUCH] $(date +%H:%M:%S) $*"; }
die() { echo "[VTLA_TOUCH] ОШИБКА: $*" >&2; exit 1; }
[ -z "${RESUME:-}" ] || [ -d "$OUT" ] || die "нет прогона $OUT"
STEPS=("$@"); [ ${#STEPS[@]} -gt 0 ] || STEPS=(env test smoke tau final eval)
for s in "${STEPS[@]}"; do case "$s" in env|test|smoke|tau|final|eval|peaks) ;; *) die "нет шага '$s'" ;; esac; done
mkdir -p "$OUT"
exec > >(tee -a "$OUT/run.log") 2>&1
CUR=""; SMOKE=""
trap 'log "упало на шаге: ${CUR:-?}. Лог: $OUT/run.log; продолжить: RESUME=$STAMP bash scripts/run_vtla_touch.sh <шаги>"' ERR
trap '[ -z "$SMOKE" ] || rm -rf "$SMOKE"' EXIT

step_env() {
  export PATH="$HOME/.local/bin:$PATH"
  command -v uv > /dev/null || die "нет uv"
  export UV_HTTP_TIMEOUT="${UV_HTTP_TIMEOUT:-300}" UV_HTTP_RETRIES="${UV_HTTP_RETRIES:-10}"
  [ -x "$PY" ] || uv venv --python 3.11 "$VENV"
  # torch 2.5.1 собран под CUDA 12.4 — как в окружении UniVTAC, с драйвером 550 работает
  uv pip install --python "$PY" torch==2.5.1 'numpy<3' pyyaml matplotlib pytest
  "$PY" - <<'P'
import torch
ok = torch.cuda.is_available()
print(f"[VTLA_TOUCH] torch {torch.__version__}, карта: {torch.cuda.get_device_name(0) if ok else 'НЕТ, считаем на процессоре'}")
P
}
step_test()  { "$PY" -m pytest -q; }
step_smoke() {   # тот же путь, что и настоящий прогон, но на крошечных данных; числа ничего не значат
  SMOKE="$(mktemp -d)"
  "$PY" scripts/run_many.py smoke --out "$SMOKE" --workers "$WORKERS" --threads "$THREADS"
  "$PY" scripts/eval_forecast.py --runs "$SMOKE/smoke" --out "$SMOKE" > "$SMOKE/eval.log" 2>&1 || { tail -n 40 "$SMOKE/eval.log"; false; }
  [ -s "$SMOKE/forecasts.png" ] && [ -s "$SMOKE/calibration.png" ]
  log "короткая проверка прошла"
}
step_tau() {
  "$PY" scripts/run_many.py tau --out "$OUT" --workers "$WORKERS" --threads "$THREADS"
  "$PY" scripts/eval_forecast.py --tau "$OUT"
}
step_final() {
  [ -f "$OUT/tau.json" ] || die "сначала шаг tau"
  "$PY" scripts/run_many.py final --out "$OUT" --workers "$WORKERS" --threads "$THREADS"
}
step_eval()  { "$PY" scripts/eval_forecast.py --runs "$OUT/stage1" --out "$OUT"; }
step_peaks() { "$PY" scripts/diagnose_peaks.py --runs "$OUT/stage1"; }

log "коммит $(git rev-parse --short HEAD), результаты: $OUT"
for CUR in "${STEPS[@]}"; do log "=== $CUR"; "step_$CUR"; done
log "готово: $OUT"
echo "Дальше: git add runs && git commit -m \"run: vtla_touch, этап 1\" && git pull --no-rebase --no-edit && git push"
