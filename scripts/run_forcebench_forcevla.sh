#!/usr/bin/env bash
# Прогон ForceVLA на ForceBench: сервер модели + симулятор, по задачам, со сводкой и видео.
#   bash scripts/run_forcebench_forcevla.sh weight_sort        # 10 попыток
#   N=20 bash scripts/run_forcebench_forcevla.sh all           # 7 задач по 20 (весь тест статьи: N=200)
#   FIRST=0 N=200 bash scripts/run_forcebench_forcevla.sh weight_sort    # на обучающих сценах (seed 0-199)
#   FORCE=mean N=200 bash scripts/run_forcebench_forcevla.sh weight_sort # вместо датчика силы постоянное среднее
# Настройки: N — попыток на задачу, FIRST — первый seed (300, как в статье), FORCE — real или mean, ENVS — копий сцены сразу (10),
#   VIDEOS — сколько видео на задачу (2), SIM_GPU / MODEL_GPU — номера карт (0 и 0),
#   MEM — доля памяти карты под модель (0.3), PORT (8010).
set -uo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO"
# shellcheck disable=SC1091
source scripts/forcebench_env.sh
N="${N:-10}"; ENVS="${ENVS:-10}"; VIDEOS="${VIDEOS:-2}"; PORT="${PORT:-8010}"; MEM="${MEM:-0.3}"
FIRST="${FIRST:-300}"; FORCE="${FORCE:-real}"
SIM_GPU="${SIM_GPU:-0}"; MODEL_GPU="${MODEL_GPU:-0}"
ALL=(weight_sort rattle_sort faucet_turn faucet_force_turn stove_turn_on stove_press_turn nut_thread)
TASKS=("$@"); [ ${#TASKS[@]} -eq 0 ] && TASKS=(weight_sort)
[ "${TASKS[0]}" = all ] && TASKS=("${ALL[@]}")
CKPT="$FB_WORK/checkpoints/ForceBench-ForceVLA/checkpoints"
MODEL_PY="$REPO/external/venvs/forcevla/bin/python"
[[ "$FIRST" =~ ^(0|[1-9][0-9]*)$ && "$N" =~ ^[1-9][0-9]*$ ]] || { echo "[FB] FIRST и N должны быть целыми числами"; exit 1; }
case "$FORCE" in real|mean) ;; *) echo "[FB] FORCE: real или mean, а не '$FORCE'"; exit 1 ;; esac
log() { echo "[FB] $(date +%H:%M:%S) $*"; }
[ -x "$MODEL_PY" ] && [ -n "${FORCEBENCH_SIM_PYTHON:-}" ] || { log "сначала bash scripts/install_forcebench_uv.sh"; exit 1; }
for t in "${TASKS[@]}"; do
  [ -d "$CKPT/$t/9999/params" ] || { log "нет весов $t: FB_TASKS=\"$t\" bash scripts/install_forcebench_uv.sh ckpt"; exit 1; }
done
if (exec 3<>"/dev/tcp/127.0.0.1/$PORT") 2>/dev/null; then log "порт $PORT занят, задайте PORT=другой"; exit 1; fi
STAMP="$(date +%Y%m%d_%H%M%S)"
LABEL="n$N"; [ "$FIRST" = 300 ] || LABEL="${LABEL}_seed$FIRST"; [ "$FORCE" = real ] || LABEL="${LABEL}_force-$FORCE"
OUT="$REPO/runs/${STAMP}_forcebench_forcevla_$LABEL"; RAW="$FB_WORK/data/eval_$STAMP"
mkdir -p "$OUT" "$RAW"
{ date -Is; echo "N=$N FIRST=$FIRST FORCE=$FORCE ENVS=$ENVS tasks=${TASKS[*]} MEM=$MEM"
  echo "tactile-vla $(git rev-parse --short HEAD) ForceBench $(git -C "$FB_SRC" rev-parse --short HEAD)"
  nvidia-smi --query-gpu=index,name,driver_version,memory.used,memory.total --format=csv,noheader; } > "$OUT/env.txt" 2>&1
SERVER=""
stop_server() {  # останавливаем только свой процесс
  [ -n "$SERVER" ] || return 0
  kill "$SERVER" 2>/dev/null; for _ in $(seq 20); do kill -0 "$SERVER" 2>/dev/null || break; sleep 1; done
  kill -9 "$SERVER" 2>/dev/null; wait "$SERVER" 2>/dev/null; SERVER=""
}
trap stop_server EXIT
trap 'exit 130' INT TERM
BAD=0
for t in "${TASKS[@]}"; do
  d="$OUT/$t"; mkdir -p "$d"
  log "=== $t: запускаю модель"
  env -u LD_LIBRARY_PATH -u LD_PRELOAD CUDA_VISIBLE_DEVICES="$MODEL_GPU" XLA_PYTHON_CLIENT_MEM_FRACTION="$MEM" OPENPI_DATA_HOME="$FB_WORK/openpi" \
    JAX_COMPILATION_CACHE_DIR="$FB_WORK/jax-cache" "$MODEL_PY" scripts/forcebench_serve_forcevla.py --source "$FB_SRC" --task "$t" \
    --checkpoint "$CKPT/$t/9999" --run-dir "$FB_WORK/scratch/forcevla" --port "$PORT" --force "$FORCE" > "$d/server.log" 2>&1 &
  SERVER=$!
  for _ in $(seq 300); do
    grep -q '\[FB\] готов' "$d/server.log" && break
    kill -0 "$SERVER" 2>/dev/null || break
    sleep 3
  done
  if ! grep -q '\[FB\] готов' "$d/server.log"; then
    log "модель не поднялась, хвост $d/server.log:"; tail -15 "$d/server.log"; stop_server; BAD=1; continue
  fi
  grep '\[FB\]' "$d/server.log"
  log "симулятор: $N попыток (seed $FIRST-$((FIRST + N - 1)), сила $FORCE) по $ENVS сразу. Прогресс: tail -f $RAW/$t/batch_*.log | grep --line-buffered VECTOR"
  t0=$SECONDS
  CUDA_VISIBLE_DEVICES="$SIM_GPU" FORCEBENCH_POLICY_HOST=127.0.0.1 FORCEBENCH_POLICY_PORT="$PORT" FORCEBENCH_POLICY_ADAPTER=forcevla_ws \
    FORCEBENCH_MODEL_NAME=ForceVLA FORCEBENCH_CHECKPOINT="$t/9999" \
    bash "$FB_SRC/scripts/evaluation/evaluate_vectorized_seed_range.sh" "$t" "$FIRST" $((FIRST + N - 1)) auto "$RAW/$t" "$ENVS" 2>&1 | tee "$d/eval.log"
  [ "${PIPESTATUS[0]}" -eq 0 ] || { BAD=1; log "$t: не все попытки завершились"; }
  log "$t: $((SECONDS - t0)) с"
  nvidia-smi --query-gpu=index,memory.used --format=csv,noheader >> "$OUT/env.txt"
  stop_server
  cp "$RAW/$t/aggregate.json" "$d/" 2>/dev/null
  for f in "$RAW/$t"/batch_*.log; do [ -f "$f" ] && tail -n 400 "$f" | cut -c1-2000 > "$d/$(basename "$f")"; done
  "$FORCEBENCH_SIM_PYTHON" scripts/summarize_forcebench.py "$OUT" > /dev/null
  # видео: повтор записанных действий в симуляторе; сначала по одному успеху и неудаче
  "$FORCEBENCH_SIM_PYTHON" scripts/summarize_forcebench.py --pick "$VIDEOS" "$d/aggregate.json" 2>/dev/null | while read -r seed kind; do
    mkdir -p "$d/videos"
    s="$RAW/$t/seed_$(printf %03d "$seed")"
    log "видео seed $seed ($kind)"
    CUDA_VISIBLE_DEVICES="$SIM_GPU" FORCEBENCH_TASK="$t" timeout -k 60 30m bash "$FB_SRC/run_native.sh" policy-replay "$s" "$d/videos/seed${seed}_$kind.mp4" \
      > "$RAW/$t/replay_$seed.log" 2>&1 < /dev/null || { log "  видео не вышло"; tail -n 60 "$RAW/$t/replay_$seed.log" > "$d/replay_$seed.log"; }
    cp "$s/main_final.png" "$d/seed${seed}_${kind}_final.png" 2>/dev/null
  done
done
"$FORCEBENCH_SIM_PYTHON" scripts/summarize_forcebench.py "$OUT"
log "результаты: $OUT (видео в <задача>/videos, в git не идут)"
echo "Дальше: git add runs && git commit -m \"run: ForceVLA на ForceBench\" && git pull --no-rebase --no-edit && git push"
exit $BAD
