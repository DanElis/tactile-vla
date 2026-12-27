#!/usr/bin/env bash
# GuidedVTLA и TacForcing на UniVTAC: сервер модели + симулятор, по очереди, со сводкой.
#   bash scripts/run_univtac_slowfast.sh                              # обе модели, insert_hole, по 20 попыток
#   N=2 bash scripts/run_univtac_slowfast.sh                          # быстрая проверка, что всё поднимается
#   N=100 TOUCH="live frozen" bash scripts/run_univtac_slowfast.sh    # с касанием и с касанием, замершим на начало чанка
#   MODELS=guided TASK=lift_can bash scripts/run_univtac_slowfast.sh
#   RESUME=<время> bash scripts/run_univtac_slowfast.sh               # продолжить прерванный прогон с теми же настройками
# Настройки: N (20), MODELS ("guided tacforcing"), TOUCH (live; live | frozen | оба), TASK (insert_hole), START_SEED (1000000),
#   SIM_GPU / MODEL_GPU (0 и 0), PORT (9160), TRIES — запусков симулятора на серию, если он падает (4),
#   HOURS — предел на один запуск симулятора (12), N0VTLA_RENDER (n16 — чистые камеры на A100; off — как есть).
set -uo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO" || exit 1
N="${N:-20}"; TASK="${TASK:-insert_hole}"; TOUCH="${TOUCH:-live}"; START_SEED="${START_SEED:-1000000}"
MODELS="${MODELS:-guided tacforcing}"; PORT="${PORT:-9160}"; TRIES="${TRIES:-4}"; HOURS="${HOURS:-12}"
SIM_GPU="${SIM_GPU:-0}"; MODEL_GPU="${MODEL_GPU:-0}"
RENDER="${N0VTLA_RENDER:-n16}"
W="$REPO/external/slowfast"; U="$REPO/external/UniVTAC"; V="$REPO/external/venvs"
TOK="$W/openpi/big_vision/paligemma_tokenizer.model"
log() { echo "[SF] $(date +%H:%M:%S) $*"; }
die() { log "ОШИБКА: $*"; exit 1; }
[[ "$N" =~ ^[1-9][0-9]*$ && "$START_SEED" =~ ^[0-9]+$ ]] || die "N и START_SEED должны быть целыми числами"
for m in $MODELS; do
  case "$m" in
    guided) [ -x "$V/guidedvtla/bin/python" ] && [ -f "$U/policy/guidedvtla/.sf_commit" ] || die "GuidedVTLA не установлена: bash scripts/install_slowfast_uv.sh"
            [ -f "$W/checkpoints/guided/.$TASK.ok" ] || die "нет весов GuidedVTLA: SF_TASKS=$TASK SF_MODELS=guided bash scripts/install_slowfast_uv.sh ckpt" ;;
    tacforcing) [ -x "$V/tacforcing/bin/python" ] || die "TacForcing не установлена: bash scripts/install_slowfast_uv.sh"
            [ -f "$W/checkpoints/tacforcing/.$TASK.ok" ] || die "нет весов TacForcing: SF_TASKS=$TASK SF_MODELS=tacforcing bash scripts/install_slowfast_uv.sh ckpt" ;;
    *) die "MODELS: guided и/или tacforcing, а не '$m'" ;;
  esac
done
for t in $TOUCH; do case "$t" in live|frozen) ;; *) die "TOUCH: live и/или frozen, а не '$t'" ;; esac; done
[ -f "$TOK" ] || die "нет токенизатора: bash scripts/install_slowfast_uv.sh tokenizer"

port_open() { timeout 2 bash -c "exec 3<>/dev/tcp/127.0.0.1/$PORT" 2>/dev/null; }
STAMP="${RESUME:-$(date +%Y%m%d_%H%M%S)}"
OUT="$REPO/runs/${STAMP}_slowfast_${TASK}_n$N"
RAW="$U/eval_result/slowfast/$STAMP"      # видео и рабочие файлы сцены, в git не идут
[ -z "${RESUME:-}" ] || [ -d "$RAW" ] || die "нет прогона $STAMP: $RAW"
mkdir -p "$OUT" "$RAW"

# shellcheck disable=SC1091
source scripts/univtac_env.sh
export N0VTLA_SCENE_QUERY=1 N0VTLA_ATTACH_SNAP=1 N0VTLA_NO_LIVESTREAM=1
export N0VTLA_UIPC_CONTACT="${N0VTLA_UIPC_CONTACT:-d_hat=0.0002}"
if [ "$RENDER" = off ]; then unset N0VTLA_RENDER; else export N0VTLA_RENDER="$RENDER"; fi
export PYTHONUNBUFFERED=1 PYSTACK_EVERY=600

{ date -Is; echo "N=$N TASK=$TASK MODELS=$MODELS TOUCH=$TOUCH START_SEED=$START_SEED SIM_GPU=$SIM_GPU MODEL_GPU=$MODEL_GPU RESUME=${RESUME:-}"
  env | grep '^N0VTLA_' | sort
  echo "tactile-vla $(git rev-parse --short HEAD), UniVTAC $(git -C "$U" rev-parse --short HEAD)"
  for d in GuidedVTLA TacForcing; do [ -d "$W/$d/.git" ] && echo "$d $(git -C "$W/$d" rev-parse --short HEAD)"; done
  nvidia-smi --query-gpu=index,name,driver_version,memory.used,memory.total --format=csv,noheader; } >> "$OUT/env.txt" 2>&1

SERVER=""
stop_server() {  # останавливаем только свой процесс
  [ -n "$SERVER" ] || return 0
  kill "$SERVER" 2>/dev/null; for _ in $(seq 20); do kill -0 "$SERVER" 2>/dev/null || break; sleep 1; done
  kill -9 "$SERVER" 2>/dev/null; wait "$SERVER" 2>/dev/null; SERVER=""
}
trap stop_server EXIT
r=""
# прерванную вручную сцену при продолжении переиграть, а не считать падением симулятора
trap '[ -z "$r" ] || rm -f "$r/current_seed"; exit 130' INT TERM

start_guided() {  # start_guided <лог>
  if port_open; then log "порт $PORT занят, задайте PORT=другой"; return 1; fi
  ( cd "$W/GuidedVTLA" && exec env -u LD_LIBRARY_PATH -u LD_PRELOAD -u VIRTUAL_ENV -u PYTHONPATH CUDA_VISIBLE_DEVICES="$MODEL_GPU" \
      XLA_PYTHON_CLIENT_PREALLOCATE=false OPENPI_DATA_HOME="$W/openpi" JAX_COMPILATION_CACHE_DIR="$W/jax-cache" HF_HUB_OFFLINE=1 \
      "$V/guidedvtla/bin/python" scripts/serve.py --task "$TASK" --checkpoint "$W/checkpoints/guided/$TASK/19999" \
      --host 127.0.0.1 --port "$PORT" ) >> "$1" 2>&1 &
  SERVER=$!
  local t0=$SECONDS
  until port_open; do
    kill -0 "$SERVER" 2>/dev/null || { log "модель упала при запуске, хвост $1:"; tail -n 25 "$1"; return 1; }
    [ $((SECONDS - t0)) -lt 1200 ] || { log "модель не поднялась за 20 мин, хвост $1:"; tail -n 25 "$1"; return 1; }
    sleep 3
  done
  log "модель слушает порт $PORT через $((SECONDS - t0)) с"
}

BAD=0
for touch in $TOUCH; do
  for m in $MODELS; do
    name="${m}_$touch"; d="$OUT/$name"; r="$RAW/$name"; mkdir -p "$d" "$r"
    log "=== $name: $TASK, $N попыток"
    extra=()
    if [ "$m" = guided ]; then
      start_guided "$d/server.log" || { stop_server; BAD=1; continue; }
      extra=(--port "$PORT")
    else
      extra=(--src "$W/TacForcing" --checkpoint "$W/checkpoints/tacforcing/$TASK" --tokenizer "$TOK"
             --model_python "$V/tacforcing/bin/python" --model_gpu "$MODEL_GPU")
    fi
    code=1
    for try in $(seq "$TRIES"); do
      before="$(cat "$r/results.jsonl" 2>/dev/null | wc -l)"
      log "симулятор, запуск $try. Прогресс: tail -f $r/sim.log | grep --line-buffered -a '\[SF\]'"
      ( cd "$U" && CUDA_VISIBLE_DEVICES="$SIM_GPU" PYSTACK_FILE="$r/pystack.log" JAX_COMPILATION_CACHE_DIR="$W/jax-cache" \
          timeout --foreground -k 60 "${HOURS}h" python "$REPO/scripts/pystack_run.py" "$REPO/scripts/slowfast_eval.py" \
          --sf_model "$m" --sf_task "$TASK" --touch "$touch" --episodes "$N" --start_seed "$START_SEED" --out "$r" "${extra[@]}"; exit $? ) \
        >> "$r/sim.log" 2>&1 < /dev/null
      code=$?
      after="$(cat "$r/results.jsonl" 2>/dev/null | wc -l)"
      log "симулятор завершился с кодом $code, строк с результатами: $after"
      [ "$code" -eq 0 ] && break
      # падение на отдельной сцене — продолжаем со следующей; если не сдвинулись, повтор не поможет
      if [ "$after" -le "$before" ] && [ ! -f "$r/current_seed" ]; then break; fi
      if [ "$m" = guided ] && ! kill -0 "$SERVER" 2>/dev/null; then
        log "сервер модели тоже упал, поднимаю заново"; start_guided "$d/server.log" || break
      fi
    done
    [ "$code" -eq 0 ] || BAD=1
    stop_server
    cp "$r/results.jsonl" "$r"/first_*.png "$r"/first_*.npz "$d/" 2>/dev/null
    tr '\r' '\n' < "$r/sim.log" | grep -a '\[SF\]' | cut -c1-400 > "$d/progress.log"
    tr '\r' '\n' < "$r/sim.log" | tail -n 400 | cut -c1-1000 > "$d/sim_tail.log"
    if [ "$code" -ne 0 ]; then
      log "$name не доведена до конца. Ошибки:"
      tr '\r' '\n' < "$r/sim.log" | grep -anE 'Traceback|Error:|error:|Segmentation|Fatal|\[SF\] seed .*ошибка' \
        | grep -vE 'Failed to read texture file|libGLU|isaacsim.asset.browser|omni.kit.registry|omni.fabric.plugin' | cut -c1-250 | tail -n 12
    fi
    python scripts/summarize_slowfast.py "$OUT" > /dev/null
  done
done
python scripts/summarize_slowfast.py "$OUT"
log "результаты: $OUT; видео: $RAW/<модель>/video"
[ "$BAD" -eq 0 ] || log "не всё выполнено; продолжить: RESUME=$STAMP с теми же настройками"
echo "Дальше: git add runs && git commit -m \"run: slow-fast на UniVTAC\" && git pull --no-rebase --no-edit && git push"
exit $BAD
