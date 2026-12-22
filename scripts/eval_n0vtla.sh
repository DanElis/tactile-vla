#!/usr/bin/env bash
# Прогон модели n0_VTLA_insert_hole на бенчмарке UniVTAC одной командой:
#   1) поднимает сервер политики (N0-VTLA scripts/serve_zmq.py, venv external/venvs/vtla) в фоне;
#   2) ждёт, пока он слушает порт;
#   3) запускает UniVTAC scripts/eval_policy.py через scripts/pystack_run.py — с физическими исправлениями
#      для GelSight Mini (scene queries + перенос гелевых подушек на пальцы + d_hat), без них захват не работает;
#   4) гасит сервер и собирает логи в runs/<время>_<метка>/ (scripts/collect_logs.sh).
#
#   bash scripts/eval_n0vtla.sh                 # 5 эпизодов insert_hole
#   N=20 LABEL=ih20 bash scripts/eval_n0vtla.sh
# Параметры env: TASK (insert_hole), CFG (demo), N (5), CKPT (n0_VTLA_insert_hole), ASSET (n0_insert_hole_norm),
#   PROMPT ("insert hole"), PORT (5557), SERVER_GPU (0), SIM_GPU (0), TIMEOUT_MIN (90), SERVER_WAIT_MIN (20),
#   LABEL (<task>_<N>ep), START_SEED (1000000, как в UniVTAC), NO_FIX=1 — без физических исправлений (как в чистом UniVTAC).
# Эксперименты (docs/EXPERIMENTS.md): N0VTLA_EXEC_STEPS, N0VTLA_SPEED, N0VTLA_CAM_NOISE, N0VTLA_AIM_SHIFT_MM, N0VTLA_UIPC_FRICTION.
set -uo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
TASK="${TASK:-insert_hole}"
CFG="${CFG:-demo}"
N="${N:-5}"
CKPT="${CKPT:-n0_VTLA_insert_hole}"
ASSET="${ASSET:-n0_insert_hole_norm}"
PROMPT="${PROMPT:-insert hole}"
PORT="${PORT:-5557}"
SERVER_GPU="${SERVER_GPU:-0}"
SIM_GPU="${SIM_GPU:-0}"
TIMEOUT_MIN="${TIMEOUT_MIN:-90}"
SERVER_WAIT_MIN="${SERVER_WAIT_MIN:-20}"
START_SEED="${START_SEED:-1000000}"
LABEL="${LABEL:-${TASK}_${N}ep}"
mkdir -p "$REPO/runs"
SLOG="$REPO/runs/server.log"
ELOG="$REPO/runs/sim.log"

[ -L "$REPO/external/UniVTAC/policy/N0VTLA" ] || [ -d "$REPO/external/UniVTAC/policy/N0VTLA" ] \
  || { echo "[N0VTLA] нет policy/N0VTLA в UniVTAC — сначала bash scripts/setup_server.sh"; exit 1; }
[ -d "$REPO/external/N0-VTLA/checkpoints/$CKPT" ] \
  || { echo "[N0VTLA] нет чекпойнта external/N0-VTLA/checkpoints/$CKPT — bash scripts/install_n0vtla_uv.sh ckpt"; exit 1; }
export N0VTLA_SERVER_ADDR="tcp://127.0.0.1:$PORT"  # перекрывает server_addr из deploy.yml
port_open() { (exec 3<>"/dev/tcp/127.0.0.1/$PORT") 2>/dev/null; }
# иначе eval молча пойдёт к чужому/старому серверу, а наш упадёт на bind
port_open && { echo "[N0VTLA] порт $PORT уже занят (старый сервер?): pkill -f serve_zmq.py или PORT=..."; exit 1; }
# без него сервер качает токенизатор через gcsfs и молча висит за прокси
N0VTLA_DATA_HOME="$REPO/external/N0-VTLA/models" bash "$REPO/scripts/fetch_paligemma_tokenizer.sh" || exit 1

# ---- 1. сервер политики
echo "[N0VTLA] сервер: ckpt=$CKPT asset=$ASSET prompt='$PROMPT' port=$PORT gpu=$SERVER_GPU, лог runs/server.log"
(
  cd "$REPO/external/N0-VTLA" || exit 1
  export N0VTLA_DATA_HOME="$PWD/models" HF_HOME="$PWD/models/huggingface" HF_HUB_OFFLINE=1
  export CUDA_VISIBLE_DEVICES="$SERVER_GPU" VTLA_ASSET_ID="$ASSET" PYTHONUNBUFFERED=1
  exec "$REPO/external/venvs/vtla/bin/python" scripts/serve_zmq.py \
    --config sim_single_arm_tactile --ckpt "checkpoints/$CKPT" \
    --addr "tcp://*:$PORT" --default-prompt "$PROMPT"
) > "$SLOG" 2>&1 &
SPID=$!
cleanup() { kill "$SPID" 2>/dev/null && sleep 3; kill -9 "$SPID" 2>/dev/null; }
trap cleanup EXIT

t0=$SECONDS
until port_open; do
  if ! kill -0 "$SPID" 2>/dev/null; then
    echo "[N0VTLA] сервер упал при старте, хвост runs/server.log:"; tail -30 "$SLOG"; exit 1
  fi
  if [ $((SECONDS - t0)) -gt $((SERVER_WAIT_MIN * 60)) ]; then
    echo "[N0VTLA] сервер не поднялся за $SERVER_WAIT_MIN мин, хвост runs/server.log:"; tail -30 "$SLOG"; exit 1
  fi
  sleep 5
done
echo "[N0VTLA] сервер слушает :$PORT через $((SECONDS - t0)) с; из лога:"
grep -aiE 'tactile|horizon|action|loaded|listen' "$SLOG" | cut -c1-200 | tail -8

# ---- 2. симулятор
# shellcheck disable=SC1091
source "$REPO/scripts/univtac_env.sh"
if [ "${NO_FIX:-0}" != 1 ]; then
  export N0VTLA_SCENE_QUERY=1 N0VTLA_ATTACH_SNAP=1
  export N0VTLA_UIPC_CONTACT="${N0VTLA_UIPC_CONTACT:-d_hat=0.0002}"
fi
# eval_policy.py ставит livestream=2 -> GUI-experience Kit, который без дисплея виснет на Play
export N0VTLA_NO_LIVESTREAM=1
export PYTHONUNBUFFERED=1 PYSTACK_FILE="$REPO/runs/eval_pystack.log" PYSTACK_EVERY=300
echo "[N0VTLA] eval: task=$TASK cfg=$CFG N=$N gpu=$SIM_GPU timeout ${TIMEOUT_MIN} мин; fixes: SCENE_QUERY=${N0VTLA_SCENE_QUERY:-} SNAP=${N0VTLA_ATTACH_SNAP:-} CONTACT=${N0VTLA_UIPC_CONTACT:-}"
echo "[N0VTLA] полный лог: runs/sim.log"
cd "$REPO/external/UniVTAC" || exit 1
t1=$SECONDS
MARK="$(mktemp)"
# --max_seed: эпизод с исключением не засчитывается, и без предела eval_policy.py перебирает seed бесконечно
CUDA_VISIBLE_DEVICES="$SIM_GPU" timeout -k 60 "$((TIMEOUT_MIN * 60))" \
  python "$REPO/scripts/pystack_run.py" scripts/eval_policy.py "$TASK" "$CFG" N0VTLA/deploy --total_num "$N" \
  --start_seed "$START_SEED" --max_seed "$((START_SEED + 2 * N - 1))" \
  > "$ELOG" 2>&1
code=$?
echo "[N0VTLA] eval exit code $code за $((SECONDS - t1)) с (124 = timeout)"

echo "[N0VTLA] --- исходы эпизодов:"
tr '\r' '\n' < "$ELOG" | grep -aE 'success|fail|Seed [0-9]+|Final Result|\[N0VTLA\] (override|aim shift|step_lim|attach snap|connected|ep=|episode|pre_move)' \
  | grep -v '^\s*$' | cut -c1-250 | tail -40
echo "[N0VTLA] --- ошибки:"
grep -anE 'Traceback|Error:|error:|Segmentation|Fatal|Timeout' "$ELOG" \
  | grep -vE 'Failed to read texture file|libGLU|isaacsim.asset.browser|omni.kit.registry|omni.fabric.plugin' \
  | cut -c1-250 | head -15
cd "$REPO" || exit 1
cleanup; trap - EXIT

# ---- 3. сбор результатов
# только папка ЭТОГО прогона: если упали до её создания, не подсовывать предыдущий
RES="$(find "$REPO/external/UniVTAC/eval_result/N0VTLA/$TASK" -mindepth 2 -maxdepth 2 -type d -newer "$MARK" 2>/dev/null | sort | tail -1)"
rm -f "$MARK"
bash "$REPO/scripts/collect_logs.sh" "$LABEL" "${RES:-none}"
if [ -n "$RES" ]; then echo "[N0VTLA] видео: $RES/video"; ls "$RES/video" 2>/dev/null | head
else echo "[N0VTLA] eval не дошёл до создания папки результатов — смотрите ошибки выше"; fi
exit "$code"
