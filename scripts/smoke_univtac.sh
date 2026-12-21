#!/usr/bin/env bash
# Проверка установленного UniVTAC на реальной задаче, без модели:
# эксперт (cuRobo-планировщик) собирает 1 успешный эпизод insert_hole с конфигом demo.
# Проверяет разом Isaac Lab + камеры + TacEx/uipc (тактиль) + cuRobo, и показывает структуру
# сохранённого HDF5 — по ней сверяем ключи наблюдения, которые ждёт адаптер adapters/N0VTLA.
#   bash scripts/smoke_univtac.sh 2>&1 | tee runs/smoke_univtac.log
# Параметры через env: TASK (insert_hole), CFG (demo), MAX_SEED (4), TIMEOUT_MIN (60).
# Трассировка эксперта: N0VTLA_TRACE=runs/trace (позы и PNG головной камеры после каждого move, статусы cuRobo).
# Диагностика зависания: GDB=1 (нативный стек через TIMEOUT_MIN); pystack_run.py: N0VTLA_SIM_DEVICE=cpu, N0VTLA_NO_CCD=1, N0VTLA_CARB="/k=v;...".
set -uo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
TASK="${TASK:-insert_hole}"
CFG="${CFG:-demo}"
MAX_SEED="${MAX_SEED:-4}"
TIMEOUT_MIN="${TIMEOUT_MIN:-60}"
mkdir -p "$REPO/runs"
LOG="$REPO/runs/smoke_collect_${TASK}.log"
# shellcheck disable=SC1091
source "$REPO/scripts/univtac_env.sh"
# относительный путь трассировки — от корня репозитория (процесс работает из external/UniVTAC)
if [ -n "${N0VTLA_TRACE:-}" ] && [ "${N0VTLA_TRACE#/}" = "$N0VTLA_TRACE" ]; then
  export N0VTLA_TRACE="$REPO/$N0VTLA_TRACE"
fi
cd "$REPO/external/UniVTAC"

echo "[N0VTLA] UniVTAC $(git rev-parse --short HEAD); task=$TASK cfg=$CFG seeds 0..$MAX_SEED; timeout ${TIMEOUT_MIN} мин"
echo "[N0VTLA] полный лог: runs/$(basename "$LOG")"
echo "[N0VTLA] overrides: SIM_DEVICE=${N0VTLA_SIM_DEVICE:-} NO_CCD=${N0VTLA_NO_CCD:-} CARB=${N0VTLA_CARB:-} TRACE=${N0VTLA_TRACE:-}"
nptr="$(find third_party/TacEx assets -type f -size -300c -print0 2>/dev/null   | xargs -0 grep -l -m1 '^version https://git-lfs.github.com/spec/v1' 2>/dev/null | wc -l || true)"
if [ "$nptr" -gt 0 ]; then
  echo "[N0VTLA] !!! в ассетах $nptr указателей git LFS вместо файлов — сначала: bash scripts/install_univtac_uv.sh lfs"
fi
marker="$(mktemp)"
t0=$SECONDS
STACKS="$REPO/runs/smoke_pystack_${TASK}.log"
echo "[N0VTLA] стеки потоков каждые 120 с: runs/$(basename "$STACKS") (сразу: kill -USR1 <pid python>)"
# PYTHONUNBUFFERED: иначе print() UniVTAC копится в буфере и в логе видны только строки Kit
export PYTHONUNBUFFERED=1 PYSTACK_FILE="$STACKS" PYSTACK_EVERY=120
CMD=(python "$REPO/scripts/pystack_run.py" scripts/collect_data.py "$TASK" "$CFG"
  --start_seed 0 --max_seed "$MAX_SEED" --episode_num 1 --gpu 0)
GDBLOG="$REPO/runs/smoke_gdb_${TASK}.log"
echo "[N0VTLA] ptrace_scope=$(cat /proc/sys/kernel/yama/ptrace_scope 2>/dev/null || echo '?')"
PYSPY_OUT="$REPO/runs/smoke_pyspy_${TASK}.txt"
if [ "${PYSPY:-0}" = 1 ]; then
  # Нативный профиль: py-spy сам запускает python дочерним процессом (к чужому подключиться нельзя).
  # Пишет стеки с C++-кадрами (--native) всех потоков в течение TIMEOUT_MIN минут.
  if ! command -v py-spy >/dev/null; then
    export UV_HTTP_TIMEOUT=300 UV_HTTP_CONNECT_TIMEOUT=60 UV_HTTP_RETRIES=10
    "$HOME/.local/bin/uv" pip install --python "$(command -v python)" py-spy || { echo "[N0VTLA] py-spy не встал"; exit 1; }
  fi
  echo "[N0VTLA] режим PYSPY: $(py-spy --version), запись ${TIMEOUT_MIN} мин -> runs/$(basename "$PYSPY_OUT")"
  py-spy record --native --threads --rate 5 --format raw --duration $((TIMEOUT_MIN * 60)) \
    -o "$PYSPY_OUT" -- "${CMD[@]}" > "$LOG" 2>&1 &
  spid=$!
  end=$((SECONDS + TIMEOUT_MIN * 60 + 120))
  MAPS="$REPO/runs/smoke_maps_${TASK}.txt"
  # карта библиотек живого процесса: по ней pyspy_summary превращает голые адреса 0x7f... в lib!символ
  while kill -0 "$spid" 2>/dev/null && [ $SECONDS -lt $end ]; do
    cpid="$(pgrep -P "$spid" | head -1)"
    [ -n "$cpid" ] && cat "/proc/$cpid/maps" > "$MAPS.tmp" 2>/dev/null && mv "$MAPS.tmp" "$MAPS"
    sleep 5
  done
  # py-spy закончил запись; дочерний python (Kit) сам не выйдет — добиваем всё дерево
  for p in $(pgrep -P "$spid") $(pgrep -f "pystack_run.py scripts/collect_data.py" || true); do kill -9 "$p" 2>/dev/null; done
  kill -INT "$spid" 2>/dev/null; sleep 5; kill -9 "$spid" 2>/dev/null
  wait "$spid" 2>/dev/null; code=$?
  grep -iE 'py-spy|permission|ptrace|Error:' "$LOG" | grep -v '^\s*File' | head -5 | sed 's/^/[N0VTLA] py-spy: /'
  if [ -s "$PYSPY_OUT" ]; then
    echo "[N0VTLA] maps: $(wc -l < "$MAPS" 2>/dev/null || echo 0) строк; nm: $(command -v nm || echo нет)"
    python "$REPO/scripts/pyspy_summary.py" "$PYSPY_OUT" 2 "$MAPS" | cut -c1-260
  else
    echo "[N0VTLA] профиль пуст: $PYSPY_OUT"
  fi
elif [ "${GDB:-0}" = 1 ]; then
  # Нативный стек: процесс запускается ПОД gdb (подключиться к чужому нельзя — ptrace запрещён,
  # а ребёнка своего gdb трассировать может). Через TIMEOUT_MIN шлём python SIGINT -> gdb
  # останавливает его и печатает C++-стек главного потока и список потоков.
  command -v gdb >/dev/null || { echo "[N0VTLA] gdb не найден"; exit 1; }
  echo "[N0VTLA] режим GDB: стек будет снят через ${TIMEOUT_MIN} мин, лог gdb: runs/$(basename "$GDBLOG")"
  DEBUGINFOD_URLS= gdb -q -batch -iex "set debuginfod enabled off" \
    -ex "set pagination off" -ex "set print thread-events off" \
    -ex "handle SIGUSR1 SIGUSR2 SIGPIPE SIGALRM SIGCHLD SIGSEGV SIG32 SIG33 SIG34 SIG35 SIG36 nostop noprint pass" \
    -ex "handle SIGINT stop print nopass" \
    -ex run \
    -ex "echo \n[N0VTLA-GDB] === main thread ===\n" -ex "thread 1" -ex "bt 60" \
    -ex "echo \n[N0VTLA-GDB] === threads ===\n" -ex "info threads" \
    -ex "echo \n[N0VTLA-GDB] === busy-looking threads (top frames) ===\n" -ex "thread apply all bt 6" \
    -ex kill \
    --args "${CMD[@]}" > "$LOG" 2> "$GDBLOG" &
  gpid=$!
  end=$((SECONDS + TIMEOUT_MIN * 60))
  while kill -0 "$gpid" 2>/dev/null && [ $SECONDS -lt $end ]; do sleep 5; done
  if kill -0 "$gpid" 2>/dev/null; then
    ppid_py="$(pgrep -P "$gpid" | head -1)"
    echo "[N0VTLA] SIGINT -> python pid $ppid_py"
    kill -INT "$ppid_py" 2>/dev/null
    for _ in $(seq 1 60); do kill -0 "$gpid" 2>/dev/null || break; sleep 5; done
    kill -9 "$gpid" "$ppid_py" 2>/dev/null
  fi
  wait "$gpid"; code=$?
  # gdb пишет стек в stdout -> он оказался в $LOG
  echo "[N0VTLA] --- нативный стек главного потока (gdb):"
  sed -n '/\[N0VTLA-GDB\] === main thread/,/\[N0VTLA-GDB\] === threads/p' "$LOG" | head -70 | cut -c1-220
  echo "[N0VTLA] --- потоки, у которых в стеке physx/rtx/uipc/cuda (первые 40 строк):"
  sed -n '/\[N0VTLA-GDB\] === busy-looking/,$p' "$LOG" | grep -iE '^Thread|physx|rtx|uipc|cuda|cook|hydra|replicator|warp' | head -40 | cut -c1-220
  grep -vE 'New Thread|Thread .* exited|^\[Detaching' "$GDBLOG" | tail -5 | sed 's/^/[N0VTLA] gdb: /'
else
  timeout -k 120 "${TIMEOUT_MIN}m" "${CMD[@]}" > "$LOG" 2>&1
  code=$?
fi
echo "[N0VTLA] exit code $code за $((SECONDS - t0)) с (124 = timeout)"

echo "[N0VTLA] --- строки задачи (seed / success / plan):"
tr '\r' '\n' < "$LOG" | grep -E 'experience file|\[N0VTLA\] (override|trace|plan|tstep|uipc|geom|meshgen|wildmeshing|rec|attach)|\[(warning|warn|error|critical)\]|Seed [0-9]+|success|Plan (True|False)|Complete collection|Starting from seed|Time taken for|planning failed|failed with error' | cut -c1-400 | tail -${TASK_TAIL:-60}
echo "[N0VTLA] --- ошибки:"
grep -nE 'Traceback|Error|error:|Segmentation|Fatal' "$LOG" \
  | grep -vE 'Failed to read texture file|libGLU|isaacsim.asset.browser|omni.kit.registry|UV_NATIVE_TLS' \
  | cut -c1-600 | head -30
if grep -q Traceback "$LOG"; then
  echo "[N0VTLA] --- последний трейсбек:"
  awk '/Traceback/{buf=""} {buf=buf"\n"$0} END{print buf}' "$LOG" | tail -40 | cut -c1-300
fi

if [ -n "${N0VTLA_SIM_DEVICE:-}${N0VTLA_NO_CCD:-}${N0VTLA_CARB:-}" ]; then
  echo "[N0VTLA] --- переопределения:"
  grep -h '^\[N0VTLA\]' "$STACKS" 2>/dev/null | head -3
  grep -q '\[N0VTLA\] override' "$LOG" && grep '\[N0VTLA\] override' "$LOG" | head -5 \
    || echo "[N0VTLA] !!! переопределения заказаны, но SimulationContext через хук не создавался"
fi
# лог Kit (C++-сторона: PhysX, RTX, Replicator) — где именно встал play()
KITLOG="$(ls -t "$VIRTUAL_ENV"/lib/python3.10/site-packages/omni/logs/Kit/*/*/kit_*.log 2>/dev/null | head -1)"
if [ -n "$KITLOG" ] && [ "$code" -ne 0 ]; then
  echo "[N0VTLA] --- хвост лога Kit ($KITLOG, $(wc -l < "$KITLOG") строк):"
  grep -vE 'drop_support|IWindowing|get_keyboard|Hotkeys cannot|get_window_minimize|Failed to read texture' "$KITLOG" \
    | tail -"${KITLOG_TAIL:-40}" | cut -c1-250
fi

if [ -s "$STACKS" ]; then
  echo "[N0VTLA] --- последний снимок стеков (главный поток — тот, что 'most recent call first' в начале):"
  awk '/^Timeout \(/{buf=""} {buf=buf"\n"$0} END{print buf}' "$STACKS" | grep -v '^$' | head -60 | cut -c1-250
fi

echo "[N0VTLA] --- новые файлы в data/:"
find data -newer "$marker" -type f 2>/dev/null | head -30 | while read -r f; do echo "  $(du -h "$f" | cut -f1)  $f"; done
h5="$(find data -newer "$marker" -name '*.hdf5' -type f 2>/dev/null | head -1)"
if [ -n "$h5" ]; then
  echo "[N0VTLA] --- структура $h5:"
  python - "$h5" <<'PY'
import sys
try:
    import h5py
except ImportError:
    print("[N0VTLA] h5py нет в venv"); sys.exit()
def show(name, obj):
    if isinstance(obj, h5py.Dataset):
        print(f"[N0VTLA]   {name}: shape={obj.shape} dtype={obj.dtype}")
with h5py.File(sys.argv[1], "r") as f:
    for k, v in f.attrs.items():
        print(f"[N0VTLA]   @{k} = {str(v)[:120]}")
    f.visititems(show)
PY
fi
find data -newer "$marker" -name '*.mp4' -type f 2>/dev/null | head -3 | sed 's/^/[N0VTLA] видео: /'
rm -f "$marker"
