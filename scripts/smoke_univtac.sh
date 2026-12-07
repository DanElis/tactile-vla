#!/usr/bin/env bash
# Проверка установленного UniVTAC на реальной задаче, без модели:
# эксперт (cuRobo-планировщик) собирает 1 успешный эпизод insert_hole с конфигом demo.
# Проверяет разом Isaac Lab + камеры + TacEx/uipc (тактиль) + cuRobo, и показывает структуру
# сохранённого HDF5 — по ней сверяем ключи наблюдения, которые ждёт адаптер adapters/N0VTLA.
#   bash scripts/smoke_univtac.sh 2>&1 | tee runs/smoke_univtac.log
# Параметры через env: TASK (insert_hole), CFG (demo), MAX_SEED (4), TIMEOUT_MIN (60).
# Диагностика зависания (см. scripts/pystack_run.py): N0VTLA_SIM_DEVICE=cpu, N0VTLA_NO_CCD=1, N0VTLA_CARB="/k=v;...".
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
cd "$REPO/external/UniVTAC"

echo "[N0VTLA] UniVTAC $(git rev-parse --short HEAD); task=$TASK cfg=$CFG seeds 0..$MAX_SEED; timeout ${TIMEOUT_MIN} мин"
echo "[N0VTLA] полный лог: runs/$(basename "$LOG")"
echo "[N0VTLA] overrides: SIM_DEVICE=${N0VTLA_SIM_DEVICE:-} NO_CCD=${N0VTLA_NO_CCD:-} CARB=${N0VTLA_CARB:-}"
nptr="$(find third_party/TacEx assets -type f -size -300c -print0 2>/dev/null   | xargs -0 grep -l -m1 '^version https://git-lfs.github.com/spec/v1' 2>/dev/null | wc -l || true)"
if [ "$nptr" -gt 0 ]; then
  echo "[N0VTLA] !!! в ассетах $nptr указателей git LFS вместо файлов — сначала: bash scripts/install_univtac_uv.sh lfs"
fi
marker="$(mktemp)"
t0=$SECONDS
STACKS="$REPO/runs/smoke_pystack_${TASK}.log"
echo "[N0VTLA] стеки потоков каждые 120 с: runs/$(basename "$STACKS") (сразу: kill -USR1 <pid python>)"
# PYTHONUNBUFFERED: иначе print() UniVTAC копится в буфере и в логе видны только строки Kit
PYTHONUNBUFFERED=1 PYSTACK_FILE="$STACKS" PYSTACK_EVERY=120 \
timeout -k 120 "${TIMEOUT_MIN}m" python "$REPO/scripts/pystack_run.py" scripts/collect_data.py "$TASK" "$CFG" \
  --start_seed 0 --max_seed "$MAX_SEED" --episode_num 1 --gpu 0 > "$LOG" 2>&1
code=$?
echo "[N0VTLA] exit code $code за $((SECONDS - t0)) с (124 = timeout)"

echo "[N0VTLA] --- строки задачи (seed / success / plan):"
grep -E '\[N0VTLA\] override|Seed [0-9]+|success|Plan (True|False)|Complete collection|Starting from seed|Time taken for' "$LOG" | cut -c1-300 | tail -30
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
