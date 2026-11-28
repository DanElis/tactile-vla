#!/usr/bin/env bash
# Быстрая проверка до полной установки UniVTAC: рендерит ли Isaac Sim камеры на этой GPU.
#   bash scripts/rtx_smoke.sh 2>&1 | tee runs/rtx_smoke.log
# Что делает (без sudo и без conda):
#   1. ставит uv в ~/.local/bin, если его нет;
#   2. создаёт venv external/venvs/univtac (python 3.10, uv сам скачает интерпретатор) и ставит
#      torch 2.5.1+cu124 и isaacsim 4.5.0 — те же версии, что UniVTAC/scripts/install.sh;
#   3. докачивает без sudo недостающие системные библиотеки (libGLU) в external/syslibs;
#   4. подключает scripts/univtac_env.sh (один Vulkan ICD, LD_LIBRARY_PATH, EULA);
#   5. запускает scripts/check_rtx_camera.py. Полный лог Kit — runs/rtx_check.log, сюда — сводка:
#      строки [RTXCHECK], ошибки Kit и трейсбек при segfault. Итог — "[RTXCHECK] VERDICT: ...".
# Нужно ~20 ГБ на диске (venv + кэш uv в ~/.cache/uv).
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO"
mkdir -p runs
VENV="$REPO/external/venvs/univtac"

if ! command -v uv >/dev/null; then
  export PATH="$HOME/.local/bin:$PATH"
  command -v uv >/dev/null || { echo "==> Ставлю uv"; curl -LsSf https://astral.sh/uv/install.sh | sh; }
fi
echo "==> $(uv --version)"

[ -x "$VENV/bin/python" ] || uv venv --python 3.10 "$VENV"
# shellcheck disable=SC1091
source "$VENV/bin/activate"
echo "==> python: $(python --version) ($(which python))"

if ! python -c "import torch; assert torch.__version__.startswith('2.5.1')" 2>/dev/null; then
  echo "==> Ставлю torch 2.5.1+cu124"
  uv pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
fi
if ! uv pip show isaacsim >/dev/null 2>&1; then
  echo "==> Ставлю isaacsim 4.5.0 (долго, ~15 ГБ)"
  # unsafe-best-match: пакеты isaacsim-* лежат на pypi.nvidia.com, остальное — на PyPI
  uv pip install "isaacsim[all,extscache]==4.5.0" \
    --extra-index-url https://pypi.nvidia.com --index-strategy unsafe-best-match
fi
# isaacsim.asset.browser падает без requests ("No module named 'requests'")
python -c "import requests" 2>/dev/null || uv pip install requests

# libGLU.so.1 нужна iray/MDL (rtx.neuraylib). Без sudo: apt-get download + dpkg -x в external/syslibs.
SYSLIBS="$REPO/external/syslibs"
if ! ldconfig -p | grep -q 'libGLU\.so\.1' && [ ! -e "$SYSLIBS/usr/lib/x86_64-linux-gnu/libGLU.so.1" ]; then
  echo "==> Докачиваю libGLU в $SYSLIBS (без sudo)"
  pkgs=(libglu1-mesa)
  ldconfig -p | grep -q 'libGL\.so\.1' || pkgs+=(libgl1 libglx0 libglvnd0)
  mkdir -p "$SYSLIBS/debs"
  (cd "$SYSLIBS/debs" && apt-get download "${pkgs[@]}") \
    && for d in "$SYSLIBS"/debs/*.deb; do dpkg -x "$d" "$SYSLIBS"; done \
    || echo "==> WARN: не удалось скачать ${pkgs[*]} — iray останется без libGLU"
fi

# shellcheck disable=SC1091
source "$REPO/scripts/univtac_env.sh"
python -c "import torch; print('==> torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0))"

LOG="$REPO/runs/rtx_check.log"
echo "==> Тест рендера камеры (полный лог: runs/rtx_check.log)"
set +e
python scripts/check_rtx_camera.py runs/rtx_check > "$LOG" 2>&1
code=$?
set -e
echo "==> exit code $code"
echo "==> Сводка:"
grep -E '\[RTXCHECK\]|\[Error\]|^\| [0-9] ' "$LOG" | grep -v 'Multiple Installable' | cut -c1-400 | head -60
if grep -q 'Segmentation fault\|Fatal Python error' "$LOG"; then
  echo "==> Трейсбек упавшего потока:"
  grep -A 30 '^Current thread' "$LOG" | cut -c1-300
  echo "==> Последние расширения перед падением:"
  grep -E '\[ext: ' "$LOG" | tail -8
fi
grep -q 'VERDICT' "$LOG" || echo "[RTXCHECK] VERDICT: CRASH (exit $code, до вердикта не дошло)"
