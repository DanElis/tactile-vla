#!/usr/bin/env bash
# Диагностика Vulkan после падения rtx_smoke.sh ("Multiple ICDs ..." + "Failed to create any GPU devices").
#   bash scripts/vk_diag.sh 2>&1 | tee runs/vk_diag.log
# Без sudo. Что делает:
#   1. собирает сведения о драйвере, контейнере, ICD-файлах Vulkan и библиотеках NVIDIA;
#   2. scripts/vk_probe.py (ctypes, без зависимостей): видит ли Vulkan GPU, есть ли graphics-очередь
#      и расширения ray tracing, создаётся ли VkDevice — сначала как есть, затем с каждым
#      nvidia_icd.json по отдельности (обход дублей ICD через VK_ICD_FILENAMES);
#   3. если какой-то ICD дал DEVICE_OK — повторяет check_rtx_camera.py с ним, полный лог Kit
#      в runs/rtx_check_icd.log, сюда — только важные строки.
set -uo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO"
mkdir -p runs
VENV="$REPO/external/venvs/univtac"
PY="$VENV/bin/python"
[ -x "$PY" ] || { echo "нет $PY — сначала scripts/rtx_smoke.sh"; exit 1; }
export VIRTUAL_ENV="$VENV"

echo "===== GPU / драйвер"
nvidia-smi --query-gpu=index,name,uuid,pci.bus_id,driver_version,display_mode,mig.mode.current --format=csv
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES-<unset>}"

echo "===== контейнер?"
[ -f /.dockerenv ] && echo "/.dockerenv есть" || echo "/.dockerenv нет"
env | grep -E '^NVIDIA_' || echo "переменных NVIDIA_* нет"
grep -qaE 'docker|kubepods|containerd|lxc' /proc/1/cgroup 2>/dev/null && echo "cgroup: контейнер" || echo "cgroup: похоже на хост"

echo "===== ICD-файлы Vulkan"
ICDS=()
for d in /etc/vulkan/icd.d /usr/share/vulkan/icd.d /usr/local/share/vulkan/icd.d \
         "$HOME/.local/share/vulkan/icd.d" /etc/glvnd/egl_vendor.d /usr/share/glvnd/egl_vendor.d; do
  [ -d "$d" ] || continue
  for f in "$d"/*.json; do
    [ -e "$f" ] || continue
    echo "--- $f ($(stat -c %y "$f" | cut -d. -f1))"
    cat "$f"; echo
    case "$f" in */icd.d/nvidia*) ICDS+=("$f");; esac
  done
done
echo "nvidia ICD для Vulkan: ${#ICDS[@]} шт."

echo "===== библиотеки"
ldconfig -p | grep -E 'libvulkan\.so|libGLX_nvidia|libEGL_nvidia|libnvidia-glvkspirv|libnvidia-glcore|libnvidia-gpucomp|libnvidia-rtcore|libGLU\.so' \
  || echo "ничего не нашлось в ldconfig"
echo "--- пакеты"
dpkg -l 2>/dev/null | awk '/nvidia|vulkan|libglu/ {print $2, $3}' | head -40

echo "===== vulkaninfo"
if command -v vulkaninfo >/dev/null; then vulkaninfo --summary 2>&1 | head -60; else echo "vulkaninfo нет"; fi

echo "===== vk_probe: как есть"
VK_LOADER_DEBUG=error,warn,driver "$PY" scripts/vk_probe.py 2>&1 | grep -vE '^\s*$' | head -80

OK_ICD=""
for f in "${ICDS[@]}"; do
  echo "===== vk_probe: VK_ICD_FILENAMES=$f"
  out="$(VK_ICD_FILENAMES="$f" VK_DRIVER_FILES="$f" VK_LOADER_DEBUG=error,warn "$PY" scripts/vk_probe.py 2>&1)"
  echo "$out" | head -60
  [ -z "$OK_ICD" ] && echo "$out" | grep -q 'RESULT: DEVICE_OK' && OK_ICD="$f"
done

if [ -n "$OK_ICD" ]; then
  echo "===== check_rtx_camera.py с VK_ICD_FILENAMES=$OK_ICD (полный лог: runs/rtx_check_icd.log)"
  export OMNI_KIT_ACCEPT_EULA=YES VK_ICD_FILENAMES="$OK_ICD" VK_DRIVER_FILES="$OK_ICD"
  "$PY" scripts/check_rtx_camera.py runs/rtx_check > runs/rtx_check_icd.log 2>&1
  echo "exit code $?"
  grep -E '\[RTXCHECK\]|\[Error\]|Segmentation|Fatal|GPU \||^\| [0-9] ' runs/rtx_check_icd.log | head -60
else
  echo "===== ни один ICD не дал DEVICE_OK — check_rtx_camera.py не запускаю"
fi
echo "===== конец vk_diag"
