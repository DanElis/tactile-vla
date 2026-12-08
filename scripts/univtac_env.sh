# Окружение для Isaac Sim / UniVTAC на машине расчётов. Подключать, а не запускать:
#   source scripts/univtac_env.sh
# - активирует uv-venv external/venvs/univtac;
# - Vulkan: оставляет ОДИН nvidia ICD. На машине с A100 nvidia_icd.json лежит и в /usr/share/vulkan/icd.d,
#   и в ~/.local/share/vulkan/icd.d -> Kit видит GPU дважды и падает с "Failed to create any GPU devices";
# - external/syslibs: то, что докачано без sudo (libGLU, git-lfs, ...) -> LD_LIBRARY_PATH / PATH;
# - external/cuda-12.4 (если поставлен install_univtac_uv.sh) -> CUDA_HOME, nvcc, библиотеки;
# - external/vcpkg -> CMAKE_TOOLCHAIN_FILE (нужен сборке libuipc);
# - принимает EULA Isaac Sim.
_N0_REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
_N0_VENV="$_N0_REPO/external/venvs/univtac"
if [ -f "$_N0_VENV/bin/activate" ]; then
  # shellcheck disable=SC1091
  source "$_N0_VENV/bin/activate"
fi
if [ -z "${VK_ICD_FILENAMES:-}" ]; then
  for _f in /etc/vulkan/icd.d/nvidia_icd.json /usr/share/vulkan/icd.d/nvidia_icd.json \
            "$HOME/.local/share/vulkan/icd.d/nvidia_icd.json"; do
    if [ -f "$_f" ]; then export VK_ICD_FILENAMES="$_f" VK_DRIVER_FILES="$_f"; break; fi
  done
fi

_n0_prepend() {  # _n0_prepend VAR DIR — добавить DIR в начало VAR, если его там нет
  local cur="${!1:-}"
  case ":$cur:" in *":$2:"*) ;; *) export "$1=$2${cur:+:$cur}";; esac
}
_N0_SYS="$_N0_REPO/external/syslibs"
[ -d "$_N0_SYS/usr/lib/x86_64-linux-gnu" ] && _n0_prepend LD_LIBRARY_PATH "$_N0_SYS/usr/lib/x86_64-linux-gnu"
[ -d "$_N0_SYS/usr/bin" ] && _n0_prepend PATH "$_N0_SYS/usr/bin"

_N0_CUDA="$_N0_REPO/external/cuda-12.4"
if [ -x "$_N0_CUDA/bin/nvcc" ]; then
  export CUDA_HOME="$_N0_CUDA" CUDA_PATH="$_N0_CUDA" CUDACXX="$_N0_CUDA/bin/nvcc"
  _n0_prepend PATH "$_N0_CUDA/bin"
  _n0_prepend LD_LIBRARY_PATH "$_N0_CUDA/lib64"
fi
if [ -f "$_N0_REPO/external/vcpkg/scripts/buildsystems/vcpkg.cmake" ]; then
  export VCPKG_ROOT="$_N0_REPO/external/vcpkg"
  export CMAKE_TOOLCHAIN_FILE="$VCPKG_ROOT/scripts/buildsystems/vcpkg.cmake"
fi
export OMNI_KIT_ACCEPT_EULA=YES
# Дисплея нет. collect_data.py не включает headless сам (только при render_frequency: 0), и Kit
# поднимает полный GUI-вариант: без окна плагин omni.usdphysicsui на Play уходит в бесконечный цикл
# (главный поток 100% CPU в SimulationContext.play(), см. JOURNAL 2026-12-08). Isaac Lab AppLauncher
# читает HEADLESS из окружения -> experience isaaclab.python.headless(.rendering).kit.
export HEADLESS="${HEADLESS:-1}"
echo "[N0VTLA] env: HEADLESS=$HEADLESS venv=${VIRTUAL_ENV:-<none>} VK_ICD_FILENAMES=${VK_ICD_FILENAMES:-<unset>}" \
     "syslibs=$([ -d "$_N0_SYS" ] && echo yes || echo no) CUDA_HOME=${CUDA_HOME:-<unset>}" \
     "vcpkg=$([ -n "${VCPKG_ROOT:-}" ] && echo yes || echo no)"
unset _f _N0_VENV _N0_SYS _N0_CUDA
unset -f _n0_prepend
