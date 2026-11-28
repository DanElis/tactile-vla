# Окружение для Isaac Sim / UniVTAC на машине расчётов. Подключать, а не запускать:
#   source scripts/univtac_env.sh
# - активирует uv-venv external/venvs/univtac;
# - Vulkan: оставляет ОДИН nvidia ICD. На машине с A100 nvidia_icd.json лежит и в /usr/share/vulkan/icd.d,
#   и в ~/.local/share/vulkan/icd.d -> Kit видит GPU дважды и падает с "Failed to create any GPU devices";
# - добавляет в LD_LIBRARY_PATH библиотеки, скачанные без sudo в external/syslibs (libGLU для iray/MDL);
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
_N0_SYSLIB="$_N0_REPO/external/syslibs/usr/lib/x86_64-linux-gnu"
if [ -d "$_N0_SYSLIB" ]; then
  case ":${LD_LIBRARY_PATH:-}:" in *":$_N0_SYSLIB:"*) ;; *) export LD_LIBRARY_PATH="$_N0_SYSLIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}";; esac
fi
export OMNI_KIT_ACCEPT_EULA=YES
echo "[N0VTLA] env: venv=${VIRTUAL_ENV:-<none>} VK_ICD_FILENAMES=${VK_ICD_FILENAMES:-<unset>} syslibs=$([ -d "$_N0_SYSLIB" ] && echo yes || echo no)"
unset _f _N0_VENV _N0_SYSLIB
