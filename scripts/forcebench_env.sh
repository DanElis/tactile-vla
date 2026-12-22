# Окружение симулятора ForceBench (Isaac Sim 6.0.1). Подключать: source scripts/forcebench_env.sh
# Не совмещать в одном терминале с univtac_env.sh: там другой Isaac Sim.
_FB_REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export FB_WORK="${FB_WORK:-$_FB_REPO/external/forcebench-work}"
export FB_SRC="$_FB_REPO/external/ForceBench"
if [ -f "$_FB_REPO/external/venvs/forcebench/bin/activate" ]; then
  # shellcheck disable=SC1091
  source "$_FB_REPO/external/venvs/forcebench/bin/activate"
  export FORCEBENCH_SIM_PYTHON="$VIRTUAL_ENV/bin/python"
fi
# Ровно один nvidia ICD, иначе Kit видит A100 дважды и падает (см. univtac_env.sh)
if [ -z "${VK_ICD_FILENAMES:-}" ]; then
  for _f in /etc/vulkan/icd.d/nvidia_icd.json /usr/share/vulkan/icd.d/nvidia_icd.json \
            "$HOME/.local/share/vulkan/icd.d/nvidia_icd.json"; do
    if [ -f "$_f" ]; then export VK_ICD_FILENAMES="$_f" VK_DRIVER_FILES="$_f"; break; fi
  done
fi
_fb_lib="$_FB_REPO/external/syslibs/usr/lib/x86_64-linux-gnu"
if [ -d "$_fb_lib" ]; then
  case ":${LD_LIBRARY_PATH:-}:" in *":$_fb_lib:"*) ;; *) export LD_LIBRARY_PATH="$_fb_lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}";; esac
fi
# Свежая libstdc++: появляется, только если шаг smoke упёрся в CXXABI_1.3.15
_fb_std="$_FB_REPO/external/libstdcxx14/libstdc++.so.6"
if [ -f "$_fb_std" ]; then
  case ":${LD_PRELOAD:-}:" in *":$_fb_std:"*) ;; *) export LD_PRELOAD="$_fb_std${LD_PRELOAD:+:$LD_PRELOAD}";; esac
fi
export FORCEBENCH_DATA_ROOT="$FB_WORK/data" FORCEBENCH_SCRATCH_ROOT="$FB_WORK/scratch"
export FORCEBENCH_ARCHIVE_ROOT="$FB_WORK/archive" FORCEBENCH_ASSET_DIR="$FB_WORK/assets"
# Лицензия NVIDIA Isaac Sim (та же, что уже принята для UniVTAC)
export ACCEPT_EULA=Y OMNI_KIT_ACCEPT_EULA=YES ISAACSIM_ACCEPT_EULA=Y
export PYTHONUNBUFFERED=1
unset HEADLESS LIVESTREAM   # ForceBench сам выключает окно через --viz none
unset _f _fb_lib _fb_std
