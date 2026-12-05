#!/usr/bin/env bash
# uv-вариант external/UniVTAC/scripts/install.sh: без conda и без sudo.
#   tmux new -s install
#   bash scripts/install_univtac_uv.sh 2>&1 | tee runs/install_univtac.log
# Можно запускать отдельные шаги (повторный запуск безопасен, готовое пропускается):
#   bash scripts/install_univtac_uv.sh preflight
#   bash scripts/install_univtac_uv.sh curobo tacex
# Шаги:
#   preflight — компиляторы, утилиты, диск, доступ к сети (ничего не ставит)
#   tools     — недостающие git-lfs / pkg-config / zip / unzip через apt-get download -> external/syslibs
#   lfs       — настоящие файлы вместо указателей git LFS в UniVTAC (ассеты TacEx: USD робота, меши, калибровки)
#   cuda      — CUDA toolkit 12.4 -> external/cuda-12.4: симлинк на системный 12.4 (или USE_SYSTEM_CUDA=<корень>),
#               иначе runfile 12.4.1 (только toolkit); в conda это давал env.yaml
#   base      — setuptools<82, wheel, pip, cmake 3.26, ninja и т.п. в venv; constraints: torch 2.5.1, numpy как есть
#   isaaclab  — Isaac Lab v2.1.1 editable. НЕ через isaaclab.sh -i: он переставляет torch на 2.7.0+cu128
#   curobo    — cuRobo 0a50de1 (v0.7.7), сборка CUDA-расширений под эту GPU
#   tacex     — TacEx (tacex, tacex_assets, tacex_tasks) + torch_scatter 2.1.2
#   uipc      — vcpkg -> external/vcpkg, сборка libuipc + tacex_uipc (самое долгое, ~30–60 мин)
#   extras    — transforms3d trimesh tetgen + то, что нужно адаптеру (pyzmq msgpack opencv)
#   verify    — версии и импорты
# venv тот же, что у rtx_smoke.sh: external/venvs/univtac (isaacsim и torch там уже стоят).
set -Eeuo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO"
mkdir -p runs external/downloads external/tmp
U="$REPO/external/UniVTAC"
VENV="$REPO/external/venvs/univtac"
CONSTRAINTS="$REPO/external/venvs/univtac-constraints.txt"
ALL_STEPS=(preflight tools lfs cuda base isaaclab curobo tacex uipc extras verify)
STEPS=("$@"); [ ${#STEPS[@]} -eq 0 ] && STEPS=("${ALL_STEPS[@]}")

log() { echo "[N0VTLA] $*"; }
die() { echo "[N0VTLA] ERROR: $*" >&2; exit 1; }
CUR_STEP=""
trap '[ "$BASHPID" = "$$" ] && echo "[N0VTLA] FAILED in step: ${CUR_STEP:-?} (line $LINENO). Пришлите хвост лога."' ERR

[ -x "$VENV/bin/python" ] || die "нет $VENV — сначала bash scripts/rtx_smoke.sh"
[ -d "$U/.git" ] || die "нет $U — сначала bash scripts/setup_server.sh"
export PATH="$HOME/.local/bin:$PATH"
command -v uv >/dev/null || die "нет uv — его ставит scripts/rtx_smoke.sh"
# shellcheck disable=SC1091
source "$REPO/scripts/univtac_env.sh"
# через корпоративный прокси крупные колёса качаются медленно: дефолтных 30 с uv мало
# корпоративный прокси: медленные крупные файлы и редкие обрывы соединения -> больше таймауты и повторы
export UV_HTTP_TIMEOUT="${UV_HTTP_TIMEOUT:-300}" UV_HTTP_CONNECT_TIMEOUT="${UV_HTTP_CONNECT_TIMEOUT:-60}" UV_HTTP_RETRIES="${UV_HTTP_RETRIES:-10}"
UVPIP=(uv pip install --python "$VENV/bin/python")

gpu_cc() {  # compute capability первой GPU, напр. 8.0
  python -c "import torch; print('%d.%d' % torch.cuda.get_device_capability(0))" 2>/dev/null || echo 8.0
}

cuda_release() {  # cuda_release /path/to/cuda -> "12.4" (или пусто)
  "$1/bin/nvcc" --version 2>/dev/null | grep -o 'release [0-9.]*' | awk '{print $2}' || true
}

system_cudas() {  # все полноценные CUDA toolkit-ы на машине: "<версия> <корень>"
  local r seen=" "
  for r in /usr/local/cuda /usr/local/cuda-* /opt/cuda*            "$(dirname "$(dirname "$(readlink -f "$(command -v nvcc 2>/dev/null || echo /nonexistent)")")")"; do
    [ -x "$r/bin/nvcc" ] && [ -f "$r/include/cuda_runtime.h" ] || continue
    r="$(readlink -f "$r")"
    case "$seen" in *" $r "*) continue;; esac
    seen+="$r "
    echo "$(cuda_release "$r") $r"
  done
}

step_preflight() {
  log "GPU: $(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader | head -1); cc=$(gpu_cc)"
  . /etc/os-release && log "OS: $PRETTY_NAME"
  local t v
  for t in gcc g++ make git curl tar zip unzip pkg-config git-lfs nvcc cmake ninja apt-get dpkg; do
    if command -v "$t" >/dev/null; then
      case "$t" in
        zip|unzip) v="есть";;
        nvcc) v="$(nvcc --version 2>&1 | grep -o 'release [0-9.]*' || true) ($(command -v nvcc))";;
        *) v="$("$t" --version 2>&1 | head -1 || true)";;
      esac
      log "  $t: $v"
    else
      log "  $t: НЕТ"
    fi
  done
  command -v gcc >/dev/null && command -v g++ >/dev/null && command -v make >/dev/null     || log "  !!! нет gcc/g++/make — без них cuRobo и libuipc не собрать; без sudo это не поставить, нужен админ (build-essential)"
  log "CUDA toolkit-ы на машине (версия корень):"
  system_cudas | sed 's/^/[N0VTLA]     /'
  log "диск: $(df -h "$REPO/external" | awk 'NR==2{print $4" свободно"}') (нужно ~40 ГБ: CUDA ~8, vcpkg+сборка ~10, кэши)"
  log "proxy: http_proxy=${http_proxy:+set} https_proxy=${https_proxy:+set} no_proxy=${no_proxy:+set}"
  local url
  for url in https://github.com https://pypi.org/simple/ https://pypi.nvidia.com https://download.pytorch.org/whl/cu124/              https://data.pyg.org/whl/torch-2.5.1+cu124.html              https://developer.download.nvidia.com/compute/cuda/12.4.1/local_installers/cuda_12.4.1_550.54.15_linux.run              https://huggingface.co https://storage.googleapis.com/big_vision/paligemma_tokenizer.model              https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/4.5/Isaac/Environments/Grid/Materials/Textures/Wireframe_blue.png; do
    log "  net $(curl -s -o /dev/null -I -L --max-time 20 -w '%{http_code} %{time_total}s' "$url" || echo ' FAIL/timeout') $url"
  done
}

apt_fetch() {  # apt_fetch pkg... — скачать .deb и распаковать в external/syslibs (без sudo)
  local d="$REPO/external/syslibs/debs"
  mkdir -p "$d"
  (cd "$d" && apt-get download "$@")
  local f
  for f in "$d"/*.deb; do dpkg -x "$f" "$REPO/external/syslibs"; done
}

step_tools() {
  local need=() t
  for t in git-lfs pkg-config zip unzip; do command -v "$t" >/dev/null || need+=("$t"); done
  if [ ${#need[@]} -eq 0 ]; then log "все утилиты есть"; return; fi
  log "докачиваю без sudo: ${need[*]}"
  apt_fetch "${need[@]}"
  source "$REPO/scripts/univtac_env.sh"
  for t in "${need[@]}"; do command -v "$t" >/dev/null && log "  $t: ok" || log "  $t: всё ещё нет"; done
}

step_lfs() {
  # policy/ (чужие бейзлайны, веса smolvla) не качаем — нужны только ассеты симулятора
  bash "$REPO/scripts/fetch_lfs_pointers.sh" "$U" third_party/TacEx assets envs task_config
}

step_cuda() {
  local dir="$REPO/external/cuda-12.4"
  if [ -x "$dir/bin/nvcc" ]; then log "CUDA уже есть: $dir -> $(readlink -f "$dir"), release $(cuda_release "$dir")"; return; fi
  # системный toolkit подходит, если это 12.4 (как у torch cu124 и в env.yaml libuipc) — или если явно задан USE_SYSTEM_CUDA=<корень>
  local sys=""
  if [ -n "${USE_SYSTEM_CUDA:-}" ]; then
    sys="$USE_SYSTEM_CUDA"
  else
    sys="$(system_cudas | awk '$1=="12.4"{print $2; exit}')"
  fi
  if [ -n "$sys" ]; then
    [ -x "$sys/bin/nvcc" ] || die "в $sys нет bin/nvcc"
    ln -sfn "$sys" "$dir"
    log "беру системный CUDA $(cuda_release "$sys"): $dir -> $sys"
    source "$REPO/scripts/univtac_env.sh"
    return
  fi
  log "системного CUDA 12.4 нет (есть: $(system_cudas | awk '{print $1}' | tr '
' ' ')); другой 12.x можно взять: USE_SYSTEM_CUDA=<корень>"
  local run="cuda_12.4.1_550.54.15_linux.run"
  local f="$REPO/external/downloads/$run"
  log "качаю $run (~4.3 ГБ, докачка при обрыве)"
  curl -fL -C - -o "$f" "https://developer.download.nvidia.com/compute/cuda/12.4.1/local_installers/$run"
  log "ставлю только toolkit в $dir (драйвер не трогаем)"
  sh "$f" --silent --toolkit --toolkitpath="$dir" --no-man-page --override --tmpdir="$REPO/external/tmp"     || { tail -40 /tmp/cuda-installer.log 2>/dev/null; die "runfile CUDA не встал (лог выше)"; }
  "$dir/bin/nvcc" --version | tail -2
  source "$REPO/scripts/univtac_env.sh"
  log "CUDA ок; runfile можно удалить: rm $f"
}

step_base() {
  # фиксируем то, что уже стоит и проверено rtx_smoke: torch 2.5.1+cu124 и numpy от isaacsim
  local np; np="$(python -c 'import numpy; print(numpy.__version__)')"
  printf 'torch==2.5.1\ntorchvision==0.20.1\nnumpy==%s\n' "$np" > "$CONSTRAINTS"
  log "constraints: $(tr '\n' ' ' < "$CONSTRAINTS")"
  "${UVPIP[@]}" -c "$CONSTRAINTS" 'setuptools<82' wheel pip toml pybind11 mypy setuptools_scm \
    'cmake==3.26.4' ninja
  log "cmake: $(cmake --version | head -1)"
}

step_isaaclab() {
  if uv pip show --python "$VENV/bin/python" isaaclab >/dev/null 2>&1; then log "isaaclab уже стоит"; return; fi
  local d="$U/third_party/IsaacLab"
  [ -d "$d/.git" ] || git clone https://github.com/isaac-sim/IsaacLab "$d"
  git -C "$d" checkout -q v2.1.1
  "${UVPIP[@]}" -c "$CONSTRAINTS" flatdict==4.0.1 --no-build-isolation
  # то же, что isaaclab.sh -i (все source/*), но без переустановки torch и без rl-фреймворков
  local args=() p
  for p in "$d"/source/*/; do [ -f "$p/setup.py" ] && args+=(-e "$p"); done
  log "isaaclab пакеты: ${args[*]}"
  "${UVPIP[@]}" -c "$CONSTRAINTS" --no-build-isolation "${args[@]}"
}

step_curobo() {
  if uv pip show --python "$VENV/bin/python" nvidia_curobo >/dev/null 2>&1; then log "curobo уже стоит"; return; fi
  [ -n "${CUDA_HOME:-}" ] || die "нет CUDA_HOME — сначала шаг cuda"
  local d="$U/third_party/curobo"
  [ -d "$d/.git" ] || git clone https://github.com/NVlabs/curobo.git "$d"
  git -C "$d" checkout -q 0a50de1ba72db304195d59d9d0b1ed269696047f
  if command -v git-lfs >/dev/null; then
    (cd "$d" && git lfs install --local && git lfs pull) || log "WARN: git lfs pull не прошёл"
  else
    log "WARN: нет git-lfs — ассеты cuRobo в LFS не скачаются (шаг tools)"
  fi
  export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-$(gpu_cc)}"
  log "TORCH_CUDA_ARCH_LIST=$TORCH_CUDA_ARCH_LIST CUDA_HOME=$CUDA_HOME"
  "${UVPIP[@]}" -c "$CONSTRAINTS" warp-lang==1.0.0 --no-build-isolation
  local t0=$SECONDS
  (cd "$d" && "${UVPIP[@]}" -c "$CONSTRAINTS" --no-build-isolation -v -e .)
  log "curobo собран за $((SECONDS - t0)) с"
}

step_tacex() {
  local d="$U/third_party/TacEx"
  # tacex/setup.py требует torch_scatter прямой ссылкой на колесо под torch 2.8+cu128 (не наш torch 2.5.1);
  # оригинальный install.sh потом его сносит и ставит pt25cu124. Мы подменяем зависимость через --override:
  #   1) готовое колесо pt25cu124 с data.pyg.org — если качается (через здешний прокси этот хост почти мёртв:
  #      16 КБ за 5 мин, обрыв SSL), поэтому быстрый отказ при скорости < 20 КБ/с дольше 60 с;
  #   2) иначе — сборка torch-scatter 2.1.2 из sdist с PyPI (PyPI через прокси быстрый) под эту GPU, ~5–15 мин.
  # Можно положить колесо вручную: external/downloads/<имя ниже> — тогда скачивание пропускается.
  local whl="torch_scatter-2.1.2+pt25cu124-cp310-cp310-linux_x86_64.whl"
  local f="$REPO/external/downloads/$whl"
  local ovr="$REPO/external/venvs/univtac-overrides.txt"
  if [ ! -s "$f" ]; then
    log "пробую скачать $whl с data.pyg.org"
    rm -f "$f.part"
    if curl -fL --retry 2 --speed-limit 20000 --speed-time 60 -o "$f.part"         "https://data.pyg.org/whl/torch-2.5.0%2Bcu124/torch_scatter-2.1.2%2Bpt25cu124-cp310-cp310-linux_x86_64.whl"; then
      mv "$f.part" "$f"
    else
      rm -f "$f.part"
      log "data.pyg.org не отдаёт колесо — соберу torch-scatter из исходников (PyPI)"
    fi
  fi
  if [ -s "$f" ]; then
    log "torch_scatter: колесо $(du -h "$f" | cut -f1)"
    echo "torch-scatter @ file://$f" > "$ovr"
  else
    echo "torch-scatter==2.1.2" > "$ovr"
    export FORCE_CUDA=1 TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-$(gpu_cc)}" MAX_JOBS="${MAX_JOBS:-$(nproc)}"
    log "сборка из sdist: TORCH_CUDA_ARCH_LIST=$TORCH_CUDA_ARCH_LIST MAX_JOBS=$MAX_JOBS CUDA_HOME=$CUDA_HOME"
  fi
  local sv; sv="$(uv pip show --python "$VENV/bin/python" torch_scatter 2>/dev/null | awk '/^Version/{print $2}' || true)"
  # колесо даёт версию 2.1.2+pt25cu124, сборка из исходников — 2.1.2; pt28-колесо (если вдруг стоит) сносим
  case "$sv" in
    2.1.2|2.1.2+pt25cu124) log "torch_scatter $sv уже стоит";;
    *)
      [ -n "$sv" ] && uv pip uninstall --python "$VENV/bin/python" torch_scatter
      local t0=$SECONDS
      "${UVPIP[@]}" -c "$CONSTRAINTS" --override "$ovr" --no-build-isolation -v "$(cat "$ovr")" 2>&1         | grep -vE '^\s*$' | tail -40
      log "torch_scatter поставлен за $((SECONDS - t0)) с";;
  esac
  if uv pip show --python "$VENV/bin/python" tacex >/dev/null 2>&1; then
    log "tacex уже стоит"
  else
    "${UVPIP[@]}" -c "$CONSTRAINTS" --override "$ovr" --no-build-isolation       -e "$d/source/tacex" -e "$d/source/tacex_assets" -e "$d/source/tacex_tasks"
  fi
  python -c "import torch, torch_scatter; x=torch.arange(6.,device='cuda'); i=torch.tensor([0,0,1,1,2,2],device='cuda'); print('[N0VTLA] torch_scatter', torch_scatter.__version__, 'cuda scatter_sum:', torch_scatter.scatter_sum(x,i).tolist())"
}

step_uipc() {
  if uv pip show --python "$VENV/bin/python" tacex_uipc >/dev/null 2>&1; then log "tacex_uipc уже стоит"; return; fi
  [ -n "${CUDA_HOME:-}" ] || die "нет CUDA_HOME — сначала шаг cuda"
  local v="$REPO/external/vcpkg"
  if [ ! -x "$v/vcpkg" ]; then
    [ -d "$v/.git" ] || git clone https://github.com/microsoft/vcpkg.git "$v"
    "$v/bootstrap-vcpkg.sh" -disableMetrics
  fi
  source "$REPO/scripts/univtac_env.sh"
  [ -n "${CMAKE_TOOLCHAIN_FILE:-}" ] || die "vcpkg не поднялся"
  vcpkg_hash_overlays
  export CMAKE_CUDA_ARCHITECTURES="${CMAKE_CUDA_ARCHITECTURES:-$(gpu_cc | tr -d .)}"
  log "CMAKE_CUDA_ARCHITECTURES=$CMAKE_CUDA_ARCHITECTURES CMAKE_TOOLCHAIN_FILE=$CMAKE_TOOLCHAIN_FILE"
  local d="$U/third_party/TacEx/source/tacex_uipc"
  rm -rf "$d/build"
  local t0=$SECONDS
  # зависимость tacex_uipc ставим заранее: тогда долгая сборка не упадёт на сетевом сбое при разрешении зависимостей
  "${UVPIP[@]}" -c "$CONSTRAINTS" 'wildmeshing>=0.4.1'
  local blog="$REPO/runs/uipc_build.log"
  log "сборка libuipc, полный лог: runs/uipc_build.log"
  if ! (cd "$d" && "${UVPIP[@]}" -c "$CONSTRAINTS" --no-build-isolation -v -e .) > "$blog" 2>&1; then
    uipc_diag "$d" "$blog"
    die "сборка tacex_uipc упала (диагностика выше)"
  fi
  log "tacex_uipc собран за $((SECONDS - t0)) с"
}

# Порты vcpkg, у которых GitHub-архив тега изменился и хэш в порте больше не совпадает
# ("download ... had an unexpected hash"). Формат: <порт> <версия> <ожидаемый sha512> <фактический sha512>.
# Фактический хэш проверен дважды: на сервере (через прокси) и с другой машины напрямую — совпал, т.е. это не прокси.
VCPKG_HASH_FIXES=(
  "tinygltf 2.9.3 4f4d479a8ad8dd858340b0bfa5af4fdc9073279e59c4240918d5dfce94d2b50b87bc0acad0a2e7659d090dd4aa3b34b456550749fe57bb4f7b58ac2f2b6927aa 6dbcff3ea602d0aa45ddd87a87d32ab5ab5453901891dbccfbc660746fe11c5bd814d6f74707244351dd6326e17f6d9ad7c384417db126122cc4a2cba20b205c"
)

vcpkg_hash_overlays() {  # копия порта нужной версии из истории vcpkg с исправленным SHA512 -> VCPKG_OVERLAY_PORTS
  local v="$REPO/external/vcpkg" ov="$REPO/external/vcpkg-overlay" e port ver old new tree
  mkdir -p "$ov"
  for e in "${VCPKG_HASH_FIXES[@]}"; do
    read -r port ver old new <<< "$e"
    tree="$(python - "$v/versions/${port:0:1}-/$port.json" "$ver" <<'PY2'
import json, sys
for x in json.load(open(sys.argv[1]))["versions"]:
    if sys.argv[2] in (x.get("version"), x.get("version-string"), x.get("version-semver"), x.get("version-date")):
        print(x["git-tree"]); break
PY2
)"
    [ -n "$tree" ] || die "не нашёл $port $ver в истории vcpkg"
    rm -rf "${ov:?}/$port"; mkdir -p "$ov/$port"
    git -C "$v" archive "$tree" | tar -x -C "$ov/$port"
    grep -q "$old" "$ov/$port/portfile.cmake" || die "в порте $port $ver нет ожидаемого SHA512 — проверьте VCPKG_HASH_FIXES"
    sed -i "s/$old/$new/" "$ov/$port/portfile.cmake"
    rm -f "$v/downloads/"*"$port"*.part
    log "overlay-порт $port $ver: SHA512 исправлен (git-tree $tree)"
  done
  export VCPKG_OVERLAY_PORTS="$ov"
  log "VCPKG_OVERLAY_PORTS=$VCPKG_OVERLAY_PORTS"
}

uipc_diag() {  # uipc_diag <tacex_uipc dir> <build log> — выжимка причин падения CMake/vcpkg
  local d="$1" blog="$2" f
  log "--- окружение сборки: cmake $(cmake --version | head -1 | awk '{print $3}'), CUDACXX=${CUDACXX:-}, CC=$(command -v gcc)"
  log "--- CMake Error / vcpkg error в runs/uipc_build.log:"
  grep -nE 'CMake Error|CMake Warning \(dev\)|error:|Error:|failed|FAILED|Could NOT|not found|vcpkg' "$blog"     | grep -vE 'warning: The `UV_NATIVE_TLS`' | head -60 | cut -c1-300
  log "--- первые 25 строк после первой 'CMake Error':"
  grep -n -m1 -A25 'CMake Error' "$blog" | cut -c1-300 || true
  for f in "$d/build/vcpkg-manifest-install.log" "$d/build/CMakeFiles/CMakeError.log" "$d/build/CMakeFiles/CMakeConfigureLog.yaml"; do
    [ -f "$f" ] && { log "--- хвост $f:"; tail -40 "$f" | cut -c1-300; }
  done
  for f in $(ls -t "$REPO"/external/vcpkg/buildtrees/*/*-err.log 2>/dev/null | head -3); do
    log "--- vcpkg $f:"; tail -30 "$f" | cut -c1-300
  done
  log "--- хвост runs/uipc_build.log:"
  tail -60 "$blog" | grep -vE '^\s+File "|^\s+(return|self|super|cmd_obj|dist|files|raise)' | cut -c1-300
}

step_extras() {
  "${UVPIP[@]}" -c "$CONSTRAINTS" transforms3d trimesh tetgen pyzmq msgpack opencv-python
}

step_verify() {
  log "версии:"
  uv pip list --python "$VENV/bin/python" 2>/dev/null \
    | grep -iE '^(torch|torchvision|numpy|isaacsim|isaaclab|nvidia-curobo|warp-lang|tacex|torch-scatter|opencv-python|pyzmq|msgpack|trimesh) ' \
    | sed 's/^/[N0VTLA]   /'
  local m
  for m in torch curobo uipc torch_scatter cv2 zmq msgpack trimesh transforms3d; do
    if out="$(python -c "import $m" 2>&1)"; then log "  import $m: ok"; else log "  import $m: FAIL — $(echo "$out" | tail -1)"; fi
  done
  python - <<'PY' 2>&1 | sed 's/^/[N0VTLA]   /' || true
import torch
from curobo.types.base import TensorDeviceType
from curobo.geom.types import Cuboid
print("curobo tensor device:", TensorDeviceType().device, "| cuda", torch.cuda.is_available())
PY
  log "дальше: проверка TacEx в симуляторе (docs/RUN.md, шаг 1)"
}

for s in "${STEPS[@]}"; do
  declare -F "step_$s" >/dev/null || die "неизвестный шаг: $s (есть: ${ALL_STEPS[*]})"
  CUR_STEP="$s"
  t0=$SECONDS
  log "===== шаг $s"
  "step_$s"
  log "===== шаг $s: готово за $((SECONDS - t0)) с"
done
log "install_univtac_uv: всё ($*)"
