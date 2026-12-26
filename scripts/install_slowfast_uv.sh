#!/usr/bin/env bash
# Установка двух slow-fast моделей под UniVTAC: GuidedVTLA и TacForcing (код, окружения, готовые веса).
#   bash scripts/install_slowfast_uv.sh 2>&1 | tee runs/install_slowfast.log
# Нужен уже работающий UniVTAC (scripts/install_univtac_uv.sh). Повтор безопасен: готовое пропускается.
# Шаги (можно по отдельности): guided tacforcing tokenizer ckpt check
#   guided     — external/slowfast/GuidedVTLA + venv external/venvs/guidedvtla + клиент в UniVTAC/policy/guidedvtla
#   tacforcing — external/slowfast/TacForcing + venv external/venvs/tacforcing
#   tokenizer  — токенизатор PaliGemma (4 МБ), общий для обеих
#   ckpt       — веса задач из SF_TASKS: 15.9 + 12.8 ГБ на задачу
#   check      — видит ли jax карту, хватает ли пакетов в окружении симулятора
# Настройки: SF_TASKS="insert_hole lift_can" (по умолчанию insert_hole), SF_MODELS="guided tacforcing".
set -Eeuo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO"
W="$REPO/external/slowfast"
U="$REPO/external/UniVTAC"
VG="$REPO/external/venvs/guidedvtla"; VT="$REPO/external/venvs/tacforcing"; VS="$REPO/external/venvs/univtac"
G_SHA=694863f4785ec5b4031527138a94de38500cffc4; T_SHA=fb166fa581833638973aa01d3b6971d423b614b2
G_CKPT=85afd1d54dc89108e027b34722f6ffbcde25c413; T_CKPT=24089c38c147a6eecb128db8958b2c47684fd629  # ревизии весов на Hugging Face
SF_TASKS="${SF_TASKS:-insert_hole}"
SF_MODELS="${SF_MODELS:-guided tacforcing}"
ALL_STEPS=(guided tacforcing tokenizer ckpt check)
STEPS=("$@"); [ ${#STEPS[@]} -eq 0 ] && STEPS=("${ALL_STEPS[@]}")
CUR_STEP=""
log() { echo "[SF] $*"; }
die() { echo "[SF] ОШИБКА: $*" >&2; exit 1; }
want() { case " $SF_MODELS " in *" $1 "*) return 0 ;; *) return 1 ;; esac; }
trap '[ "$BASHPID" = "$$" ] && echo "[SF] упало на шаге: ${CUR_STEP:-?} (строка $LINENO). Пришлите runs/install_slowfast.log"' ERR

[ -x "$VS/bin/python" ] && [ -f "$U/envs/_base_task.py" ] || die "нет UniVTAC — сначала bash scripts/install_univtac_uv.sh"
export PATH="$HOME/.local/bin:$PATH"
command -v uv >/dev/null || die "нет uv"
export UV_HTTP_TIMEOUT="${UV_HTTP_TIMEOUT:-300}" UV_HTTP_CONNECT_TIMEOUT="${UV_HTTP_CONNECT_TIMEOUT:-60}" UV_HTTP_RETRIES="${UV_HTTP_RETRIES:-10}"
export GIT_LFS_SKIP_SMUDGE=1
mkdir -p "$W" "$REPO/runs"

free_gb() { df -Pk "$W" | awk 'NR==2{print int($4/1048576)}'; }

clone_at() {  # clone_at <url> <папка> <коммит>
  [ -d "$2/.git" ] || git clone "$1" "$2"
  git -C "$2" cat-file -e "$3^{commit}" 2>/dev/null || git -C "$2" fetch origin
  git -C "$2" checkout -q "$3"
  log "$(basename "$2"): $(git -C "$2" rev-parse --short HEAD)"
}

step_guided() {
  want guided || { log "пропуск"; return 0; }
  clone_at https://github.com/Shengqi77/GuidedVTLA.git "$W/GuidedVTLA" "$G_SHA"
  (cd "$W/GuidedVTLA" && UV_PROJECT_ENVIRONMENT="$VG" uv sync --frozen --python 3.11)
  # клиент для симулятора: их установщик копирует deployment/univtac в UniVTAC/policy/guidedvtla
  local dest="$U/policy/guidedvtla" mark="$U/policy/guidedvtla/.sf_commit"
  if [ -d "$dest" ] && [ "$(cat "$mark" 2>/dev/null)" = "$G_SHA" ]; then
    log "клиент уже стоит: $dest"
  else
    if [ -d "$dest" ]; then
      [ -f "$mark" ] || die "$dest уже есть, но поставлен не этим скриптом — переименуйте его"
      rm -rf "$dest"
    fi
    (cd "$W/GuidedVTLA" && "$VG/bin/python" scripts/install_univtac.py --univtac-root "$U" --host 127.0.0.1 --port 9160)
    echo "$G_SHA" > "$mark"
  fi
  [ -f "$U/policy/task_settings.json" ] || die "в UniVTAC нет policy/task_settings.json, клиент GuidedVTLA без него не стартует"
  if ! "$VS/bin/python" -c 'import msgpack, websockets.sync.client' 2>/dev/null; then
    log "ставлю msgpack и websockets в окружение симулятора"
    uv pip install --python "$VS/bin/python" --no-deps msgpack 'websockets>=12,<16'
  fi
}

step_tacforcing() {
  want tacforcing || { log "пропуск"; return 0; }
  clone_at https://github.com/SJTU-DENG-Lab/TacForcing.git "$W/TacForcing" "$T_SHA"
  [ -x "$VT/bin/python" ] || uv venv --python 3.11 "$VT"
  # библиотеки CUDA — тех же версий, что у ForceVLA: с ними jax 0.5.3 на этой карте уже работал
  grep -E '^nvidia-[a-z-]+-cu12==' scripts/requirements/forcevla.txt > "$W/nvidia-constraints.txt"
  uv pip install --python "$VT/bin/python" -c "$W/nvidia-constraints.txt" -e "$W/TacForcing"
}

step_tokenizer() { N0VTLA_DATA_HOME="$W/openpi" bash scripts/fetch_paligemma_tokenizer.sh; }

hf_get() {  # hf_get <репозиторий> <ревизия> <маска> <куда> <сколько ГБ>
  local hf="" c
  for c in "$REPO/external/venvs/vtla/bin/hf" "$VG/bin/hf" "$VG/bin/huggingface-cli" "$REPO/external/venvs/forcevla/bin/huggingface-cli"; do
    [ -x "$c" ] && { hf="$c"; break; }
  done
  [ -n "$hf" ] || die "нечем качать с Hugging Face: нет hf ни в одном окружении"
  [ "$(free_gb)" -ge "$5" ] || die "мало места: свободно $(free_gb) ГБ, нужно хотя бы $5"
  mkdir -p "$4"
  HF_HUB_OFFLINE=0 "$hf" download "$1" --revision "$2" --include "$3" --local-dir "$4" > /dev/null
}

step_ckpt() {
  local t d ok
  log "свободно $(free_gb) ГБ"
  for t in $SF_TASKS; do
    if want guided; then
      d="$W/checkpoints/guided"; ok="$d/.$t.ok"
      if [ "$(cat "$ok" 2>/dev/null)" != "$G_CKPT" ]; then
        hf_get XSQ77/GuidedVTLA-UniVTAC-CKPT "$G_CKPT" "$t/19999/*" "$d" 20
        [ -d "$d/$t/19999/params" ] && [ -d "$d/$t/19999/assets" ] || die "веса GuidedVTLA $t скачаны не полностью"
        echo "$G_CKPT" > "$ok"
      fi
      log "GuidedVTLA $t: $(du -sh "$d/$t" | cut -f1) (ожидаем 15G)"
    fi
    if want tacforcing; then
      case "$t" in insert_HDMI|grasp_classify) log "TacForcing: весов для $t авторы не выложили, пропуск"; continue ;; esac
      d="$W/checkpoints/tacforcing"; ok="$d/.$t.ok"
      if [ "$(cat "$ok" 2>/dev/null)" != "$T_CKPT" ]; then
        hf_get 88runaway/TacForcing "$T_CKPT" "$t/*" "$d" 17
        [ -d "$d/$t/params" ] && [ -f "$d/$t/assets/norm_stats.json" ] || die "веса TacForcing $t скачаны не полностью"
        echo "$T_CKPT" > "$ok"
      fi
      log "TacForcing $t: $(du -sh "$d/$t" | cut -f1) (ожидаем 12G)"
    fi
  done
}

jax_sees_gpu() {
  env -u LD_LIBRARY_PATH -u LD_PRELOAD XLA_PYTHON_CLIENT_PREALLOCATE=false "$1/bin/python" - <<'PY'
import jax, jax.numpy as jnp
x = jnp.ones((512, 512))
print("[SF]   jax", jax.__version__, jax.devices(), "счёт на карте:", float((x @ x).sum()) == 512**3)
assert jax.default_backend() == "gpu", "jax не видит карту"
PY
}

step_check() {
  if want guided; then
    log "GuidedVTLA:"; jax_sees_gpu "$VG"
    (cd "$W/GuidedVTLA" && env -u LD_LIBRARY_PATH -u LD_PRELOAD JAX_PLATFORMS=cpu "$VG/bin/python" scripts/serve.py --help > /dev/null) && log "  сервер импортируется"
  fi
  if want tacforcing; then
    log "TacForcing:"; jax_sees_gpu "$VT"
    (cd "$W/TacForcing" && env -u LD_LIBRARY_PATH -u LD_PRELOAD JAX_PLATFORMS=cpu "$VT/bin/python" -m tacforcing.inference.server --help > /dev/null) && log "  сервер импортируется"
  fi
  "$VS/bin/python" - <<'PY'
import importlib
for m in ("torch", "torchvision", "yaml", "cv2", "msgpack", "websockets"):
    mod = importlib.import_module(m)
    print(f"[SF]   симулятор: {m} {getattr(mod, '__version__', '')}")
import websockets.sync.client  # noqa: F401
import torchvision.transforms.functional  # noqa: F401
PY
}

for s in "${STEPS[@]}"; do
  declare -F "step_$s" >/dev/null || die "неизвестный шаг: $s (есть: ${ALL_STEPS[*]})"
  CUR_STEP="$s"; t0=$SECONDS
  log "===== шаг $s"
  "step_$s"
  log "===== шаг $s: готово за $((SECONDS - t0)) с"
done
log "install_slowfast_uv: всё. Дальше: bash scripts/run_univtac_slowfast.sh"
