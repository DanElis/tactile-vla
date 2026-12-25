#!/usr/bin/env bash
# ForceBench + ForceVLA через uv, без sudo.
#   bash scripts/install_forcebench_uv.sh 2>&1 | tee runs/fb_install.log
# Шаги (повтор безопасен, можно указать отдельные): preflight clone sim syslibs assets smoke model tokenizer ckpt
#   sim    — external/venvs/forcebench: Python 3.12, Isaac Sim 6.0.1, Isaac Lab 3.0.0b2
#   smoke  — короткий запуск сцены без модели: покажет, работает ли симулятор на этой GPU
#   model  — external/venvs/forcevla: Python 3.11, jax 0.5.3 (отдельно от симулятора)
#   ckpt   — веса ForceVLA, ~12.3 ГБ на задачу. По умолчанию weight_sort; ещё: FB_TASKS="nut_thread rattle_sort"
# smoke стоит до model/ckpt намеренно: если симулятор не заработает, веса качать незачем.
set -Eeuo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO"
SRC="$REPO/external/ForceBench"
REF=31acf7353d2f723985e6576a5708f67a81707d61
CKPT_REV=3599192e90ab909807a90266344dad82a7d75db3
SIM_VENV="$REPO/external/venvs/forcebench"
MODEL_VENV="$REPO/external/venvs/forcevla"
FB_TASKS="${FB_TASKS:-weight_sort}"
ALL_STEPS=(preflight clone sim syslibs assets smoke model tokenizer ckpt)
STEPS=("$@"); [ ${#STEPS[@]} -eq 0 ] && STEPS=("${ALL_STEPS[@]}")
CUR_STEP=""
log() { echo "[FB] $*"; }
die() { echo "[FB] ERROR: $*" >&2; exit 1; }
trap '[ "$BASHPID" = "$$" ] && echo "[FB] FAILED in step: ${CUR_STEP:-?} (line $LINENO). Пришлите хвост лога."' ERR
export PATH="$HOME/.local/bin:$PATH"
export UV_HTTP_TIMEOUT="${UV_HTTP_TIMEOUT:-300}" UV_HTTP_CONNECT_TIMEOUT="${UV_HTTP_CONNECT_TIMEOUT:-60}" UV_HTTP_RETRIES="${UV_HTTP_RETRIES:-10}"
mkdir -p runs external/venvs external/downloads
# shellcheck disable=SC1091
source scripts/forcebench_env.sh
mkdir -p "$FB_WORK"
TOOLS_VENV="$REPO/external/venvs/fbtools"   # только usd-core, для сборки ассетов

step_preflight() {
  command -v uv >/dev/null || die "нет uv"
  log "$(uv --version); glibc $(ldd --version | sed -n 1p | awk '{print $NF}'); место: $(df -h --output=avail "$REPO" | tail -1)"
  nvidia-smi --query-gpu=index,name,driver_version,memory.used,memory.total --format=csv,noheader | sed 's/^/[FB]   GPU /'
  log "авторы проверяли на H200 (тоже без RT-ядер), драйвер 560.35.05"
  local free; free=$(df --output=avail -BG "$REPO" | tail -1 | tr -dc 0-9)
  [ "$free" -ge 70 ] || log "ВНИМАНИЕ: свободно ${free} ГБ, желательно от 70 ГБ (все 7 задач — ещё +75 ГБ)"
}

step_clone() {
  [ -d "$SRC/.git" ] || git clone https://github.com/forcebench-platform/ForceBench.git "$SRC"
  [ "$(git -C "$SRC" rev-parse HEAD)" = "$REF" ] || { git -C "$SRC" fetch origin "$REF"; git -C "$SRC" checkout -q --detach "$REF"; }
  log "ForceBench $(git -C "$SRC" rev-parse --short HEAD)"
}

step_sim() {
  # 3.12.13 — на ней авторы проверяли сборку ассетов; старый uv её может не знать
  [ -x "$SIM_VENV/bin/python" ] || uv venv --python 3.12.13 "$SIM_VENV" || uv venv --python 3.12 "$SIM_VENV"
  uv pip sync --python "$SIM_VENV/bin/python" --index-strategy unsafe-best-match \
    --extra-index-url https://pypi.nvidia.com --extra-index-url https://download.pytorch.org/whl/cu128 \
    scripts/requirements/forcebench-sim.txt
  uv pip install --python "$SIM_VENV/bin/python" --no-deps -e "$SRC"
  "$SIM_VENV/bin/python" - <<'PY'
import importlib.metadata as m, torch
print("[FB]  ", {p: m.version(p) for p in ("isaacsim", "isaaclab", "torch", "numpy", "usd-core", "warp-lang")})
print("[FB]   cuda", torch.version.cuda, "available", torch.cuda.is_available())
assert torch.cuda.is_available(), "torch не видит GPU"
PY
}

step_syslibs() {
  local need=() so
  for so in libXt.so.6:libxt6 libSM.so.6:libsm6 libICE.so.6:libice6 libGLU.so.1:libglu1-mesa; do
    ldconfig -p | grep -F "${so%%:*}" >/dev/null || [ -e "$REPO/external/syslibs/usr/lib/x86_64-linux-gnu/${so%%:*}" ] || need+=("${so##*:}")
  done
  if [ ${#need[@]} -eq 0 ]; then log "системные библиотеки на месте"; return; fi
  log "докачиваю без sudo: ${need[*]}"
  local d="$REPO/external/syslibs/debs-forcebench"; mkdir -p "$d"
  (cd "$d" && apt-get download "${need[@]}")
  local f; for f in "$d"/*.deb; do dpkg -x "$f" "$REPO/external/syslibs"; done
}

# Отчёты ForceBench — тысячи строк JSON: целиком в файл, в лог только итог и ошибки
asset_report() {
  "$TOOLS_VENV/bin/python" - "$1" <<'PY'
import collections, json, sys
try:
    r = json.load(open(sys.argv[1], encoding="utf-8"))
except ValueError:
    print("[FB]   отчёт не разобран:", open(sys.argv[1], encoding="utf-8").read()[-2000:]); raise SystemExit
rows = r.get("files", []) + r.get("build_inputs", [])
if rows:
    print("[FB]   файлы:", dict(collections.Counter(x["status"] for x in rows)))
for x in rows:
    if x["status"] in ("failed", "missing"):
        print("[FB]   НЕТ:", x.get("file", x.get("path")), "|", x.get("error", x["status"]))
for x in r.get("issues", []):
    print("[FB]   ПРОБЛЕМА:", x)
if r.get("error"):
    print("[FB]   ОШИБКА:", r["error"])
print("[FB]   проверка пройдена:", r.get("checks_passed"))
PY
}

step_assets() {
  # все 8 задач, ~8 ГБ; скачанное проверяется по SHA256 и при повторе не качается заново.
  # 5 файлов ForceBench собирает на месте и сверяет побайтно. Для этого нужен чистый usd-core:
  # в окружении симулятора usd-exchange перезаписывает его файлы (pxr/*), и SHA256 не сходится.
  [ -x "$TOOLS_VENV/bin/python" ] || uv venv --python 3.12.13 "$TOOLS_VENV" || uv venv --python 3.12 "$TOOLS_VENV"
  uv pip install --python "$TOOLS_VENV/bin/python" usd-core==25.11
  local rep="$REPO/runs/fb_assets_download.json" ok=1
  log "качаю и собираю ассеты, вывода может не быть долго; отчёт: $rep"
  (cd "$SRC" && env -u PYTHONPATH -u LD_PRELOAD -u LD_LIBRARY_PATH "$TOOLS_VENV/bin/python" tools/download_assets.py \
    --source-dir "$FB_WORK/asset-source" --cache-dir "$FB_WORK/download-cache" --workers 4) > "$rep" || ok=0
  asset_report "$rep"
  [ "$ok" = 1 ] || die "ассеты скачаны или собраны не полностью (строки НЕТ/ПРОБЛЕМА выше)"
  rep="$REPO/runs/fb_assets_prepare.json"
  (cd "$SRC" && "$SIM_VENV/bin/python" tools/prepare_assets.py --source-dir "$FB_WORK/asset-source" --asset-dir "$FB_WORK/assets") > "$rep" || ok=0
  asset_report "$rep"
  [ "$ok" = 1 ] || die "ассеты не прошли проверку при копировании (строки ПРОБЛЕМА выше)"
  log "ассеты: $(du -sh "$FB_WORK/assets" | cut -f1)"
}

run_smoke() {  # run_smoke <папка результата>
  (cd "$SRC" && CUDA_VISIBLE_DEVICES="${SIM_GPU:-0}" timeout -k 60 45m "$SIM_VENV/bin/python" scripts/evaluation/inference_forcebench_vectorized.py \
     --task weight_sort --seed_start 300 --num_envs 2 --max_steps 10 --smoke_hold --save_images --save_rollouts \
     --output_dir "$1" --enable_cameras --viz none --device cuda:0) > "$REPO/runs/fb_smoke_sim.log" 2>&1
}

step_smoke() {
  # shellcheck disable=SC1091
  source "$REPO/scripts/forcebench_env.sh"
  local out rc=0 t0=$SECONDS
  out="$FB_WORK/scratch/smoke_$(date +%Y%m%d_%H%M%S)"; mkdir -p "$FB_WORK/scratch"
  log "первый старт может идти больше 10 минут; лог: runs/fb_smoke_sim.log"
  run_smoke "$out" || rc=$?
  if [ ! -f "$out/aggregate.json" ] && grep -aqE 'CXXABI_1\.3\.1[45]' "$REPO/runs/fb_smoke_sim.log" && [ ! -f "$REPO/external/libstdcxx14/libstdc++.so.6" ]; then
    log "системная libstdc++ старая, беру свежую и повторяю"
    cp "$REPO/runs/fb_smoke_sim.log" "$REPO/runs/fb_smoke_sim_1.log"
    uv run --no-project --with zstandard python "$REPO/scripts/fetch_libstdcxx.py" "$REPO/external/libstdcxx14"
    # shellcheck disable=SC1091
    source "$REPO/scripts/forcebench_env.sh"
    rc=0; out="${out}_2"; run_smoke "$out" || rc=$?
  fi
  grep -aE 'FORCEBENCH_VECTOR|CXXABI|GLIBCXX' "$REPO/runs/fb_smoke_sim.log" | tail -12 | cut -c1-400 | sed 's/^/[FB]   /' || true
  if [ ! -f "$out/aggregate.json" ]; then
    grep -aiE '\[Error\]|Error:|Traceback|vulkan|driver' "$REPO/runs/fb_smoke_sim.log" | sort | uniq -c | sort -rn | head -25 | cut -c1-300 || true
    die "симулятор не прошёл проверку (код $rc, $((SECONDS - t0)) с). Пришлите runs/fb_smoke_sim.log"
  fi
  [ $rc -eq 0 ] || log "ВНИМАНИЕ: результат есть, но симулятор вышел с кодом $rc"
  mkdir -p "$REPO/runs/fb_smoke"
  cp "$out"/seed_300/*.png "$out/aggregate.json" "$REPO/runs/fb_smoke/"
  log "SMOKE PASS за $((SECONDS - t0)) с; кадры: runs/fb_smoke/*.png"
}

step_model() {
  [ -x "$MODEL_VENV/bin/python" ] || uv venv --python 3.11 "$MODEL_VENV"
  uv pip sync --python "$MODEL_VENV/bin/python" --index-strategy unsafe-best-match \
    --extra-index-url https://download.pytorch.org/whl/cpu scripts/requirements/forcevla.txt
  env -u LD_LIBRARY_PATH -u LD_PRELOAD CUDA_VISIBLE_DEVICES="${MODEL_GPU:-0}" XLA_PYTHON_CLIENT_PREALLOCATE=false "$MODEL_VENV/bin/python" - <<'PY'
import jax
print("[FB]   jax", jax.__version__, jax.devices())
assert jax.default_backend() == "gpu", "jax не видит GPU"
PY
}

step_tokenizer() { N0VTLA_DATA_HOME="$FB_WORK/openpi" bash scripts/fetch_paligemma_tokenizer.sh; }

step_ckpt() {
  local t d="$FB_WORK/checkpoints/ForceBench-ForceVLA"
  for t in $FB_TASKS; do
    [ "$t" != radmanso_drawer_sort_table ] || die "весов ForceVLA для Drawer Pull авторы не выложили"
    "$MODEL_VENV/bin/huggingface-cli" download hanxuan2003/ForceBench-ForceVLA --revision "$CKPT_REV" \
      --include "checkpoints/$t/*" SHA256SUMS PROVENANCE.json --local-dir "$d" >/dev/null
    (cd "$d" && grep -E "[ *](\./)?checkpoints/$t/" SHA256SUMS > ".sums_$t" && sha256sum --quiet -c ".sums_$t")
    log "веса $t: $(du -sh "$d/checkpoints/$t" | cut -f1), $(wc -l < "$d/.sums_$t") файлов, SHA256 совпали"
  done
}

for s in "${STEPS[@]}"; do
  declare -F "step_$s" >/dev/null || die "неизвестный шаг: $s (есть: ${ALL_STEPS[*]})"
  CUR_STEP="$s"; t0=$SECONDS
  log "===== шаг $s"
  "step_$s"
  log "===== шаг $s: готово за $((SECONDS - t0)) с"
done
log "install_forcebench_uv: всё"
