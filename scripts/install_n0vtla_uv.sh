#!/usr/bin/env bash
# Установка модели N0-VTLA через uv (вместо conda env `vtla` из N0-VTLA/docs/INSTALL.md).
#   bash scripts/install_n0vtla_uv.sh 2>&1 | tee runs/install_n0vtla.log
# Шаги (можно по отдельности, повтор безопасен): venv deps patch dinov2 tokenizer ckpt check
#   venv   — external/venvs/vtla, Python 3.11
#   deps   — requirements.txt (torch 2.7.1, jax 0.5.3, lerobot из git, ...) + n0vtla editable --no-deps
#   patch  — копия n0vtla/models_pytorch/transformers_replace/* поверх transformers в venv
#   dinov2 — кэш facebook/dinov2-base в external/N0-VTLA/models/huggingface (сервер работает офлайн)
#   ckpt   — NeoteAI/n0_VTLA_insert_hole -> external/N0-VTLA/checkpoints/n0_VTLA_insert_hole (~8 ГБ)
#   check  — scripts/gate_c_check.py (регрессионный тест сборки модели)
# Не зависит от установки UniVTAC — можно гонять параллельно в соседнем окне tmux.
set -Eeuo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
N="$REPO/external/N0-VTLA"
VENV="$REPO/external/venvs/vtla"
PY="$VENV/bin/python"
ALL_STEPS=(venv deps patch dinov2 tokenizer ckpt check)
STEPS=("$@"); [ ${#STEPS[@]} -eq 0 ] && STEPS=("${ALL_STEPS[@]}")
CUR_STEP=""
log() { echo "[N0VTLA] $*"; }
die() { echo "[N0VTLA] ERROR: $*" >&2; exit 1; }
trap '[ "$BASHPID" = "$$" ] && echo "[N0VTLA] FAILED in step: ${CUR_STEP:-?} (line $LINENO). Пришлите хвост лога."' ERR

[ -d "$N/.git" ] || die "нет $N — сначала bash scripts/setup_server.sh"
export PATH="$HOME/.local/bin:$PATH"
command -v uv >/dev/null || die "нет uv — его ставит scripts/rtx_smoke.sh"
# корпоративный прокси: медленные крупные файлы и редкие обрывы соединения -> больше таймауты и повторы
export UV_HTTP_TIMEOUT="${UV_HTTP_TIMEOUT:-300}" UV_HTTP_CONNECT_TIMEOUT="${UV_HTTP_CONNECT_TIMEOUT:-60}" UV_HTTP_RETRIES="${UV_HTTP_RETRIES:-10}"
cd "$N"
export N0VTLA_DATA_HOME="$N/models"
export HF_HOME="$N0VTLA_DATA_HOME/huggingface"

step_venv() {
  [ -x "$PY" ] || uv venv --python 3.11 "$VENV"
  log "python: $("$PY" --version)  N0-VTLA $(git -C "$N" rev-parse --short HEAD)"
}

step_deps() {
  local t0=$SECONDS
  uv pip install --python "$PY" -r requirements.txt
  uv pip install --python "$PY" -e . --no-deps
  log "deps за $((SECONDS - t0)) с"
  "$PY" - <<'PY' 2>&1 | sed 's/^/[N0VTLA]   /'
import torch, transformers, numpy
print("torch", torch.__version__, "cuda", torch.version.cuda, "available", torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
print("transformers", transformers.__version__, "numpy", numpy.__version__)
try:
    import jax
    print("jax", jax.__version__, jax.devices())
except Exception as e:
    print("jax: FAIL", type(e).__name__, e)
PY
}

step_patch() {
  local tdir; tdir="$("$PY" -c 'import transformers, os; print(os.path.dirname(transformers.__file__))')"
  cp -r n0vtla/models_pytorch/transformers_replace/* "$tdir/"
  log "transformers_replace -> $tdir ($(find n0vtla/models_pytorch/transformers_replace -type f | wc -l) файлов)"
}

step_dinov2() {
  HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0 "$PY" - <<'PY' 2>&1 | sed 's/^/[N0VTLA]   /'
from transformers import AutoModel
m = AutoModel.from_pretrained("facebook/dinov2-base")
print("dinov2-base ok, params:", sum(p.numel() for p in m.parameters()))
PY
  log "HF_HOME=$HF_HOME"
}

step_tokenizer() { bash "$REPO/scripts/fetch_paligemma_tokenizer.sh"; }

step_ckpt() {
  local d="$N/checkpoints/n0_VTLA_insert_hole"
  HF_HUB_OFFLINE=0 "$VENV/bin/hf" download NeoteAI/n0_VTLA_insert_hole --local-dir "$d"
  log "чекпойнт: $(du -sh "$d" | cut -f1) в $d"
  ls -la "$d" | sed 's/^/[N0VTLA]   /'
}

step_check() {
  PYTHONPATH="$N" "$PY" scripts/gate_c_check.py 2>&1 | tail -40
}

for s in "${STEPS[@]}"; do
  declare -F "step_$s" >/dev/null || die "неизвестный шаг: $s (есть: ${ALL_STEPS[*]})"
  CUR_STEP="$s"
  t0=$SECONDS
  log "===== шаг $s"
  "step_$s"
  log "===== шаг $s: готово за $((SECONDS - t0)) с"
done
log "install_n0vtla_uv: всё"
