#!/usr/bin/env bash
# Токенизатор PaliGemma (4 МБ) для сервера N0-VTLA -> external/N0-VTLA/models/big_vision/.
# Сам сервер качает его через gcsfs (gs://big_vision/...), а тот на нашей машине висит без ошибки
# (похоже, не использует http(s)_proxy). curl прокси из окружения использует.
# md5 — из заголовка x-goog-hash оригинала в gs://big_vision; зеркало на HF проверяется им же.
#   bash scripts/fetch_paligemma_tokenizer.sh
set -uo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
DST="${N0VTLA_DATA_HOME:-$REPO/external/N0-VTLA/models}/big_vision/paligemma_tokenizer.model"
MD5=1420adc9856720a559e8a87284b195e2
ok() { [ -f "$1" ] && [ "$(md5sum < "$1" | cut -d' ' -f1)" = "$MD5" ]; }
if ok "$DST"; then echo "[N0VTLA] токенизатор PaliGemma на месте"; exit 0; fi
mkdir -p "$(dirname "$DST")"
TMP="$DST.curl"
for url in \
  https://storage.googleapis.com/big_vision/paligemma_tokenizer.model \
  https://huggingface.co/leo009/paligemma-3b-mix-224/resolve/main/tokenizer.model \
  https://huggingface.co/mlx-community/paligemma-3b-mix-224-8bit/resolve/main/tokenizer.model; do
  echo "[N0VTLA] токенизатор PaliGemma: $url"
  curl -fsSL --connect-timeout 30 --max-time 300 --retry 2 -o "$TMP" "$url"; rc=$?
  if ok "$TMP"; then
    mv -f "$TMP" "$DST"; echo "[N0VTLA] ок, md5 совпал: $DST"; exit 0
  fi
  echo "[N0VTLA]   не вышло (curl rc=$rc, $(stat -c %s "$TMP" 2>/dev/null || echo 0) байт, md5 не совпал или файла нет)"
  rm -f "$TMP"
done
echo "[N0VTLA] ни один источник не сработал: скачайте файл на другой машине и положите в $DST"
exit 1
