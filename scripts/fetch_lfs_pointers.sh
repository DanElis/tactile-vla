#!/usr/bin/env bash
# Заменяет указатели git LFS в клоне GitHub-репозитория настоящими файлами.
#   bash scripts/fetch_lfs_pointers.sh <repo_dir> [подпапка ...]
# Зачем: в UniVTAC ассеты TacEx (USD робота с гелевыми подушками, меши, калибровки датчиков) лежат в LFS,
# но .gitattributes в репозитории нет — поэтому `git lfs pull` их не видит, а в клоне остаются
# 130-байтовые текстовые указатели. Isaac Sim тогда пишет "Could not open asset ...usd" и не находит
# /Robot/gelpad_left. Здесь указатели ищутся по содержимому и качаются curl-ом с
# media.githubusercontent.com (через прокси работает) с проверкой sha256.
# Повторный запуск безопасен: уже скачанные файлы не трогаются.
set -euo pipefail
REPO_DIR="${1:?путь к клону}"; shift || true
SUBDIRS=("$@"); [ ${#SUBDIRS[@]} -eq 0 ] && SUBDIRS=(.)
cd "$REPO_DIR"
url="$(git remote get-url origin)"
slug="$(echo "$url" | sed -E 's#^(https://github.com/|git@github.com:)##; s#\.git$##')"
rev="$(git rev-parse HEAD)"
echo "[N0VTLA] LFS: $slug @ ${rev:0:7}, папки: ${SUBDIRS[*]}"

mapfile -t ptrs < <(find "${SUBDIRS[@]}" -type f -size -300c -not -path '*/.git/*' -print0 \
  | xargs -0 grep -l -m1 '^version https://git-lfs.github.com/spec/v1' 2>/dev/null || true)
echo "[N0VTLA] указателей LFS: ${#ptrs[@]}"
[ ${#ptrs[@]} -eq 0 ] && exit 0

ok=0 fail=0 total=0
for p in "${ptrs[@]}"; do
  p="${p#./}"
  oid="$(awk '/^oid sha256:/{sub("oid sha256:","");print}' "$p")"
  size="$(awk '/^size /{print $2}' "$p")"
  tmp="$p.lfs-tmp"
  # путь в URL: пробелы и спецсимволы кодируем, слэши оставляем
  enc="$(python3 -c 'import sys,urllib.parse;print(urllib.parse.quote(sys.argv[1]))' "$p")"
  if curl -fsSL --retry 3 --retry-delay 3 --max-time 600 -o "$tmp" \
       "https://media.githubusercontent.com/media/$slug/$rev/$enc"; then
    got="$(sha256sum "$tmp" | cut -d' ' -f1)"
    if [ "$got" = "$oid" ]; then
      chmod --reference="$p" "$tmp" 2>/dev/null || true
      mv "$tmp" "$p"; ok=$((ok + 1)); total=$((total + size))
      continue
    fi
    echo "[N0VTLA]   sha256 не совпал: $p"
  else
    echo "[N0VTLA]   не скачался: $p"
  fi
  rm -f "$tmp"; fail=$((fail + 1))
done
echo "[N0VTLA] LFS: скачано $ok ($((total / 1048576)) МБ), ошибок $fail"
left="$(find "${SUBDIRS[@]}" -type f -size -300c -not -path '*/.git/*' -print0 \
  | xargs -0 grep -l -m1 '^version https://git-lfs.github.com/spec/v1' 2>/dev/null | wc -l || true)"
echo "[N0VTLA] осталось указателей: $left"
[ "$fail" -eq 0 ]
