"""Свежая libstdc++ (GCC 14, есть CXXABI_1.3.15) из conda-forge без conda и sudo. Нужна Isaac Sim 6 на Ubuntu 22.04.
  uv run --no-project --with zstandard python scripts/fetch_libstdcxx.py external/libstdcxx14
"""
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile
import urllib.request
import zipfile

import zstandard

BASE = "https://conda.anaconda.org/conda-forge/linux-64/"
NAME = "libstdcxx-14.3.0-"


def get(url):
    return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "curl/8"}), timeout=120).read()


def main():
    dest = Path(sys.argv[1])
    files = json.loads(get("https://api.anaconda.org/package/conda-forge/libstdcxx/files"))
    pkgs = [f for f in files if f["basename"].startswith("linux-64/" + NAME) and f["basename"].endswith(".conda")]
    pkg = max(pkgs, key=lambda f: f["attrs"]["build_number"])
    name = pkg["basename"].split("/")[1]
    blob = get(BASE + name)
    if hashlib.sha256(blob).hexdigest() != pkg["sha256"]:
        raise SystemExit(f"SHA256 не совпал: {name}")
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        inner = next(n for n in z.namelist() if n.startswith("pkg-"))
        data = zstandard.ZstdDecompressor().stream_reader(io.BytesIO(z.read(inner))).read()
    with tarfile.open(fileobj=io.BytesIO(data)) as tar:
        member = next(m for m in tar.getmembers() if m.isfile() and Path(m.name).name.startswith("libstdc++.so.6."))
        lib = tar.extractfile(member).read()
    if b"CXXABI_1.3.15" not in lib:
        raise SystemExit("в библиотеке нет CXXABI_1.3.15")
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "libstdc++.so.6").write_bytes(lib)
    print(f"[FB] {name} -> {dest / 'libstdc++.so.6'} ({len(lib)} байт)")


if __name__ == "__main__":
    main()
