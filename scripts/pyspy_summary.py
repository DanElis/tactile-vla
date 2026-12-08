"""Summarize a `py-spy record --format raw --threads --native` profile: where does each busy thread spend time?

    python scripts/pyspy_summary.py runs/smoke_pyspy_insert_hole.txt [top_n] [maps_file]

Raw format: one line per unique stack, "frame;frame;...;frame <count>", root first; with --threads the
first frame is "thread (tid): name". Prints per-thread sample counts, then for the busiest threads the
most frequent leaf-side stacks, which is where a hang/busy loop sits.

Kit loads its plugins with dlopen and py-spy prints their frames as bare addresses (0x7f...). Given a
copy of /proc/<pid>/maps taken while the process was alive, such addresses are resolved to
"lib.so!symbol+0xoff" with binutils (addr2line, then the nearest symbol from nm / nm -D).
"""
import bisect
import collections
import os
import re
import subprocess
import sys

path = sys.argv[1]
top_n = int(sys.argv[2]) if len(sys.argv) > 2 else 3
maps_file = sys.argv[3] if len(sys.argv) > 3 else ""

maps = []
if maps_file and os.path.exists(maps_file):
    for line in open(maps_file):
        parts = line.split()
        if len(parts) >= 6 and parts[5].startswith("/"):
            s, e = (int(x, 16) for x in parts[0].split("-"))
            maps.append((s, e, int(parts[2], 16), parts[5]))
    # base = start of the first mapping of each file (vaddr 0 for normal shared objects)
    base = {}
    for s, e, off, p in maps:
        if off == 0:
            base.setdefault(p, s)

_syms = {}


def _symbols(lib):
    if lib not in _syms:
        out = []
        for flags in (["-C", "--defined-only"], ["-D", "-C", "--defined-only"]):
            try:
                r = subprocess.run(["nm", *flags, lib], capture_output=True, text=True, timeout=120)
            except Exception:
                continue
            for ln in r.stdout.splitlines():
                m = re.match(r"([0-9a-fA-F]+) [TtWwiI] (.+)", ln)
                if m and int(m.group(1), 16):
                    out.append((int(m.group(1), 16), m.group(2)))
        out.sort()
        _syms[lib] = ([a for a, _ in out], [n for _, n in out])
    return _syms[lib]


_cache = {}


def resolve(frame):
    m = re.fullmatch(r"0x([0-9a-fA-F]+)", frame)
    if not m or not maps:
        return frame
    addr = int(m.group(1), 16)
    if addr in _cache:
        return _cache[addr]
    res = frame
    for s, e, off, p in maps:
        if s <= addr < e:
            rel = addr - base.get(p, s - off) - 1  # return address -> inside the call instruction
            name = os.path.basename(p)
            addrs, names = _symbols(p)
            i = bisect.bisect_right(addrs, rel) - 1
            if i >= 0:
                res = f"{name}!{names[i][:90]}+0x{rel - addrs[i]:x}"
            else:
                res = f"{name}+0x{rel:x}"
            break
    _cache[addr] = res
    return res


per_thread = collections.Counter()
stacks = collections.defaultdict(collections.Counter)
for line in open(path, encoding="utf-8", errors="replace"):
    line = line.rstrip("\n")
    if not line or " " not in line:
        continue
    stack, cnt = line.rsplit(" ", 1)
    try:
        cnt = int(cnt)
    except ValueError:
        continue
    frames = stack.split(";")
    thread = frames[0] if frames[0].startswith(("thread", "process")) else "?"
    if frames[0].startswith("process"):  # --subprocesses adds a process frame before the thread
        thread = frames[0] + " " + (frames[1] if len(frames) > 1 else "")
    per_thread[thread] += cnt
    leaf = [f.split(" (")[0][:110] for f in frames[-22:]]
    stacks[thread][tuple(reversed(leaf))] += cnt

total = sum(per_thread.values())
print(f"[N0VTLA] py-spy: {total} samples, {len(per_thread)} threads; maps: {len(maps)} file mappings")
for t, c in per_thread.most_common(6):
    print(f"[N0VTLA]   {c:7d}  {t[:100]}")
for t, _ in per_thread.most_common(top_n):
    print(f"[N0VTLA] --- {t[:100]}: top stacks (leaf first, one frame per line)")
    for s, c in stacks[t].most_common(3):
        print(f"[N0VTLA]   [{c} samples]")
        for f in s:
            print(f"[N0VTLA]       {resolve(f)[:200]}")
