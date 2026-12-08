"""Summarize a `py-spy record --format raw --threads --native` profile: where does each busy thread spend time?

    python scripts/pyspy_summary.py runs/smoke_pyspy_insert_hole.txt [top_n]

Raw format: one line per unique stack, "frame;frame;...;frame <count>", root first; with --threads the
first frame is "thread (0x...)". Prints per-thread sample counts, then for the busiest threads the most
frequent leaf-side stacks (last frames), which is where a hang/busy loop sits.
"""
import collections
import sys

path = sys.argv[1]
top_n = int(sys.argv[2]) if len(sys.argv) > 2 else 3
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
    # leaf-side: last 14 frames, shortened
    leaf = [f.split(" (")[0][:110] for f in frames[-14:]]
    stacks[thread][" <- ".join(reversed(leaf))] += cnt

total = sum(per_thread.values())
print(f"[N0VTLA] py-spy: {total} samples, {len(per_thread)} threads; busiest:")
for t, c in per_thread.most_common(8):
    print(f"[N0VTLA]   {c:7d}  {t[:100]}")
for t, _ in per_thread.most_common(top_n):
    print(f"[N0VTLA] --- {t[:100]}: top stacks (leaf first)")
    for s, c in stacks[t].most_common(4):
        print(f"[N0VTLA]   [{c}] {s[:1500]}")
