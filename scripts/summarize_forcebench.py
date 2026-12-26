"""Сводка прогона ForceBench рядом с числами статьи.
  python scripts/summarize_forcebench.py runs/<прогон>            -> таблица + summary.md в папке прогона
  python scripts/summarize_forcebench.py --pick 2 aggregate.json  -> seed-ы для видео
"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import sys

# Успехи ForceVLA из 200 (карточка весов HF, PROVENANCE.json). Drawer Pull: весов нет.
PAPER = {"weight_sort": ("Weight Sort", 71), "rattle_sort": ("CoM Sort", 91), "faucet_turn": ("Faucet Turn", 25),
         "faucet_force_turn": ("Faucet Direction", 28), "stove_turn_on": ("Stove Turn", 20),
         "stove_press_turn": ("Stove Press", 24), "nut_thread": ("Nut Thread", 52)}


def wilson(k, n, z=1.96):
    p, d = k / n, 1 + z * z / n
    mid, half = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, mid - half), min(1.0, mid + half)


def pick(records, count):
    done = [r for r in records if r["completed"]]
    groups = [[(r["seed"], kind) for r in done if r["success"] is flag] for flag, kind in ((True, "success"), (False, "fail"))]
    out = []
    while len(out) < count and any(groups):
        for g in groups:
            if g and len(out) < count:
                out.append(g.pop(0))
    return out


def failed_checks(report):
    return [k for k, v in report.items() if v is False and k != "success"]


def placements(records):
    """Сортировки: куда попала коробка каждого вида. Видно, выбирает ли модель по весу или кладёт всегда в одно место."""
    table = {}
    for r in records:
        rep = r.get("success_report") or {}
        if r["completed"] and "box_kind" in rep and "box_location" in rep:
            table.setdefault((rep["box_kind"], rep["destination"]), Counter())[rep["box_location"]] += 1
    return "; ".join(f"{kind} (надо в {dest}): " + ", ".join(f"{loc} ×{m}" for loc, m in c.most_common())
                     for (kind, dest), c in sorted(table.items()))


def conditions(run):
    """Чем прогон отличается от условий статьи (из env.txt); пусто, если ничем."""
    env = run / "env.txt"
    text = env.read_text(encoding="utf-8") if env.exists() else ""
    pairs = dict(w.split("=", 1) for w in text.split() if "=" in w)
    out = []
    if pairs.get("FIRST", "300") != "300":
        out.append(f"seed с {pairs['FIRST']}" + (" (обучающие сцены: 0-199)" if int(pairs["FIRST"]) < 200 else ""))
    if pairs.get("FORCE", "real") != "real":
        out.append("вместо датчика силы постоянное среднее из обучения")
    return out


def summarize(run):
    lines = ["| Задача | Успех | 95% интервал | В статье | Не завершились | Ответ модели, с |", "|---|---|---|---|---|---|"]
    notes = []
    for path in sorted(run.glob("*/aggregate.json"), key=lambda p: list(PAPER).index(p.parent.name) if p.parent.name in PAPER else 99):
        d = json.loads(path.read_text(encoding="utf-8"))
        name, ref = PAPER.get(d["task"], (d["task"], None))
        k, n, asked = d["successful_rollouts"], d["completed_rollouts"], d["requested_rollouts"]
        paper = f"{ref / 2:.1f}%" if ref is not None else "нет"
        if not n:
            lines.append(f"| {name} | нет данных | | {paper} | {asked} | |")
            continue
        lo, hi = wilson(k, n)
        latency = d.get("mean_inference_latency_s")
        lines.append(f"| {name} | {k}/{n} = {100 * k / n:.0f}% | {100 * lo:.0f}–{100 * hi:.0f}% | {paper} | {asked - n} | {latency:.2f} |"
                     if latency is not None else f"| {name} | {k}/{n} = {100 * k / n:.0f}% | {100 * lo:.0f}–{100 * hi:.0f}% | {paper} | {asked - n} | |")
        fails = Counter(c for r in d["records"] if r["completed"] and not r["success"] for c in failed_checks(r.get("success_report", {})))
        if fails:
            notes.append(f"- {name}, что не выполнено в неудачных попытках: " + ", ".join(f"{c} ×{m}" for c, m in fails.most_common(8)))
        where = placements(d["records"])
        if where:
            notes.append(f"- {name}, куда попала коробка: {where}")
    differs = conditions(run)
    head = ["**Условия не как в статье:** " + "; ".join(differs) + ".", ""] if differs else []
    return "\n".join(["# ForceVLA на ForceBench", "", *head, *lines, "", *notes, ""])


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--pick", type=int)
    args = parser.parse_args()
    if args.pick is not None:
        for seed, kind in pick(json.loads(args.path.read_text(encoding="utf-8"))["records"], args.pick):
            print(seed, kind)
        return
    text = summarize(args.path)
    (args.path / "summary.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
