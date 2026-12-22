#!/usr/bin/env python3
"""Сводная таблица по runs/*_exp_<условие>_n<N>/ -> stdout и runs/experiments.md. Только стандартная библиотека."""
import argparse, json, math, pathlib, re


def wilson(k, n, z=1.96):
    if not n:
        return 0.0, 1.0
    p, d = k / n, 1 + z * z / n
    c, h = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max(0.0, (c - h) / d), min(1.0, (c + h) / d)


def load(d):
    log = (d / "log.log").read_text(encoding="utf-8", errors="replace")
    eps = {int(s): (r == "success", int(a)) for s, r, a in
           re.findall(r"Seed (\d+) (success|failed) after.*?\n\s*steps:.*?actions:\s*(\d+)", log)}
    meta = {}
    if (d / "metadata.json").exists():
        try:
            meta = json.loads((d / "metadata.json").read_text(encoding="utf-8"))
        except ValueError:
            pass
    ad = d / "adapter.log"
    pre = len(re.findall("pre_move FAILED", ad.read_text(encoding="utf-8", errors="replace"))) if ad.exists() else 0
    return eps, meta, pre, len(re.findall("occurred exception", log))


ap = argparse.ArgumentParser()
ap.add_argument("runs", nargs="?", default="runs")
ap.add_argument("--n", default="20")
a = ap.parse_args()
root = pathlib.Path(a.runs)
res = {}
for d in sorted(root.glob(f"*_exp_*_n{a.n}")):  # имя начинается со времени: последний прогон условия побеждает
    if (d / "log.log").exists():
        r = load(d)
        if r[0]:
            res[re.search(r"_exp_(.+)_n[^_]+$", d.name)[1]] = (*r, d.name)
if not res:
    raise SystemExit(f"[N0VTLA] нет завершённых эпизодов в {root}/*_exp_*_n{a.n}")
base = res.get("base", ({},))[0]
out = ["| Условие | Успех | 95% интервал | Действий в успешных | Неудачи: выскользнула / прочее | Против base на общих seed | Сбои |",
       "|---|---|---|---|---|---|---|"]
for name, (eps, meta, pre, exc, _) in sorted(res.items(), key=lambda x: x[0] != "base"):
    ok = [s for s, (r, _) in eps.items() if r]
    bad = [s for s, (r, _) in eps.items() if not r]
    lo, hi = wilson(len(ok), len(eps))
    slip = sum(bool(meta.get(str(s), {}).get("early_stop")) for s in bad)
    acts = f"{sum(eps[s][1] for s in ok) / len(ok):.0f}" if ok else "–"
    common = [s for s in eps if s in base]
    cmp_ = "–"
    if name != "base" and common:
        up = sum(eps[s][0] and not base[s][0] for s in common)
        down = sum(base[s][0] and not eps[s][0] for s in common)
        cmp_ = f"+{up} / −{down} из {len(common)}"
    out.append(f"| {name} | {len(ok)}/{len(eps)} ({100 * len(ok) / len(eps):.0f}%) | {100 * lo:.0f}–{100 * hi:.0f}% | {acts} "
               f"| {slip} / {len(bad) - slip} | {cmp_} | pre_move {pre}, исключений {exc} |")
out += ["", "«+a / −b»: на стольких seed условие исправило неудачу base / сломало успех base.",
        "Прогоны: " + ", ".join(r[-1] for r in res.values())]
text = "\n".join(out) + "\n"
(root / f"experiments{a.n.lstrip('0123456789')}.md").write_text(text, encoding="utf-8")
print(text)
