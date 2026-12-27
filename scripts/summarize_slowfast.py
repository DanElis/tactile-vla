"""Сводка прогона scripts/run_univtac_slowfast.sh рядом с числами статей.
  python scripts/summarize_slowfast.py runs/<прогон> [ещё прогоны]   -> таблица + summary.md в папке первого прогона

У моделей разное время на попытку, поэтому успех считается ещё и при общих лимитах. Попытка кончается на первом
успехе, а о лимите модели не знают, поэтому «успел за 300 тактов» можно взять из прогона с лимитом 600.
"""
from collections import Counter
import json
import math
from pathlib import Path
import statistics
import sys

LIMITS = (300, 500, 600)  # тактов по 1/120 с: лимиты N0-VTLA, GuidedVTLA и TacForcing на insert_hole
NAMES = {"guided": "GuidedVTLA", "tacforcing": "TacForcing"}
TOUCH = {"live": "обновляется", "frozen": "замерло на начало чанка"}
# Успех в процентах из статей, со своими лимитами авторов
PAPER = {
    "guided": {"lift_bottle": 75, "pull_out_key": 99, "lift_can": 76, "put_bottle_in_shelf": 66, "insert_hole": 96,
               "insert_tube": 97, "insert_HDMI": 21, "grasp_classify": 74},
    "tacforcing": {"insert_hole": 69, "lift_can": 63},
}


def wilson(k, n, z=1.96):
    p, d = k / n, 1 + z * z / n
    mid, half = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, mid - half), min(1.0, mid + half)


def fisher(a, n, b, m):
    """Двусторонний точный критерий Фишера: a из n против b из m."""
    total, den = a + b, math.comb(n + m, a + b)
    prob = [math.comb(n, i) * math.comb(m, total - i) / den for i in range(max(0, total - m), min(n, total) + 1)]
    here = math.comb(n, a) * math.comb(m, b) / den
    return min(1.0, sum(p for p in prob if p <= here * (1 + 1e-9)))


def sign_test(x, y):
    """Парный критерий (Мак-Немар, точный): x сцен, где лучше первый, y — где второй."""
    n = x + y
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(x, y) + 1)) / 2 ** n)


def load(paths):
    runs = {}
    for path in paths:
        for file in sorted(path.glob("*/results.jsonl")):
            for line in file.read_text(encoding="utf-8").splitlines():
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:  # обрыв записи при падении
                    continue
                runs.setdefault((row["task"], row["model"], row["touch"]), {})[row["seed"]] = row
    return runs


def won(row, limit=None):
    return row["result"] == "success" and (limit is None or row["ticks"] <= limit)


def median(rows, key, digits=0):
    values = [r[key] for r in rows if r.get(key) is not None]
    return f"{statistics.median(values):.{digits}f}" if values else "—"


def report(runs):
    out = []
    for task in sorted({k[0] for k in runs}):
        mine = {k[1:]: v for k, v in runs.items() if k[0] == task}
        out += [f"## {task}", "",
                "| Модель | Касание | Успех | 95% интервал | В статье | " + " | ".join(f"за {t} тактов" for t in LIMITS)
                + " | Успех на такте | Досрочно | Чанк / правка, мс | Попытка, с | Не засчитано |",
                "|---" * (10 + len(LIMITS)) + "|"]
        errors = []
        for (model, touch), rows in sorted(mine.items()):
            good = [r for r in rows.values() if r["result"] in ("success", "failed")]
            bad = Counter(r["result"] for r in rows.values() if r["result"] not in ("success", "failed"))
            skipped = ", ".join(f"{k} ×{v}" for k, v in bad.items()) or "0"
            errors += [f"- {NAMES[model]}, {TOUCH[touch]}, ошибка ×{v}: `{k}`"
                       for k, v in Counter(r["error"] for r in rows.values() if r.get("error")).most_common(3)]
            if not good:
                out.append(f"| {NAMES[model]} | {TOUCH[touch]} | нет данных |" + " |" * (6 + len(LIMITS)) + f" {skipped} |")
                continue
            n, k = len(good), sum(won(r) for r in good)
            low, high = wilson(k, n)
            paper = PAPER[model].get(task) if touch == "live" else None
            limit = min(r["limit_ticks"] for r in good)
            cells = [f"{sum(won(r, t) for r in good)}/{n}" if t <= limit else "—" for t in LIMITS]
            out.append(f"| {NAMES[model]} | {TOUCH[touch]} | **{k}/{n} = {100 * k / n:.0f}%** | {100 * low:.0f}–{100 * high:.0f} | "
                       f"{paper if paper is not None else '—'} | " + " | ".join(cells)
                       + f" | {median([r for r in good if won(r)], 'ticks')} | {sum(bool(r.get('early_stop')) for r in good)} | {median(good, 'slow_ms')} / {median(good, 'fast_ms')} | "
                       f"{median(good, 'run_s')} | {skipped} |")
        out += [""] + (errors + [""] if errors else [])
        out += compare(mine)
    return out


def compare(mine):
    """Сравнения на одних и тех же сценах."""
    out = []

    def pair(title, a, b, limit=None):
        seeds = [s for s in a.keys() & b.keys() if all(x[s]["result"] in ("success", "failed") for x in (a, b))]
        if not seeds:
            return
        n = len(seeds)
        wa, wb = ({s for s in seeds if won(x[s], limit)} for x in (a, b))
        out.append(f"- {title}: {len(wa)}/{n} против {len(wb)}/{n}; только первый {len(wa - wb)}, только второй {len(wb - wa)}; "
                   f"p = {sign_test(len(wa - wb), len(wb - wa)):.3f} парный, {fisher(len(wa), n, len(wb), n):.3f} Фишер")

    for model in sorted({m for m, _ in mine}):
        if (model, "live") in mine and (model, "frozen") in mine:
            pair(f"{NAMES[model]}, касание обновляется против замершего", mine[model, "live"], mine[model, "frozen"])
    for touch in ("live", "frozen"):
        if ("guided", touch) in mine and ("tacforcing", touch) in mine:
            a, b = mine["guided", touch], mine["tacforcing", touch]
            limit = min(r["limit_ticks"] for x in (a, b) for r in x.values())
            pair(f"GuidedVTLA против TacForcing, касание {TOUCH[touch]}, общий лимит {limit} тактов", a, b, limit)
    for touch in ("live", "frozen"):
        rows = [r for r in mine.get(("guided", touch), {}).values() if r.get("fix_mrad") is not None]
        if rows:
            line = (f"- GuidedVTLA, касание {TOUCH[touch]}: быстрая ветка за одну правку сдвигает оставшиеся действия в среднем "
                    f"на {statistics.mean(r['fix_mrad'] for r in rows):.2f} мрад на сустав")
            if all(r.get("move_mrad") is not None for r in rows):
                line += (f" (самое большее {max(r['fix_max_mrad'] for r in rows):.2f}); сам чанк за одно действие двигает сустав "
                         f"на {statistics.mean(r['move_mrad'] for r in rows):.2f} мрад")
            if all(r.get("touch_level") for r in rows):
                line += (f"; сила касания для модели от {min(r['touch_level'][0] for r in rows):.2f} до "
                         f"{max(r['touch_level'][2] for r in rows):.2f}, медиана {statistics.median(r['touch_level'][1] for r in rows):.2f}"
                         " (выше 1 сервер обрезает)")
            out.append(line)
    for model in sorted({m for m, _ in mine}):
        rows = [r for t in ("live", "frozen") for r in mine.get((model, t), {}).values() if r.get("rest_gap_px") is not None]
        if rows:
            gap, typical = max(r["rest_gap_px"] for r in rows), median(rows, "rest_typical_px", 1)
            out.append(f"- {NAMES[model]}: без касания точки на геле стоят не дальше {gap:.1f} px от места в данных авторов"
                       + (f" (обычно {typical} px)" if typical != "—" else "")
                       + (". Это много: картинки касания отличаются от обучающих" if gap > 3 else ""))
    return out + ([""] if out else [])


def main():
    paths = [Path(p) for p in sys.argv[1:]]
    if not paths:
        sys.exit(__doc__)
    runs = load(paths)
    if not runs:
        sys.exit(f"[SF] нет results.jsonl в {', '.join(map(str, paths))}")
    lines = [f"# {paths[0].resolve().name}", ""] + report(runs) + [
        "Такт — 1/120 с. «Досрочно» — неудачи, остановленные правилом задачи (в insert_hole пробирка съехала в захвате больше "
        "чем на 4 см). «Не засчитано» — сцены без попытки модели: plan_failed (робот не вышел на старт), "
        "error (ошибка), crash (упал симулятор).", ""]
    text = "\n".join(lines)
    (paths[0] / "summary.md").write_text(text, encoding="utf-8", newline="\n")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
