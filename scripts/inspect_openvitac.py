"""Read a snapshot of finished OpenViTac episodes while the collector is running."""
import argparse
from collections import Counter
from itertools import combinations
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "vtla_touch"))
from vtla_touch.stage1.data import digest, rgb_pair
from vtla_touch.stage1.protocol import HZ, STRIDE, TASKS, attempts, validate, window


def read_episode(path, task, seed):
    with np.load(path, allow_pickle=False) as archive:
        r = dict(archive)
    status = validate(r, task, seed)
    if status != "ok":
        return status, None
    h, age, mask, y = window(r)
    c = int(np.flatnonzero(r["phase"] == "CloseTo")[0])
    lift = np.flatnonzero(r["ee_z"][c:] - r["ee_z"][c] >= 0.001)
    return status, dict(seed=seed, label=str(r["variant"]), rgb=rgb_pair(r).numpy(),
                        history=digest(h, age, mask), command=str(r["instruction"]),
                        approach=digest(r["initial_action"], r["actions"][:c]),
                        motion=digest(r["actions"][c:]), y=y.astype(float),
                        lift=f"{1000 * lift[0] / HZ:.0f}" if len(lift) else "—")


def rms(x):
    return float(np.sqrt(np.mean(x ** 2)))


def compare(rows):
    same, different = [], []
    for a, b in combinations(rows, 2):
        diff = a["y"] - b["y"]
        if a["label"] == b["label"]:
            same.append(rms(diff))
            continue
        rgb = float(np.abs(a["rgb"] - b["rgb"]).mean() * 255)
        history = a["history"] == b["history"] and a["command"] == b["command"]
        motion = a["approach"] == b["approach"] and a["motion"] == b["motion"]
        different.append((a, b, rgb, history, motion, rms(diff)))
    if not different:
        print("Пока нет двух разных вариантов с подтверждённым контактом.")
        return
    exact = [p for p in different if p[2] == 0 and p[3] and p[4]]
    print(f"Межклассовых пар: {len(different)}. Совпадают все входы и команды эксперта: {len(exact)}.")
    print(f"Из совпадающих пар имеют разные траектории: {sum(p[5] > 0 for p in exact)}.")
    print("Медиана RMS разности сил по 60×6 значениям, Н")
    print("  внутри класса:", f"{np.median(same):.6g}" if same else "нет повторов")
    print(f"  между классами: {np.median([p[5] for p in different]):.6g}")
    # Choose the example without looking at the future force difference.
    a, b, rgb, history, motion, gap = min(different, key=lambda p: (not p[4], not p[3], p[2]))
    print(f"Пример A = {a['seed']:03} ({a['label']}), B = {b['seed']:03} ({b['label']})")
    print(f"RGB двух камер после resize, MAE в шкале 0–255: {rgb:.6g}")
    print(f"История и текст совпадают: {history}. Движения эксперта совпадают: {motion}.")
    print(f"Начало подъёма A/B, мс: {a['lift']}/{b['lift']}. RMS разности: {gap:.6g} Н")
    print("Конец окна, мс | средняя сумма Fz, Н        | RMS разности 6 каналов, Н")
    print("               |       A             B       |")
    for i, (x, y) in enumerate(zip(np.split(a["y"], 10), np.split(b["y"], 10)), 1):
        ms = round(1000 * i * len(x) * STRIDE / HZ)
        print(f"{ms:>14} | {x[:, [2, 5]].sum(1).mean():11.5f}   "
              f"{y[:, [2, 5]].sum(1).mean():11.5f}    | {rms(x-y):.6g}")
    if not exact:
        print("Точного совпадения нет. Показанная пара не изолирует скрытое свойство.")
    print("Ненулевая разница может быть численной. Пары с общими эпизодами зависимы.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", nargs="?", choices=list(TASKS), default="weight_classification")
    task = parser.parse_args().task
    torch.set_num_threads(1)
    root = ROOT / "external/stage1/episodes"
    files = {int(p.stem): p for p in root.glob("[0-9][0-9][0-9].npz")}
    print(f"Готово {len(files)}/500. Проверяю {task}…", flush=True)
    counts, rows = Counter(), []
    for name, seed in attempts():
        if name != task or seed not in files:
            continue
        status, row = read_episode(files[seed], task, seed)
        counts[status] += 1
        if row is not None:
            rows.append(row)
    print(f"Статусы: {dict(counts)}. Для сравнения с контактом: {dict(Counter(r['label'] for r in rows))}")
    compare(rows)


if __name__ == "__main__":
    main()
