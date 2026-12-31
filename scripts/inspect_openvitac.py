"""Read a snapshot of finished OpenViTac episodes while the collector is running."""
import argparse
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "vtla_touch"))
from vtla_touch.stage1.data import digest, probe, rgb_pair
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
    rgb = rgb_pair(r).numpy()
    before = np.vstack([r["initial_action"], r["actions"][:c]])
    after = r["actions"][c:]
    return status, dict(seed=seed, label=str(r["variant"]), rgb=rgb,
                        hist=h, timing=np.column_stack([age, mask]),
                        history=digest(h, age, mask), command=str(r["instruction"]),
                        before=before, after=after, approach=digest(before),
                        motion=digest(after), y=y.astype(float),
                        lift=f"{1000 * lift[0] / HZ:.0f}" if len(lift) else "—")


def rms(x):
    return float(np.sqrt(np.mean(x ** 2)))


def audit_inputs(rows):
    labels = [r["label"] for r in rows]
    print("Точные совпадения по числовым входам модели до закрытия")
    print(f"Уникальных текстов: {len({r['command'] for r in rows})}")
    for label in sorted(set(labels)):
        subset = [r for r in rows if r["label"] == label]
        print(f"  {label}: эпизодов {len(subset)}, уникальных будущих траекторий "
              f"{len({digest(r['y']) for r in subset})}")
    for name, getter in (
        ("Камера head", lambda r: r["rgb"][0]),
        ("Камера wrist", lambda r: r["rgb"][1]),
        ("Обе камеры", lambda r: r["rgb"]),
        ("Силы до закрытия", lambda r: r["hist"]),
        ("Возраст и маска", lambda r: r["timing"]),
        ("RGB + силы + время", lambda r: np.concatenate([r[k].ravel() for k in ("rgb", "hist", "timing")])),
    ):
        x = np.stack([getter(r) for r in rows])
        x[x == 0] = 0  # +/-0 are the same input
        groups = [digest(v) for v in x]
        by_group = defaultdict(set)
        for g, label in zip(groups, labels):
            by_group[g].add(label)
        shared = sum(len(v) > 1 for v in by_group.values())
        # Exclude every identical copy of the tested modality, even if other inputs vary.
        check = probe(x, labels, groups)
        result = ("недостаточно групп для проверки" if check is None else
                  f"точность {check['accuracy']:.1%}, частотный прогноз {check['majority']:.1%}")
        print(f"  {name}: уникальных {len(by_group)}, общих для классов {shared}, {result}")
        if len(set(labels)) > 1 and not shared and len(groups) > len(by_group):
            print("    В выборке метка однозначно связана с входом. Возможна утечка.")
    print("Группы — точные копии. Различия рендера не доказывают независимость сцен.")


def action_gap(title, a, b):
    if len(a) != len(b):
        print(f"{title}: разная длительность {len(a)} и {len(b)} тактов")
        return
    position = np.linalg.norm(a[:, :3] - b[:, :3], axis=1)
    # q and -q encode the same rotation.
    q, p = (v[:, 3:7] / np.linalg.norm(v[:, 3:7], axis=1, keepdims=True) for v in (a, b))
    chord = np.minimum(np.linalg.norm(q-p, axis=1), np.linalg.norm(q+p, axis=1))
    angle = np.degrees(4 * np.arcsin(np.clip(chord / 2, 0, 1)))
    grip = np.abs(a[:, 7] - b[:, 7])
    print(f"{title}, максимумы: позиция {position.max()*1000:.6g} мм, "
          f"ориентация {angle.max():.6g}°, gripper_qpos {grip.max():.6g}")


def compare(rows):
    if rows:
        audit_inputs(rows)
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
    print(f"Текст совпадает: {a['command'] == b['command']}. "
          f"Возраст и маска совпадают: {np.array_equal(a['timing'], b['timing'])}.")
    print(f"Силы до закрытия: макс. разница {np.abs(a['hist']-b['hist']).max():.6g} Н, "
          f"RMS {rms(a['hist'].astype(float)-b['hist']):.6g} Н")
    action_gap("Команды до закрытия", a["before"], b["before"])
    action_gap("Команды в окне прогноза", a["after"], b["after"])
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
