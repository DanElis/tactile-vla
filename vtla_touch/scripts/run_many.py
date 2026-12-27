"""Запустить несколько обучений параллельно. Обычно вызывается из ../scripts/run_vtla_touch.sh.

python scripts/run_many.py smoke --out DIR   # 2 seed x {K = 6, K = 1} на крошечных данных: проверка, что всё работает
python scripts/run_many.py tau   --out DIR   # tau = 1, 2, 4, 8 на отдельном seed 100, только валидация
python scripts/run_many.py final --out DIR   # 5 seed x {K = 6, K = 1}, tau из DIR/tau.json

Готовые запуски (есть train.json) пропускаются."""
import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MINI = ["train.epochs=2", "dataset.train_objects=20", "dataset.val_objects=5", "dataset.val_episodes=4",
        "dataset.test_objects=15", "dataset.test_episodes=6"]


def jobs(what, out):
    if what == "smoke":
        return [(f"smoke/K{k}_s{s}", s, [f"dims.K={k}", *MINI]) for k in (6, 1) for s in range(2)]
    if what == "tau":
        # 1_long — вдвое дольше: видно, хватает ли эпох; в выборе tau не участвует
        return [(f"tau/{t}", 100, [f"loss.tau={t}"]) for t in (1, 2, 4, 8)] + [("tau/1_long", 100, ["train.epochs=60"])]
    tau = json.loads((out / "tau.json").read_text(encoding="utf-8"))["tau"]
    return [(f"stage1/K{k}_s{s}", s, [f"dims.K={k}", f"loss.tau={tau}"]) for k in (6, 1) for s in range(5)]


def run(job, root, threads):
    name, seed, sets = job
    out = root / name
    if (out / "train.json").exists():
        print(f"[VTLA_TOUCH] {name}: уже готово", flush=True)
        return 0
    out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONIOENCODING="utf-8", OMP_NUM_THREADS=str(threads))
    t = time.time()
    with open(out / "train.log", "w", encoding="utf-8") as f:
        code = subprocess.run([sys.executable, str(ROOT / "scripts/train.py"), "--seed", str(seed), "--out", str(out),
                               "--threads", str(threads), "--set", *sets],
                              stdout=f, stderr=subprocess.STDOUT, env=env).returncode
    lines = (out / "train.log").read_text(encoding="utf-8", errors="replace").strip().splitlines()
    print(f"[VTLA_TOUCH] {name}: {'готово' if code == 0 else f'ОШИБКА {code}'} за {time.time() - t:.0f} с", flush=True)
    for line in lines[-1 if code == 0 else -25:]:
        print("   ", line, flush=True)
    return code


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=["smoke", "tau", "final"])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=5, help="сколько обучений одновременно")
    p.add_argument("--threads", type=int, default=2, help="потоков процессора на обучение")
    a = p.parse_args()
    todo = jobs(a.what, a.out)
    print(f"[VTLA_TOUCH] {a.what}: {len(todo)} обучений, одновременно {a.workers}", flush=True)
    with ThreadPoolExecutor(a.workers) as ex:
        codes = list(ex.map(lambda j: run(j, a.out, a.threads), todo))
    sys.exit(1 if any(codes) else 0)
