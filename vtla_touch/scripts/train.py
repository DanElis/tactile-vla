"""Обучить одну медленную ветку.
python scripts/train.py --seed 0 --out results/tmp --set dims.K=1 loss.tau=2"""
import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vtla_touch import config, trainer  # noqa: E402

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=config.DEFAULT)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--set", nargs="*", default=[])
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    trainer.train(config.load(a.config, a.set), a.seed, a.out, a.device,
                  log=lambda m: print(f"[{Path(a.out).name}] {m}", flush=True))
