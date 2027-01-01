"""Single-task H–L ablations on the original paired OpenViTac folds."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from .. import compare
from ..data import load
from ..model import Forecaster
from ..protocol import HORIZON, SEEDS, TASKS, require
from ..run import BATCH, EPOCHS, LR, inputs, write_json
from . import fg, properties, solo

PLANS = dict(H="time", I="evolving", J="annealed", K="time+annealed", L="balance")
WARMUP = 30
END_TEMP = .001
BALANCE = 1 / (6 * HORIZON)


def target_stats(plan, y, offset, scale):
    require(plan in PLANS, "unknown H–L plan")
    if plan in ("H", "K"):
        return y.mean(0), y.std(0, correction=0).clamp_min(1e-4)
    return offset, scale


def assignment(plan, distance, epoch):
    """Stop-gradient assignments from whole-trajectory mean squared errors."""
    require(1 <= epoch <= WARMUP, "invalid WTA epoch")
    distance = distance.detach()
    if plan == "I":
        k = distance.size(1)
        winners = k - (epoch - 1) * k // WARMUP
        order = distance.argsort(dim=1, stable=True).argsort(dim=1)
        return (order < winners).to(distance.dtype) / winners
    require(plan in ("J", "K"), "unknown WTA plan")
    temperature = END_TEMP ** ((epoch - 1) / (WARMUP - 1))
    return (-distance / temperature).softmax(1)


def balance(logp):
    """Soft lower bound of two effective components on batch-average priors."""
    p = logp.exp().mean(0)
    entropy = -(p * p.clamp_min(1e-30).log()).sum()
    return (math.log(2) - entropy).relu()


def objective(plan, epoch, target, params):
    logp, mu, _ = params
    if plan in ("I", "J", "K") and epoch <= WARMUP:
        distance = (target[:, None] - mu).square().mean((2, 3))
        return (assignment(plan, distance, epoch) * distance).sum(1).mean()
    nll = fg.objective(target, params, 1.)
    return nll + BALANCE * balance(logp) if plan == "L" else nll


class ForScoring:
    """Map predictions to solo z units so compare.predict uses the original Energy scale."""
    point = False
    rank = 0

    def __init__(self, model, offset, scale, center, spread):
        self.model = model
        self.shift = (center.double() - offset) / scale
        self.ratio = spread.double() / scale

    def __call__(self, **features):
        logp, mu, sd = self.model(**features)
        return logp, mu.double() * self.ratio + self.shift, sd.double() * self.ratio


def train_mixture(train, offset, scale, method, seed, plan, center, spread):
    torch.manual_seed(seed)
    model = Forecaster(**compare.HEADS[method]).to(offset.device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR)
    generator = torch.Generator(device=offset.device).manual_seed(seed)
    features = inputs(train, offset, scale)
    target = (train["y"] - center) / spread
    trace = []
    for epoch in range(1, EPOCHS + 1):
        order = torch.randperm(len(target), generator=generator, device=offset.device)
        for idx in order.split(BATCH):
            params = model(**{name: v[idx] for name, v in features.items()})
            loss = objective(plan, epoch, target[idx], params)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
        if epoch in (1, 5, 15, 30, 31, 45, 60):
            with torch.no_grad():
                params = model(**features)
                weights = params[0].exp()
                closest = (target[:, None] - params[1]).square().mean((2, 3)).argmin(1)
                usage = torch.nn.functional.one_hot(closest, model.k).float().mean(0)
                trace.append(dict(epoch=epoch, nearest_share=usage.tolist(),
                                  train_nll_z=fg.objective(target, params, 1.).item(),
                                  top=weights.amax(1).mean().item(),
                                  active=(weights > .05).float().sum(1).mean().item()))
    return model.eval(), trace


def run_one(folder, method, seed, fold, selected, batch, plan):
    prefix = folder / f"fold{fold}-seed{seed}-{method}"
    checkpoint, archive, result = [prefix.with_suffix(s) for s in (".pt", ".npz", ".json")]
    if all(p.is_file() for p in (checkpoint, archive, result)):
        return json.loads(result.read_text()), True
    train, test, offset, scale, threshold, center, spread = batch
    if checkpoint.exists():
        saved = torch.load(checkpoint, weights_only=True, map_location=offset.device)
        model = Forecaster(**compare.HEADS[method]).to(offset.device)
        model.load_state_dict(saved["model"])
        model.eval()
        trace = saved["trace"]
    else:
        model, trace = train_mixture(train, offset, scale, method, seed, plan, center, spread)
        tmp = prefix.with_suffix(".tmp")
        torch.save(dict(model=model.state_dict(), trace=trace, offset=offset, scale=scale,
                        threshold=threshold, method=method, seed=seed, fold=fold,
                        task=selected[0]["task"], plan=plan, center=center, spread=spread), tmp)
        tmp.replace(checkpoint)
    model = ForScoring(model, offset, scale, center, spread)
    arrays, values = compare.predict(model, test, offset, scale, threshold, seed)
    tmp = prefix.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, files=[r["file"] for r in selected], scene=[r["scene"] for r in selected],
                        task=[r["task"] for r in selected], **arrays, **values)
    tmp.replace(archive)
    stats = dict(count=len(selected), metrics={k: float(v.mean()) for k, v in values.items()},
                 trace=trace)
    write_json(result, stats)
    return stats, False


def experiment(raw, ae, prior, out, store):
    require(torch.cuda.is_available(), "CUDA required on training server")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    store.mkdir(exist_ok=True, parents=True)
    original = json.loads((prior / "design.json").read_text())
    baseline = json.loads((prior / "summary.json").read_text())
    dataset, audit = load(raw, out, paired=True)
    rows, records = properties.check_data(raw, audit, json.loads((ae / "design.json").read_text()))
    config = compare.design(dataset, rows)
    for src in (Path(solo.__file__), Path(properties.__file__)):
        config["sources"][src.name] = hashlib.sha256(src.read_bytes()).hexdigest()
    for key in ("dataset", "episodes", "sources", "epochs", "batch", "lr", "tau", "seeds", "folds"):
        require(config[key] == original[key], f"solo mismatch: {key}")
    require(original["heads"] == {m: compare.HEADS[m] for m in solo.METHODS}, "wrong solo heads")
    config.update(training="single task", plans=PLANS, warmup=WARMUP,
                  end_temperature=END_TEMP, balance_weight=BALANCE, evaluation_tau=1,
                  heads={m: original["heads"][m] for m in properties.METHODS},
                  parameters={m: original["parameters"][m] for m in properties.METHODS},
                  primary="each plan vs same solo head at tau=1",
                  baseline_sha256=hashlib.sha256((prior / "summary.json").read_bytes()).hexdigest())
    for src in (Path(fg.__file__), Path(__file__)):
        config["sources"][src.name] = hashlib.sha256(src.read_bytes()).hexdigest()
    manifest = store / "design.json"
    if manifest.exists():
        require(json.loads(manifest.read_text()) == config, "H–L design changed")
    else:
        require(all(p.name == "design.tmp" for p in store.iterdir()), "missing H–L design")
        write_json(manifest, config)
    write_json(out / "design.json", config)
    total = len(PLANS) * len(TASKS) * len(solo.FOLDS) * len(SEEDS) * len(properties.METHODS)
    done = fresh = 0
    start = monotonic()
    reports = {}
    for plan in PLANS:
        runs = {}
        for task in TASKS:
            folder = store / plan / task
            folder.mkdir(exist_ok=True, parents=True)
            for fold in solo.FOLDS:
                selected, train, test, offset, scale, threshold = solo.split_task(task, dataset[task], rows, fold)
                center, spread = target_stats(plan, train['y'], offset, scale)
                batch = ({k: v.cuda() for k, v in train.items()}, {k: v.cuda() for k, v in test.items()},
                         offset.cuda(), scale.cuda(), threshold.cuda(), center.cuda(), spread.cuda())
                for seed in SEEDS:
                    for method in properties.METHODS:
                        stats, cached = run_one(folder, method, seed, fold, selected, batch, plan)
                        runs.setdefault((fold, seed, method), {})[task] = stats
                        done += 1
                        fresh += int(not cached)
                        eta = (monotonic() - start) * (total - done) / fresh / 60 if fresh else None
                        write_json(out / "progress.json", dict(completed=done, total=total, plan=plan,
                                   task=task, fold=fold, seed=seed, method=method, eta_minutes=eta))
                        timing = "cached" if cached else f"ETA={eta:.1f}min"
                        print(f"[VTLA] {done}/{total} {plan} {task} fold={fold} seed={seed} {method} {timing}")
        physical = solo.component_report(store / plan, rows, records, audit)
        reports[plan] = fg.summarize(runs, baseline, physical)
        write_json(out / f"{plan}.json", reports[plan])
        (out / f"{plan}-properties.txt").write_text(properties.table(physical), encoding="utf-8")
        (out / "partial.txt").write_text(fg.table(reports, baseline).replace("tau1", "solo"), encoding="utf-8")
    write_json(out / "summary.json", reports)
    result = fg.table(reports, baseline).replace("tau1", "solo")
    (out / "summary.txt").write_text(result, encoding="utf-8")
    print(result)
    print("[VTLA] Stage 1 H–L complete. Stop for review.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("raw", "ae", "prior", "out", "store"):
        parser.add_argument(key, type=Path)
    experiment(**vars(parser.parse_args()))
