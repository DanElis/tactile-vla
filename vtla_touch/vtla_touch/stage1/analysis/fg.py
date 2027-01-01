"""Fixed and annealed likelihood temperatures on the archived single-task folds."""
import argparse
import hashlib
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from ...losses import loss_touch
from .. import compare
from ..data import load
from ..model import Forecaster
from ..protocol import HORIZON, SEEDS, TASKS, require
from ..run import BATCH, EPOCHS, LR, inputs, write_json
from . import properties, solo


def schedule(kind, start):
    require(kind in ("F", "G") and start >= 1, "invalid temperature schedule")
    if kind == "F":
        return [float(start)] * EPOCHS
    return np.geomspace(start, 1., 45).tolist() + [1.] * (EPOCHS - 45)


PLANS = {f"{kind}{start}": schedule(kind, start)
         for start in (6, 60, 360) for kind in ("F", "G")}


def objective(target, params, tau):
    valid = torch.ones_like(target[..., 0], dtype=torch.bool)
    return loss_touch(target, valid, *params, tau=tau) / (6 * HORIZON)


def train_mixture(train, offset, scale, method, seed, temperatures):
    # Match the original fit() initialization, shuffling and update count exactly.
    torch.manual_seed(seed)
    model = Forecaster(**compare.HEADS[method]).to(offset.device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR)
    generator = torch.Generator(device=offset.device).manual_seed(seed)
    features = inputs(train, offset, scale)
    target = (train["y"] - offset) / scale
    trace = []
    for epoch, tau in enumerate(temperatures, 1):
        order = torch.randperm(len(target), generator=generator, device=offset.device)
        for idx in order.split(BATCH):
            params = model(**{name: v[idx] for name, v in features.items()})
            loss = objective(target[idx], params, tau)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
        if epoch in (1, 5, 15, 30, 45, 60):
            with torch.no_grad():
                params = model(**features)
                weights = params[0].exp()
                trace.append(dict(epoch=epoch, tau=tau, train_nll_z=objective(target, params, 1.).item(),
                                  top=weights.amax(1).mean().item(),
                                  active=(weights > .05).float().sum(1).mean().item()))
    return model.eval(), trace


def run_one(folder, method, seed, fold, selected, batch, temperatures):
    prefix = folder / f"fold{fold}-seed{seed}-{method}"
    checkpoint, archive, result = [prefix.with_suffix(s) for s in (".pt", ".npz", ".json")]
    if all(p.is_file() for p in (checkpoint, archive, result)):
        return json.loads(result.read_text()), True
    train, test, offset, scale, threshold = batch
    if checkpoint.exists():
        saved = torch.load(checkpoint, weights_only=True, map_location=offset.device)
        model = Forecaster(**compare.HEADS[method]).to(offset.device)
        model.load_state_dict(saved["model"])
        model.eval()
        trace = saved["trace"]
    else:
        model, trace = train_mixture(train, offset, scale, method, seed, temperatures)
        tmp = prefix.with_suffix(".tmp")
        torch.save(dict(model=model.state_dict(), trace=trace, offset=offset, scale=scale,
                        threshold=threshold, method=method, seed=seed, fold=fold,
                        task=selected[0]["task"], temperatures=temperatures), tmp)
        tmp.replace(checkpoint)
    # The original scorer always uses the untempered joint likelihood.
    arrays, values = compare.predict(model, test, offset, scale, threshold, seed)
    tmp = prefix.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, files=[r["file"] for r in selected], scene=[r["scene"] for r in selected],
                        task=[r["task"] for r in selected], **arrays, **values)
    tmp.replace(archive)
    stats = dict(count=len(selected), metrics={k: float(v.mean()) for k, v in values.items()},
                 trace=trace)
    write_json(result, stats)
    return stats, False


def summarize(runs, baseline, physical):
    report = {}
    for method in properties.METHODS:
        seeds = [compare.pooled([runs[f, s, method] for f in solo.FOLDS]) for s in SEEDS]
        tasks = {t: compare.average([r["tasks"][t] for r in seeds]) for t in TASKS}
        comparisons = {}
        for ref in (method, "B"):
            pairs = list(zip(seeds, baseline["per_seed"][ref], strict=True))
            comparisons[ref] = dict(
                macro=compare.paired_interval([a["macro"]["nll"] - b["macro"]["nll"] for a, b in pairs]),
                tasks={t: compare.paired_interval([a["tasks"][t]["nll"] - b["tasks"][t]["nll"]
                                                  for a, b in pairs]) for t in TASKS})
        versus_b = comparisons["B"]
        passed = {t: versus_b["tasks"][t]["delta"] < 0 and
                  .85 <= tasks[t]["coverage90"] <= .95 for t in TASKS}
        ok = all(passed.values()) and versus_b["macro"]["ci95"][1] < 0
        report[method] = dict(tasks=tasks, macro=compare.average([r["macro"] for r in seeds]),
                              comparisons=comparisons, per_seed=seeds, passed=passed,
                              verdict_vs_B="PASS" if ok else "FAIL",
                              properties={t: physical[t][method] for t in TASKS})
    return report


def table(reports, baseline):
    lines = ["task K plan NLL delta_vs_tau1 Energy Cov90 Width90_N ActiveK TopProb Post% ActiveBoth%"]
    for task in TASKS:
        for method in properties.METHODS:
            k = compare.HEADS[method]["k"]
            base = baseline["tasks"][task][method]
            entries = [("tau1", base, baseline["properties"][task][method])]
            entries.extend((name, r[method]["tasks"][task], r[method]["properties"][task])
                           for name, r in reports.items())
            for name, metrics, prop in entries:
                numbers = [metrics["nll"], metrics["nll"] - base["nll"], metrics["energy"],
                           metrics["coverage90"], metrics["width90"], metrics["components"],
                           metrics["top_probability"], 100 * prop["mean"]["post"],
                           100 * prop["mean"]["fixed_active"]]
                lines.append(f"{task} {k} {name} " + " ".join(f"{n:.5g}" for n in numbers))
    for name, report in reports.items():
        for method, row in report.items():
            diff = row["comparisons"][method]["macro"]
            lines.append(f"{name} {method} delta_vs_tau1={diff['delta']:.5g} "
                         f"CI95={diff['ci95']} vs_B={row['verdict_vs_B']}")
    return "\n".join(lines) + "\n"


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
    config.update(training="single task", schedules=PLANS, evaluation_tau=1,
                  heads={m: original["heads"][m] for m in properties.METHODS},
                  parameters={m: original["parameters"][m] for m in properties.METHODS},
                  primary="each schedule vs same solo head at tau=1",
                  baseline_sha256=hashlib.sha256((prior / "summary.json").read_bytes()).hexdigest())
    config["sources"]["fg.py"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    manifest = store / "design.json"
    if manifest.exists():
        require(json.loads(manifest.read_text()) == config, "F/G design changed")
    else:
        require(all(p.name == "design.tmp" for p in store.iterdir()), "missing F/G design")
        write_json(manifest, config)
    write_json(out / "design.json", config)
    total = len(PLANS) * len(TASKS) * len(solo.FOLDS) * len(SEEDS) * len(properties.METHODS)
    done = fresh = 0
    start = monotonic()
    reports = {}
    for plan, temperatures in PLANS.items():
        runs = {}
        for task in TASKS:
            folder = store / plan / task
            folder.mkdir(exist_ok=True, parents=True)
            for fold in solo.FOLDS:
                selected, train, test, offset, scale, threshold = solo.split_task(task, dataset[task], rows, fold)
                batch = ({k: v.cuda() for k, v in train.items()}, {k: v.cuda() for k, v in test.items()},
                         offset.cuda(), scale.cuda(), threshold.cuda())
                for seed in SEEDS:
                    for method in properties.METHODS:
                        stats, cached = run_one(folder, method, seed, fold, selected, batch, temperatures)
                        runs.setdefault((fold, seed, method), {})[task] = stats
                        done += 1
                        fresh += int(not cached)
                        eta = (monotonic() - start) * (total - done) / fresh / 60 if fresh else None
                        write_json(out / "progress.json", dict(completed=done, total=total, plan=plan,
                                   task=task, fold=fold, seed=seed, method=method, eta_minutes=eta))
                        timing = "cached" if cached else f"ETA={eta:.1f}min"
                        print(f"[VTLA] {done}/{total} {plan} {task} fold={fold} seed={seed} {method} {timing}")
        physical = solo.component_report(store / plan, rows, records, audit)
        reports[plan] = summarize(runs, baseline, physical)
        write_json(out / f"{plan}.json", reports[plan])
        (out / f"{plan}-properties.txt").write_text(properties.table(physical), encoding="utf-8")
        (out / "partial.txt").write_text(table(reports, baseline), encoding="utf-8")
    write_json(out / "summary.json", reports)
    result = table(reports, baseline)
    (out / "summary.txt").write_text(result, encoding="utf-8")
    print(result)
    print("[VTLA] Stage 1 F/G complete. Stop for review.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("raw", "ae", "prior", "out", "store"):
        parser.add_argument(key, type=Path)
    experiment(**vars(parser.parse_args()))
