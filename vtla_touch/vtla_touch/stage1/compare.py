"""A–E, grouped cross-validation on previously recorded OpenViTac scenes."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import NormalDist
from time import monotonic

import numpy as np
import torch

from ..losses import log_normal
from .data import digest, load
from .model import Forecaster
from .protocol import HORIZON, PAIR_LABELS, REV, SEEDS, TASKS, paired_seeds, require
from .run import BATCH, EPOCHS, LR, T_CRITICAL, fit, inputs, write_json
from .scores import lowrank_nll, peak, sample_energy, score

FOLDS = 5
HEADS = {
    "A": dict(k=1, point=True),
    "B": dict(k=1),
    "C": dict(k=1, rank=10),
    "D": dict(k=2),
    "E": dict(k=6),
}


def observations(audit):
    """Match load()'s tensor order, without passing metadata to the model."""
    rows = []
    for task in TASKS:
        valid = [r for r in audit[task]["attempts"] if "group" in r]
        scenes = {r["scene"] for r in valid}
        require(scenes.issubset(paired_seeds(task)), f"unexpected scene in {task}")
        for scene in scenes:
            labels = sorted(r["variant"] for r in valid if r["scene"] == scene)
            require(labels == sorted(PAIR_LABELS[task]), f"invalid pair {scene}")
        for r in valid:
            # One pair per collection block per task in every test fold, before exclusions.
            rows.append(dict(task=task, file=r["filename"], scene=r["scene"],
                             fold=r["scene"] % FOLDS))
        for fold in range(FOLDS):
            require(any(s % FOLDS == fold for s in scenes), f"empty test fold {fold} for {task}")
    return rows


def partition(dataset, rows, fold):
    require(0 <= fold < FOLDS, "unknown fold")
    mask = torch.tensor([r["fold"] == fold for r in rows])
    tensors = {key: torch.cat([dataset[name][key] for name in TASKS])
               for key in dataset[next(iter(TASKS))]}
    train = {k: v[~mask] for k, v in tensors.items()}
    test = {k: v[mask] for k, v in tensors.items()}
    y = train["y"]
    return (train, test, y.mean((0, 1)), y.std((0, 1), correction=0).clamp_min(1e-4),
            torch.quantile(peak(y.double()), 0.5))


def correlated_scores(y, mu, sd, factor, scale, generator, draws=128):
    """Exact likelihood and marginal intervals. Sample a shared latent per trajectory."""
    nll = lowrank_nll(y, mu, sd, factor)
    half = y.size(1) // 2
    first = lowrank_nll(y[:, :half], mu[:, :half], sd[:, :half], factor[:, :half])
    noise = torch.randn(len(y), 2 * draws, *y.shape[1:], dtype=y.dtype,
                        device=y.device, generator=generator)
    latent = torch.randn(len(y), 2 * draws, factor.size(-1), dtype=y.dtype,
                         device=y.device, generator=generator)
    shared = latent @ factor.flatten(1, 2).transpose(1, 2)
    samples = mu[:, None] + noise * sd[:, None] + shared.reshape_as(noise)
    values = dict(nll=nll, first_nll=first, second_cond_nll=2 * nll - first,
                  energy=sample_energy(y / scale, samples / scale))
    marginal = (sd.square() + factor.square().sum(-1)).sqrt()
    for level in (50, 80, 90):
        radius = NormalDist().inv_cdf(0.5 + level / 200) * marginal
        values[f"coverage{level}"] = ((y - mu).abs() <= radius).double().mean((1, 2))
        values[f"width{level}"] = 2 * radius.mean((1, 2))
    return values


@torch.no_grad()
def predict(model, test, offset, scale, threshold, seed):
    params = model(**inputs(test, offset, scale))
    y = test["y"].double()
    generator = torch.Generator(device=y.device).manual_seed(10000 + seed)
    values, arrays = {}, dict(y=y)
    if model.point:
        mean = params.double() * scale + offset
    elif model.rank:
        mu, sd, factor = (p.double() for p in params)
        mean, sd, factor = mu * scale + offset, sd * scale, factor * scale[:, None]
        arrays.update(diag_sd=sd, factor=factor)
        values = correlated_scores(y, mean, sd, factor, scale, generator)
    else:
        logp, mu, sd = (p.double() for p in params)
        logp = logp.log_softmax(1)
        mu, sd = mu * scale + offset, sd * scale
        weights = logp.exp()
        mean = (weights[..., None, None] * mu).sum(1)
        arrays.update(weights=weights, mu=mu, sigma=sd)
        values, _ = score(y, logp, mu, sd, scale, threshold, generator)
        # Compare the full mixture with its most probable component BEFORE contact.
        ll = log_normal(y[:, None], mu, sd).sum((2, 3))
        top = weights.argmax(1)
        values.update(top_probability=weights.amax(1),
                      top_nll=-ll.gather(1, top[:, None]).squeeze(1) / y[0].numel(),
                      top_changed=((ll + logp).argmax(1) != top).double())
    arrays["mean"] = mean
    values.update(mse_N2=(y - mean).square().mean((1, 2)), mae_N=(y - mean).abs().mean((1, 2)))
    finite = torch.stack([x.isfinite().all() for x in (*arrays.values(), *values.values())])
    require(finite.all().item(), "nonfinite predictions or scores")
    return ({k: x.cpu().numpy() for k, x in arrays.items()},
            {k: x.cpu().numpy() for k, x in values.items()})


def task_means(rows, values):
    tasks = np.array([r["task"] for r in rows])
    result = {}
    for task in TASKS:
        mask = tasks == task
        result[task] = dict(count=int(mask.sum()),
                            metrics={k: float(v[mask].mean()) for k, v in values.items()})
    return result


def pooled(folds):
    """Pool out-of-fold predictions per task, then weight the five tasks equally."""
    tasks = {}
    for task in TASKS:
        parts = [fold[task] for fold in folds]
        count = sum(p["count"] for p in parts)
        means = {k: sum(p["metrics"][k] * p["count"] for p in parts) / count
                 for k in parts[0]["metrics"]}
        means["rmse_N"] = means["mse_N2"] ** 0.5
        tasks[task] = means
    macro = average(list(tasks.values()))
    return dict(tasks=tasks, macro=macro)


def average(records):
    return {k: float(np.mean([r[k] for r in records])) for k in records[0]}


def paired_interval(deltas):
    d = np.asarray(deltas)
    require(d.shape == (len(SEEDS),) and np.isfinite(d).all(), "incomplete seed pairs")
    center = float(d.mean())
    half = float(T_CRITICAL * d.std(ddof=1) / len(d) ** 0.5)
    return dict(delta=center, ci95=[center - half, center + half], paired=d.tolist())


def summary(runs):
    # Runs are indexed by (fold, seed, method). Folds are not independent repeats.
    by_seed = {m: [pooled([runs[f, s, m] for f in range(FOLDS)]) for s in SEEDS] for m in HEADS}
    macro = {m: average([r["macro"] for r in rows]) for m, rows in by_seed.items()}
    tasks = {task: {m: average([r["tasks"][task] for r in rows]) for m, rows in by_seed.items()}
             for task in TASKS}
    comparisons = {}
    for left, right in ("EB", "DB", "EC", "DC", "ED", "CB"):
        pair = list(zip(by_seed[left], by_seed[right], strict=True))
        diffs = {task: [a["tasks"][task]["nll"] - b["tasks"][task]["nll"] for a, b in pair]
                 for task in TASKS}
        comparisons[f"{left}-{right}"] = dict(
            macro=paired_interval([a["macro"]["nll"] - b["macro"]["nll"] for a, b in pair]),
            tasks={task: paired_interval(d) for task, d in diffs.items()})
    primary = comparisons["E-B"]
    passed = {task: primary["tasks"][task]["delta"] < 0 and
              0.85 <= tasks[task]["E"]["coverage90"] <= 0.95 for task in TASKS}
    ok = all(passed.values()) and primary["macro"]["ci95"][1] < 0
    return dict(verdict="PASS" if ok else "FAIL", primary="E-B", passed=passed, macro=macro,
                tasks=tasks, nll_comparisons=comparisons, per_seed=by_seed)


def design(dataset, rows):
    root = Path(__file__).resolve().parents[1]
    sources = [root / "losses.py", root / "model/encoders.py", *sorted((root / "stage1").glob("*.py"))]
    counts = {}
    for method, options in HEADS.items():
        model = Forecaster(**options)
        counts[method] = dict(total=sum(p.numel() for p in model.parameters()),
                              head=sum(p.numel() for p in model.head.parameters()))
    return dict(rev=REV, torch=str(torch.__version__), gpu=torch.cuda.get_device_name(),
                sources={str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
                         for p in sources},
                dataset={name: digest(*(v.numpy() for v in data.values()))
                         for name, data in dataset.items()},
                folds=FOLDS, seeds=list(SEEDS), heads=HEADS, parameters=counts, episodes=rows,
                epochs=EPOCHS, batch=BATCH, lr=LR, tau=1.0, horizon=HORIZON,
                primary="E-B", coverage90=[0.85, 0.95], nll_upper_ci95_below=0)


def one_run(store, name, seed, method, train, test, offset, scale, threshold, rows):
    checkpoint = store / f"{name}.pt"
    predictions = store / f"{name}.npz"
    scores = store / f"{name}.json"
    if scores.exists() and predictions.exists() and checkpoint.exists():
        return json.loads(scores.read_text()), "cached"
    if checkpoint.exists():
        model = Forecaster(**HEADS[method]).to(offset.device)
        model.load_state_dict(torch.load(checkpoint, weights_only=True)["model"])
        model.eval()
    else:
        model = fit(train, offset, scale, seed=seed, **HEADS[method])
        tmp = checkpoint.with_suffix(".tmp")
        torch.save(dict(model=model.state_dict(), offset=offset, scale=scale,
                        threshold=threshold, method=method, seed=seed, fold=rows[0]["fold"]), tmp)
        tmp.replace(checkpoint)
    arrays, values = predict(model, test, offset, scale, threshold, seed)
    tmp = predictions.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, files=[r["file"] for r in rows], scene=[r["scene"] for r in rows],
                        task=[r["task"] for r in rows], **arrays, **values)
    tmp.replace(predictions)
    stats = task_means(rows, values)
    write_json(scores, stats)
    return stats, "scored"


def table(report):
    lines = ["task model RMSE_N MAE_N NLL Energy Cov50 Cov80 Cov90 Width90_N "
             "K_gt5pct TopProb TopNLL TopChanged MatchedNLL"]
    for task, methods in [("macro", report["macro"]), *report["tasks"].items()]:
        for m, metrics in methods.items():
            cols = [f"{metrics[k]:.5g}" if k in metrics else "-"
                    for k in ("rmse_N", "mae_N", "nll", "energy", "coverage50", "coverage80",
                              "coverage90", "width90", "components", "top_probability",
                              "top_nll", "top_changed", "matched_nll")]
            lines.append(" ".join([task, m, *cols]))
    for key, stats in report["nll_comparisons"].items():
        diff = stats["macro"]
        lines.append(f"{key} delta_NLL={diff['delta']:.5g} CI95={diff['ci95']}")
    lines.append(f"Primary E-B {report['verdict']}  tasks={report['passed']}")
    for task, warnings in report.get("interpretation_warnings", {}).items():
        if warnings:
            lines.append(f"Check {task} " + ", ".join(warnings))
    return "\n".join(lines) + "\n"


def experiment(raw, out, store):
    require(torch.cuda.is_available(), "CUDA required on training server")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    store.mkdir(exist_ok=True, parents=True)
    dataset, audit = load(raw, out, paired=True)
    rows = observations(audit)
    config = design(dataset, rows)
    manifest = store / "design.json"
    if manifest.exists():
        require(json.loads(manifest.read_text()) == config, "data, code or design changed since first run")
    else:
        require(all(p.name == "design.tmp" for p in store.iterdir()),
                "missing design for existing checkpoints")
        write_json(manifest, config)
    write_json(out / "design.json", config)
    total = FOLDS * len(SEEDS) * len(HEADS)
    print(f"[VTLA] A-E episodes={len(rows)} runs={total} parameters={config['parameters']}")
    runs = {}
    started = monotonic()
    fresh = 0
    for fold in range(FOLDS):
        selected = [r for r in rows if r["fold"] == fold]
        train, test, offset, scale, threshold = partition(dataset, rows, fold)
        print(f"[VTLA] fold={fold} train={len(train['y'])} test={len(selected)}")
        train = {k: v.cuda() for k, v in train.items()}
        test = {k: v.cuda() for k, v in test.items()}
        offset, scale, threshold = offset.cuda(), scale.cuda(), threshold.cuda()
        for seed in SEEDS:
            for method in HEADS:
                name = f"fold{fold}-seed{seed}-{method}"
                print(f"[VTLA] {name} start")
                stats, status = one_run(store, name, seed, method, train, test,
                                        offset, scale, threshold, selected)
                runs[fold, seed, method] = stats
                fresh += int(status != "cached")
                remaining = total - len(runs)
                eta = (monotonic() - started) * remaining / fresh / 60 if fresh else None
                write_json(out / "progress.json", dict(completed=len(runs), total=total,
                                                       last=name, eta_minutes=eta))
                estimate = f" ETA={eta:.1f}min" if eta is not None else ""
                print(f"[VTLA] {len(runs)}/{total} {name} {status}{estimate}")
    report = summary(runs)
    report["interpretation_warnings"] = {
        name: audit[name]["stats"]["interpretation_warnings"] for name in TASKS}
    write_json(out / "summary.json", report)
    result = table(report)
    (out / "summary.txt").write_text(result, encoding="utf-8")
    print(result)
    print("[VTLA] Stage 1 A-E complete. Stop for review.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("store", type=Path)
    args = parser.parse_args()
    experiment(args.raw, args.out, args.store)


if __name__ == "__main__":
    main()
