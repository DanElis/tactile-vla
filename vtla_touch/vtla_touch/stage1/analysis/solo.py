"""Train B, D and E independently per task using the archived A–E folds."""
import argparse
from contextlib import redirect_stdout
import hashlib
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from .. import compare
from ..data import load
from ..model import Forecaster
from ..protocol import PAIR_LABELS, SEEDS, TASKS, require
from ..run import fit, write_json
from ..scores import peak
from . import properties

METHODS = ("B", "D", "E")
FOLDS = range(compare.FOLDS)


def split_task(name, data, rows, fold):
    local = [r for r in rows if r["task"] == name]
    require(len(local) == len(data["y"]), "wrong task length")
    selected = [r for r in local if r["fold"] == fold]
    mask = torch.tensor([r["fold"] == fold for r in local])
    test_scenes = {r["scene"] for r in selected}
    train_scenes = {r["scene"] for r in local if r["fold"] != fold}
    require(train_scenes and test_scenes and train_scenes.isdisjoint(test_scenes),
            f"invalid scene split for {name}")
    train = {k: v[~mask] for k, v in data.items()}
    test = {k: v[mask] for k, v in data.items()}
    y = train["y"]
    offset = y.mean((0, 1))
    scale = y.std((0, 1), correction=0).clamp_min(1e-4)
    threshold = torch.quantile(peak(y.double()), 0.5)
    return selected, train, test, offset, scale, threshold


def run_model(folder, name, seed, method, selected, train, test, offset, scale, threshold):
    checkpoint = folder / f"{name}.pt"
    forecasts = folder / f"{name}.npz"
    scores = folder / f"{name}.json"
    if scores.exists() and forecasts.exists() and checkpoint.exists():
        return json.loads(scores.read_text()), True
    options = compare.HEADS[method]
    if checkpoint.exists():
        model = Forecaster(**options).to(offset.device)
        model.load_state_dict(torch.load(checkpoint, weights_only=True)["model"])
        model.eval()
    else:
        model = fit(train, offset, scale, seed=seed, **options)
        tmp = checkpoint.with_suffix(".tmp")
        torch.save(dict(model=model.state_dict(), offset=offset, scale=scale,
                        threshold=threshold, method=method, seed=seed, fold=selected[0]["fold"],
                        task=selected[0]["task"]), tmp)
        tmp.replace(checkpoint)
    arrays, values = compare.predict(model, test, offset, scale, threshold, seed)
    tmp = forecasts.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, files=[r["file"] for r in selected], scene=[r["scene"] for r in selected],
                        task=[r["task"] for r in selected], **arrays, **values)
    tmp.replace(forecasts)
    stats = dict(count=len(selected), metrics={k: float(v.mean()) for k, v in values.items()})
    write_json(scores, stats)
    return stats, False


def summarize(runs, joint):
    by_seed = {m: [compare.pooled([runs[f, s, m] for f in FOLDS]) for s in SEEDS]
               for m in METHODS}
    macro = {m: compare.average([r["macro"] for r in by_seed[m]]) for m in METHODS}
    tasks = {t: {m: compare.average([r["tasks"][t] for r in by_seed[m]]) for m in METHODS}
             for t in TASKS}
    comparisons = {}
    for method in METHODS:
        left = by_seed[method]
        references = {"joint_" + method: joint["per_seed"][method]}
        if method != "B":
            references["B"] = by_seed["B"]
        if method == "E":
            references["D"] = by_seed["D"]
        for ref, right in references.items():
            pairs = list(zip(left, right, strict=True))
            comparisons[f"{method}-{ref}"] = dict(
                macro=compare.paired_interval([a["macro"]["nll"] - b["macro"]["nll"] for a, b in pairs]),
                tasks={t: compare.paired_interval([a["tasks"][t]["nll"] - b["tasks"][t]["nll"]
                                                  for a, b in pairs]) for t in TASKS})
    primary = comparisons["E-B"]
    passed = {t: primary["tasks"][t]["delta"] < 0 and
              0.85 <= tasks[t]["E"]["coverage90"] <= 0.95 for t in TASKS}
    success = all(passed.values()) and primary["macro"]["ci95"][1] < 0
    return dict(verdict="PASS" if success else "FAIL", primary="E-B", passed=passed, tasks=tasks,
                macro=macro, per_seed=by_seed, nll_comparisons=comparisons)


def component_report(folder, rows, records, audit):
    results = {}
    for task in TASKS:
        results[task] = {}
        for method in properties.METHODS:
            folds = []
            for fold in FOLDS:
                selected = [r for r in rows if r["task"] == task and r["fold"] == fold]
                _, idx = properties.indices(selected, task, records)
                part = []
                for seed in SEEDS:
                    path = folder / task / f"fold{fold}-seed{seed}-{method}.npz"
                    w, mu, sd, y, changed = properties.predictions(
                        path, selected, records, compare.HEADS[method]["k"])
                    stats, delta, info = properties.evaluate_pairs(w[idx], mu[idx], sd[idx], y[idx])
                    require(np.array_equal(changed[idx], np.not_equal(info["prior"], info["post"])),
                            f"{path}: inconsistent winners")
                    part.append((stats, delta))
                folds.append(part)
            result = properties.aggregate(folds)
            result["audit"] = audit[task]["stats"]
            result["labels"] = PAIR_LABELS[task]
            results[task][method] = result
    properties.holm([r for methods in results.values() for r in methods.values()])
    return results


def comparison_table(report, joint, original):
    lines = ["task model jointNLL soloNLL deltaNLL jointPost% soloPost% jointActive% soloActive%"]
    for task in TASKS:
        for method in METHODS:
            a = joint["tasks"][task][method]["nll"]
            b = report["tasks"][task][method]["nll"]
            tail = "- - - -"
            if method in properties.METHODS:
                old = original[task][method]["mean"]
                new = report["properties"][task][method]["mean"]
                tail = " ".join(f"{100*r[key]:.1f}" for key in ("post", "fixed_active")
                                for r in (old, new))
            lines.append(f"{task} {method} {a:.5g} {b:.5g} {b-a:.5g} {tail}")
    return "\n".join(lines) + "\n"


def experiment(raw, ae, baseline, out, store):
    require(torch.cuda.is_available(), "CUDA required on training server")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    out.mkdir(exist_ok=True, parents=True)
    store.mkdir(exist_ok=True, parents=True)
    original = json.loads((ae / "design.json").read_text())
    joint = json.loads((ae / "summary.json").read_text())
    dataset, audit = load(raw, out, paired=True)
    rows, records = properties.check_data(raw, audit, original)
    config = compare.design(dataset, rows)
    for key in ("dataset", "episodes", "sources", "epochs", "batch", "lr", "parameters"):
        require(config[key] == original[key], f"A-E mismatch: {key}")
    config.update(training="single task", normalization="task training fold",
                  heads={m: compare.HEADS[m] for m in METHODS},
                  parameters={m: config["parameters"][m] for m in METHODS})
    for src in (Path(__file__), Path(properties.__file__)):
        config["sources"][src.name] = hashlib.sha256(src.read_bytes()).hexdigest()
    manifest = store / "design.json"
    if manifest.exists():
        require(json.loads(manifest.read_text()) == config, "single-task design changed")
    else:
        require(all(p.name == "design.tmp" for p in store.iterdir()), "missing single-task design")
        write_json(manifest, config)
    write_json(out / "design.json", config)
    prior = out / "joint"
    prior.mkdir(exist_ok=True)
    print("[VTLA] Checking joint A-E forecasts and physical labels")
    with (prior / "analysis.log").open("w", encoding="utf-8") as log:
        with redirect_stdout(log):
            properties.analyze(raw, ae, baseline, prior)
    original_properties = json.loads((prior / "summary.json").read_text())["tasks"]
    total = len(TASKS) * len(FOLDS) * len(SEEDS) * len(METHODS)
    runs = {}
    done = fresh = 0
    start = monotonic()
    for task in TASKS:
        folder = store / task
        folder.mkdir(exist_ok=True)
        for fold in FOLDS:
            selected, train, test, offset, scale, threshold = split_task(task, dataset[task], rows, fold)
            print(f"[VTLA] {task} fold={fold} train={len(train['y'])} test={len(selected)}")
            train = {k: v.cuda() for k, v in train.items()}
            test = {k: v.cuda() for k, v in test.items()}
            offset, scale, threshold = offset.cuda(), scale.cuda(), threshold.cuda()
            for seed in SEEDS:
                for method in METHODS:
                    name = f"fold{fold}-seed{seed}-{method}"
                    result, cached = run_model(folder, name, seed, method, selected, train, test,
                                               offset, scale, threshold)
                    runs.setdefault((fold, seed, method), {})[task] = result
                    done += 1
                    fresh += int(not cached)
                    eta = (monotonic() - start) * (total - done) / fresh / 60 if fresh else None
                    write_json(out / "progress.json", dict(completed=done, total=total,
                               task=task, last=name, eta_minutes=eta))
                    timing = "cached" if cached else f"ETA={eta:.1f}min"
                    print(f"[VTLA] {done}/{total} {task} {name} {timing}")
    report = summarize(runs, joint)
    report["properties"] = component_report(store, rows, records, audit)
    report["joint_properties"] = original_properties
    report["interpretation_warnings"] = {t: audit[t]["stats"]["interpretation_warnings"] for t in TASKS}
    write_json(out / "summary.json", report)
    result = comparison_table(report, joint, original_properties) + compare.table(report)
    (out / "summary.txt").write_text(result, encoding="utf-8")
    (out / "properties.txt").write_text(properties.table(report["properties"]), encoding="utf-8")
    print(result)
    print("[VTLA] Stage 1 single-task comparison complete. Stop for review.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("raw", "ae", "baseline", "out", "store"):
        parser.add_argument(key, type=Path)
    experiment(**vars(parser.parse_args()))
