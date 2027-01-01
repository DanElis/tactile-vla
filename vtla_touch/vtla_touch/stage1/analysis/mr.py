"""M–R server sweep on the archived solo folds. No data collection or robot interfaces."""
import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from time import monotonic, sleep

import numpy as np
import torch

from .. import compare
from ..data import load
from ..model import Forecaster
from ..protocol import PAIR_LABELS, SEEDS, TASKS, require
from ..run import BATCH, EPOCHS, LR, inputs, write_json
from . import fg, hl, mr_models as alt, properties, solo

PLANS = dict(M="kmeans", N="long", O="staged", P="pca", Q="unconditional", R="supervised")
LONG = 260


def methods(plan):
    return solo.METHODS if plan == "N" else properties.METHODS


def epochs(plan):
    return LONG if plan == "N" else EPOCHS


def training_labels(task, fold, rows, records):
    local = [r for r in rows if r["task"] == task and r["fold"] != fold]
    return torch.tensor([PAIR_LABELS[task].index(records[r["file"]]["variant"]) for r in local],
                        dtype=torch.long)


@dataclass
class Fold:
    train: dict
    test: dict
    offset: torch.Tensor
    scale: torch.Tensor
    threshold: torch.Tensor
    target: torch.Tensor
    pca: dict | None = None
    labels: torch.Tensor | None = None


def prepare(plan, task, fold, data, rows, records, device):
    selected, train, test, offset, scale, threshold = solo.split_task(task, data, rows, fold)
    labels = training_labels(task, fold, rows, records) if plan == "R" else None
    # Keep order and floating point operations identical to solo, including normalization on GPU.
    offset, scale = offset.to(device), scale.to(device)
    train = {key: value.to(device) for key, value in train.items()}
    test = {key: value.to(device) for key, value in test.items()}
    target = (train["y"] - offset) / scale
    pca = None
    if plan == "P":
        pca = {key: x.to(device) for key, x in alt.fit_pca(target).items()}
        target = alt.project(target, pca)
    if labels is not None:
        require(len(labels) == len(target) and labels.unique().numel() == 2, "invalid R training labels")
        labels = labels.to(device)
    features = {} if plan == "Q" else inputs(train, offset, scale)
    return selected, Fold(features, test, offset, scale, threshold.to(device), target, pca, labels)


def build(plan, k, pca=None):
    if plan == "Q":
        return alt.ConstantMixture(k)
    if plan == "P":
        return alt.CodeMixture(k, pca)
    model = Forecaster(k)
    if plan == "O":
        model.head = alt.SeparateHead(model.head, k)
    return model


def objective(plan, epoch, target, params, labels=None):
    if plan == "P":
        return alt.latent_loss(target, params)
    if plan == "O":
        return alt.staged_loss(target, params, epoch)
    if plan == "R":
        return alt.supervised_loss(target, params, labels)
    require(plan in ("M", "N"), "unknown training loss")
    return fg.objective(target, params, 1.)


def fit(model, plan, batch, seed):
    if plan == "Q":
        model.fit(batch.target, seed, EPOCHS)
        return []
    if plan == "M":
        alt.initialize_means(model, alt.kmeans(batch.target, model.k, seed))
    opt = torch.optim.AdamW(model.parameters(), lr=LR)
    generator = torch.Generator(device=batch.target.device).manual_seed(seed)
    trace = []
    forward = model.latent if plan == "P" else model
    for epoch in range(1, epochs(plan) + 1):
        if plan == "O" and epoch in (1, hl.WARMUP + 1, alt.WIDTH_END + 1):
            alt.select_stage(model, alt.stage(epoch))
        order = torch.randperm(len(batch.target), generator=generator, device=batch.target.device)
        for idx in order.split(BATCH):
            params = forward(**{name: v[idx] for name, v in batch.train.items()})
            labels = batch.labels[idx] if plan == "R" else None
            loss = objective(plan, epoch, batch.target[idx], params, labels)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
        if epoch in (1, 15, 30, 45, 60, 120, 180, 260):
            with torch.no_grad():
                params = forward(**batch.train)
                weights = params[0].exp()
                train_loss = objective(plan, epoch, batch.target, params, batch.labels)
                trace.append(dict(epoch=epoch, loss=train_loss.item(), top=weights.amax(1).mean().item(),
                                  active=(weights > .05).float().sum(1).mean().item()))
    return trace


@torch.no_grad()
def predict(model, plan, batch, seed):
    arrays, values = compare.predict(model, batch.test, batch.offset, batch.scale, batch.threshold, seed)
    if plan == "P":
        params = model.latent(**inputs(batch.test, batch.offset, batch.scale))
        full = model.correlated_nll(batch.test["y"], params, batch.offset, batch.scale)
        require(full.isfinite().all().item(), "nonfinite correlated PCA score")
        arrays.update(code_mu=params[1].cpu().numpy(), code_sd=params[2].cpu().numpy())
        values["correlated_nll"] = full.cpu().numpy()
    return arrays, values


def direct_scores(arrays, truth):
    """Fixed R group meanings, no post-hoc mapping or labels in the predictor."""
    w, y, mu, sd = (arrays[key] for key in ("weights", "y", "mu", "sigma"))
    ll = -(np.log(sd) + .5 * ((y[:, None] - mu) / sd) ** 2).sum((2, 3))
    with np.errstate(divide="ignore"):
        prior = np.log(w)
    result = {}
    for key, score in (("direct_pre", prior), ("direct_post", prior + ll)):
        groups = np.logaddexp.reduce(score.reshape(len(y), 2, -1), axis=2)
        result[key] = (groups.argmax(1) == truth).astype(float)
    return result


def run_one(folder, plan, method, seed, fold, selected, batch, records):
    prefix = folder / f"fold{fold}-seed{seed}-{method}"
    checkpoint, archive, result = [prefix.with_suffix(s) for s in (".pt", ".npz", ".json")]
    if all(p.is_file() for p in (checkpoint, archive, result)):
        return json.loads(result.read_text()), True
    task = selected[0]["task"]
    torch.manual_seed(seed)
    model = build(plan, compare.HEADS[method]["k"], batch.pca).to(batch.offset.device)
    if checkpoint.exists():
        saved = torch.load(checkpoint, weights_only=True, map_location=batch.offset.device)
        model.load_state_dict(saved["model"])
        trace = saved["trace"]
    else:
        trace = fit(model, plan, batch, seed)
        tmp = prefix.with_suffix(".tmp")
        torch.save(dict(model=model.state_dict(), trace=trace, offset=batch.offset, scale=batch.scale,
                        threshold=batch.threshold, method=method, seed=seed, fold=fold,
                        task=task, plan=plan), tmp)
        tmp.replace(checkpoint)
    arrays, values = predict(model.eval(), plan, batch, seed)
    if plan == "R":
        truth = np.array([PAIR_LABELS[task].index(records[r["file"]]["variant"]) for r in selected])
        values.update(direct_scores(arrays, truth))
    tmp = prefix.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, files=[r["file"] for r in selected], scene=[r["scene"] for r in selected],
                        task=[r["task"] for r in selected], **arrays, **values)
    tmp.replace(archive)
    stats = dict(count=len(selected), metrics={k: float(v.mean()) for k, v in values.items()},
                 parameters=sum(p.numel() for p in model.parameters()), trace=trace)
    write_json(result, stats)
    return stats, False


def summaries(plan, runs, baseline, physical):
    # N also has a 260-epoch B. Use it for the equal-budget verdict, retain the solo-B contrast.
    if plan != "N":
        report = fg.summarize(runs, baseline, physical)
        if plan == "R":
            for row in report.values():
                row["supervised"] = True
                row["diagnostic_vs_B"] = row.pop("verdict_vs_B")
                row["verdict_vs_B"] = "DIAGNOSTIC"
        return report
    long_b = [compare.pooled([runs[f, s, "B"] for f in solo.FOLDS]) for s in SEEDS]
    ref = dict(per_seed={**baseline["per_seed"], "B": long_b})
    report = fg.summarize(runs, ref, physical)
    original = fg.summarize(runs, baseline, physical)
    for method, row in report.items():
        row["comparisons"]["solo_B"] = original[method]["comparisons"]["B"]
    report["B"] = dict(per_seed=long_b, macro=compare.average([b["macro"] for b in long_b]),
                       tasks={t: compare.average([b["tasks"][t] for b in long_b]) for t in TASKS})
    return report


def table(reports, baseline):
    filtered = {p: {m: r[m] for m in properties.METHODS} for p, r in reports.items()}
    lines = [fg.table(filtered, baseline).replace("tau1", "solo").rstrip()]
    if "N" in reports:
        lines.append("N vs_B uses the 260-epoch B. Other plans use solo B.")
        lines.append("task N_B_NLL N_B_Cov90 N_D_minus_N_B N_E_minus_N_B")
        for t in TASKS:
            b = reports["N"]["B"]["tasks"][t]
            diff = [reports["N"][m]["tasks"][t]["nll"] - b["nll"] for m in properties.METHODS]
            lines.append(f"{t} {b['nll']:.6g} {b['coverage90']:.5g} {diff[0]:.6g} {diff[1]:.6g}")
    if "P" in reports:
        lines.append("task P_head diagonal_NLL correlated_NLL")
        for t in TASKS:
            for m in properties.METHODS:
                v = reports["P"][m]["tasks"][t]
                lines.append(f"{t} {m} {v['nll']:.6g} {v['correlated_nll']:.6g}")
    if "R" in reports:
        lines.append("R supervised diagnostic only. Direct class probabilities, fixed component groups.")
        lines.append("task R_head pre% post%")
        for t in TASKS:
            for m in properties.METHODS:
                v = reports["R"][m]["tasks"][t]
                lines.append(f"{t} {m} {100*v['direct_pre']:.3g} {100*v['direct_post']:.3g}")
    return "\n".join(lines) + "\n"


def experiment(raw, ae, prior, out, store):
    require(torch.cuda.is_available(), "CUDA required on training server")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    while torch.cuda.mem_get_info()[0] < 4 * 1024**3:
        print("[VTLA] Waiting for 4 GiB free GPU memory, retry in 60s")
        sleep(60)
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
    config.update(training="single task", plans=PLANS, methods={p: list(methods(p)) for p in PLANS},
                  epochs_by_plan={p: epochs(p) for p in PLANS if p != "Q"}, em_steps=EPOCHS,
                  pca_rank=alt.RANK, floor=alt.FLOOR, kmeans_steps=alt.KMEANS_STEPS,
                  stages=[hl.WARMUP, alt.WIDTH_END, EPOCHS], heads=original["heads"],
                  primary="M-Q vs same solo head. N uses long B for verdict. R supervised only.",
                  baseline_sha256=hashlib.sha256((prior / "summary.json").read_bytes()).hexdigest())
    config["solo_parameters"] = original["parameters"]
    del config["parameters"]
    for src in (Path(fg.__file__), Path(hl.__file__), Path(alt.__file__), Path(__file__)):
        config["sources"][src.name] = hashlib.sha256(src.read_bytes()).hexdigest()
    manifest = store / "design.json"
    if manifest.exists():
        require(json.loads(manifest.read_text()) == config, "M-R design changed")
    else:
        require(all(p.name == "design.tmp" for p in store.iterdir()), "missing M-R design")
        write_json(manifest, config)
    write_json(out / "design.json", config)
    blocks = len(TASKS) * len(solo.FOLDS) * len(SEEDS)
    total = sum(len(methods(p)) for p in PLANS) * blocks
    work = sum(len(methods(p)) * epochs(p) for p in PLANS) * blocks
    done = fresh_work = 0
    start = monotonic()
    reports = {}
    for plan in PLANS:
        runs = {}
        for task in TASKS:
            folder = store / plan / task
            folder.mkdir(exist_ok=True, parents=True)
            for fold in solo.FOLDS:
                selected, batch = prepare(plan, task, fold, dataset[task], rows, records, "cuda")
                for seed in SEEDS:
                    for method in methods(plan):
                        stats, cached = run_one(folder, plan, method, seed, fold, selected, batch, records)
                        runs.setdefault((fold, seed, method), {})[task] = stats
                        done += 1
                        work -= epochs(plan)
                        fresh_work += 0 if cached else epochs(plan)
                        eta = (monotonic() - start) * work / fresh_work / 60 if fresh_work else None
                        write_json(out / "progress.json", dict(completed=done, total=total, plan=plan,
                                   task=task, fold=fold, seed=seed, method=method, eta_minutes=eta))
                        timing = "cached" if cached else f"ETA={eta:.1f}min"
                        print(f"[VTLA] {done}/{total} {plan} {task} fold={fold} seed={seed} {method} {timing}")
        physical = solo.component_report(store / plan, rows, records, audit)
        reports[plan] = summaries(plan, runs, baseline, physical)
        write_json(out / f"{plan}.json", reports[plan])
        (out / f"{plan}-properties.txt").write_text(properties.table(physical), encoding="utf-8")
        (out / "partial.txt").write_text(table(reports, baseline), encoding="utf-8")
    write_json(out / "summary.json", reports)
    result = table(reports, baseline)
    (out / "summary.txt").write_text(result, encoding="utf-8")
    print(result)
    print("[VTLA] Stage 1 M-R complete. Stop for review.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("raw", "ae", "prior", "out", "store"):
        parser.add_argument(key, type=Path)
    experiment(**vars(parser.parse_args()))
