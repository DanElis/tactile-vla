"""Queue jobs on completed OpenViTac archives. Only transfer/context train new predictors."""
import argparse
import hashlib
import json
from pathlib import Path
import traceback

import numpy as np
import torch

from .. import compare, data, run
from ..protocol import PAIR_LABELS, SEEDS, TASKS, require
from . import fg, hl, mr, properties, sequential as seq, solo


def save(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    tmp.replace(path)


def read(path):
    return json.loads(path.read_text())


def cuda(batch):
    return {k: v.cuda() for k, v in batch.items()}


def load_inputs(root, out):
    raw = root/"external/stage1/night-v1/raw"
    dataset, audit = data.load(raw, out, paired=True)
    design = read(root/"runs/ovt_ae_v1/design.json")
    rows, records = properties.check_data(raw, audit, design)
    require(design["dataset"] == {t: data.digest(*(x.numpy() for x in d.values()))
                                   for t, d in dataset.items()}, "A-E dataset mismatch")
    return dataset, rows, records


def path_for(root, group, plan, task, fold, seed, method):
    return (root/f"external/stage1/{group}-v1/models"/plan/task/
            f"fold{fold}-seed{seed}-{method}.npz")


def restore(path, plan, task, method, seed, fold, offset, scale):
    state = torch.load(path.with_suffix(".pt"), weights_only=True, map_location="cpu")
    require((state["task"], state["method"], state["seed"], state["fold"]) ==
            (task, method, seed, fold) and torch.equal(state["offset"], offset)
            and torch.equal(state["scale"], scale), f"wrong checkpoint {path}")
    if plan in fg.PLANS:
        require(state["temperatures"] == fg.PLANS[plan], "schedule mismatch")
    else:
        require(state.get("plan", "") == plan, "plan mismatch")
    pca = {k: v for k, v in state["model"].items() if "." not in k} if plan == "P" else None
    model = mr.build(plan, compare.HEADS[method]["k"], pca)
    model.load_state_dict(state["model"])
    model.cuda().eval()
    if plan in hl.PLANS:
        model = hl.ForScoring(model, offset.cuda(), scale.cuda(), state["center"].cuda(),
                              state["spread"].cuda())
    return model


@torch.no_grad()
def distribution(model, batch, offset, scale):
    offset, scale = offset.cuda(), scale.cuda()
    logp, mu, sd = (v.double() for v in model(**run.inputs(batch, offset, scale)))
    return tuple(v.cpu().numpy() for v in
                 (logp.softmax(1), mu*scale+offset, sd*scale, batch["y"].double()))


def permuted(params):
    w, mu, sd, y = params
    # Cyclically permute complete scenes; do not break a pair.
    order = np.roll(np.arange(len(y)), 2)
    prior, ll, *_ = seq.trace(w[order], mu[order], sd[order], y)
    return -seq.lse(prior+ll.sum(2), 1)/360


def calibration(p):
    # Rows are alternating labels. Pool reliability counts only, never for significance.
    truth = np.arange(len(p)) % 2
    bins = np.minimum((10*p).astype(int), 9)
    return [[int(m.sum()), float(p[m].mean()), float(truth[m].mean())] if m.any()
            else [0, None, None] for m in (bins == i for i in range(10))]


def summarize(values):
    # All arrays have shape [seed, scene, variant, ...].
    report = {k: x.mean((0, 1, 2)).tolist() for k, x in values.items()}
    report["by_seed"] = {k: x.mean((1, 2)).tolist() for k, x in values.items()}
    if "probability" in values:
        p = values["probability"].reshape(-1, 11)
        report["reliability"] = [calibration(col) for col in p.T]
        report["by_class"] = values["accuracy"].mean((0, 1)).tolist()
    return report


def analyze(root, out, store, old, group, plan, method):
    dataset, rows, records = old
    key = f"{plan or 'solo'}-{method}"
    report = {}
    matrices = {k: [] for k in ("delta", "vs_gaussian", "context")}
    for task in TASKS:
        blocks = []
        for fold in solo.FOLDS:
            selected, train, _, offset, scale, _ = solo.split_task(task, dataset[task], rows, fold)
            scenes, order = properties.indices(selected, task, records)
            idx = order.flatten()
            labels = mr.training_labels(task, fold, rows, records).numpy()
            train = cuda(train)
            seeds = []
            for seed in SEEDS:
                path = path_for(root, group, plan, task, fold, seed, method)
                dest = store/"S"/key/task/path.name
                if not dest.exists():
                    pred = properties.predictions(path, selected, records, compare.HEADS[method]["k"])
                    params = tuple(a[idx] for a in pred[:4])
                    scores, post, surprise = seq.curves(params, scale, seed)
                    with np.load(path) as old_scores:
                        require(np.allclose(scores["updated"][:, 4], old_scores["second_cond_nll"][idx],
                                            rtol=1e-6, atol=1e-7), f"500ms score mismatch {path}")
                        for name in ("energy", "coverage90", "width90", "correlated_nll"):
                            if name in old_scores:
                                scores[name] = old_scores[name][idx]
                    scores["context"] = scores["nll"] - permuted(params)
                    model = restore(path, plan, task, method, seed, fold, offset, scale)
                    probs = seq.mapping(distribution(model, train, offset, scale), labels)
                    scores.update(seq.physical(params, post, probs))
                    save(dest, **scores, _scenes=scenes, _map=probs, _posterior=post,
                         _surprise=surprise, _archive=hashlib.sha256(path.read_bytes()).hexdigest())
                with np.load(dest) as z:
                    require(z["_scenes"].tolist() == scenes and
                            str(z["_archive"]) == hashlib.sha256(path.read_bytes()).hexdigest(),
                            f"stale {dest}")
                    seeds.append({k: z[k] for k in z.files if not k.startswith("_")})
            blocks.append({k: np.stack([s[k] for s in seeds]) for k in seeds[0]})
            run.write_json(out/"progress.json", dict(job="S", model=key, task=task, fold=fold))
        values = {k: np.concatenate([b[k] for b in blocks], axis=1) for k in blocks[0]}
        values = {k: v.reshape(len(SEEDS), -1, 2, *v.shape[2:]) for k, v in values.items()}
        report[task] = summarize(values)
        for k in matrices:
            x = values[k].mean(2)
            matrices[k].append(x if x.ndim == 2 else x[:, :, 4])
        print(f"[VTLA] S {key} {task} delta500={report[task]['delta'][4]:.6g}")
    report["macro"] = {k: seq.paired_bootstrap(v) for k, v in matrices.items()}
    run.write_json(out/f"{key}.json", report)
    return report


def sweep(root, out, store, old):
    lines = ["plan task delta500 vs_gaussian500 NLL Cov90 ActiveBoth Brier500 one_active"]
    errors = {}
    jobs = []
    for group, plans in (("fg", ["G60", *[p for p in fg.PLANS if p != "G60"]]),
                         ("solo", [""]), ("mr", mr.PLANS), ("hl", hl.PLANS)):
        folder = root/f"runs/ovt_{group}_v1"
        try:
            require("DONE" in (folder/"state.txt").read_text(), f"{group} incomplete")
            summary = read(folder/"summary.json")
            if group != "solo":
                require(set(summary) == set(plans), f"{group} missing plans")
            (out/f"{group}-original.txt").write_bytes((folder/"summary.txt").read_bytes())
        except Exception:
            errors[group] = traceback.format_exc()
        for plan in plans:
            for method in (("E", "B", "D") if plan in ("", "N") else ("E", "D")):
                jobs.append((group, plan, method))
    for group, plan, method in jobs:
        key = f"{plan or 'solo'}-{method}"
        try:
            report = analyze(root, out, store, old, group, plan, method)
            for task in TASKS:
                r = report[task]
                fields = [r["delta"][4], r["vs_gaussian"][4], r["nll"], r["coverage90"],
                          r["active_both"], r["brier"][5], r["one"]]
                lines.append(f"{key} {task} " + " ".join(f"{v:.6g}" for v in fields))
            lines.append(f"{key} macro {report['macro']}")
        except Exception:
            errors[key] = traceback.format_exc()
            print(errors[key])
            lines.append(f"{key} ERROR")
        (out/"summary.txt").write_text("\n".join(lines)+"\n")
        run.write_json(out/"errors.json", errors)
    require(not errors, f"missing/inconsistent results: {list(errors)}")


def train(root, out, store, old, context):
    dataset, rows, records = old
    metrics, matrices = {}, []
    done = 0
    for task in TASKS:
        blocks = []
        for fold in (solo.FOLDS if context else [None]):
            if context:
                selected, x, test, offset, scale, threshold = solo.split_task(task, dataset[task], rows, fold)
                # Same architecture and training budget. Every row receives the first training input.
                for batch in (test, x):
                    for k in x:
                        if k != "y":
                            batch[k] = x[k][:1].expand_as(batch[k]).contiguous()
            else:
                x, test, offset, scale, threshold = run.split(dataset, task)
                selected = [r for r in rows if r["task"] == task]
            x, test = cuda(x), cuda(test)
            offset, scale, threshold = offset.cuda(), scale.cuda(), threshold.cuda()
            per_seed = []
            for seed in SEEDS:
                results = {}
                for method in (("constant", "original") if context else ("B", "G60")):
                    name = f"fold{fold}-seed{seed}-{method}"
                    path = store/out.name/task/f"{name}.npz"
                    if method == "original":
                        path = path_for(root, "fg", "G60", task, fold, seed, "E")
                    elif not path.exists():
                        if method == "B":
                            model = run.fit(x, offset, scale, 1, seed)
                        else:
                            model, _ = fg.train_mixture(x, offset, scale, "E", seed, fg.PLANS["G60"])
                        arrays, values = compare.predict(model, test, offset, scale, threshold, seed)
                        path.parent.mkdir(parents=True, exist_ok=True)
                        tmp = path.with_suffix(".tmp")
                        torch.save(dict(model=model.state_dict(), offset=offset, scale=scale,
                                        task=task, seed=seed, fold=fold, method=method), tmp)
                        tmp.replace(path.with_suffix(".pt"))
                        save(path, **arrays, **values, files=[r["file"] for r in selected],
                             task=[task]*len(selected), scene=[r["scene"] for r in selected])
                    properties.predictions(path, selected, records, 1 if method == "B" else 6)
                    with np.load(path) as z:
                        results[method] = np.stack([z[k] for k in ("nll", "coverage90", "energy")], 1)
                done += 1
                run.write_json(out/"progress.json", dict(completed=done, total=250 if context else 50,
                                                         task=task, fold=fold, seed=seed))
                per_seed.append(np.stack(list(results.values()), axis=1))
            blocks.append(np.stack(per_seed))
        values = np.concatenate(blocks, axis=1)
        matrices.append((values[:, :, 1, 0]-values[:, :, 0, 0]).reshape(len(SEEDS), -1, 2).mean(2))
        metrics[task] = {m: dict(zip(("nll", "coverage90", "energy"), scores.tolist()))
                         for m, scores in zip(results, values.mean((0, 1)))}
        metrics[task]["delta"] = seq.paired_bootstrap([matrices[-1]])
        print(f"[VTLA] {out.name} {task} {metrics[task]}")
        run.write_json(out/"partial.json", metrics)
    metrics["macro"] = seq.paired_bootstrap(matrices)
    if not context:
        passed = all(metrics[t]["delta"]["mean"] < 0 and
                     .85 <= metrics[t]["G60"]["coverage90"] <= .95 for t in TASKS)
        metrics["vs_B"] = metrics["macro"]["verdict"] if passed else "FAIL"
    run.write_json(out/"summary.json", metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("job", choices=("S", "transfer", "context", "T"))
    args = parser.parse_args()
    root = Path.cwd()
    out = root/"runs/ovt_queue_v1"/args.job
    store = root/"external/stage1/queue-v1"
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    old = load_inputs(root, out)
    if args.job == "S":
        sweep(root, out, store, old)
    elif args.job == "T":
        from .verify_pairs import evaluate
        evaluate(root, out, store, old)
    else:
        train(root, out, store, old, args.job == "context")
