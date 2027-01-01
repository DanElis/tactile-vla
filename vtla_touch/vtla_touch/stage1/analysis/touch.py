"""Supervised signal diagnostic and offline plots on the existing A–E scene folds."""
import argparse
import base64
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from ..compare import FOLDS, HEADS
from ..data import digest, load
from ..protocol import HORIZON, PAIR_LABELS, SEEDS, TASKS, require
from ..run import write_json
from .properties import METHODS, check_data, evaluate_pairs, indices, predictions

TIMES = tuple(range(0, 1001, 100))
EPOCHS, HIDDEN, LR = 60, 64, 0.003


def features(history, target, ms):
    """0 ms is a separate control. Positive prefixes contain only actual future force."""
    require(ms in TIMES, "unsupported prefix")
    if ms == 0:
        return history
    return target[:, :ms * HORIZON // 1000]


def standardize(x, train, mask=None):
    # One scale per channel for this prefix, estimated on the training scenes only.
    ref = x[train].flatten(0, 1) if mask is None else x[train][mask[train]]
    require(len(ref) > 0, "missing training history")
    sd = ref.std(0, correction=0).clamp_min(1e-4)
    normalized = (x - ref.mean(0)) / sd
    if mask is not None:
        normalized = normalized.masked_fill(~mask[..., None], 0)
    return normalized.flatten(1)


def fit_probe(x, labels, train, seed):
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(x.size(1), HIDDEN), nn.GELU(), nn.Linear(HIDDEN, 1))
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    inputs, answers = x[train], labels[train].float()
    for _ in range(EPOCHS):
        loss = nn.functional.binary_cross_entropy_with_logits(model(inputs).squeeze(1), answers)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        logits = model(x[~train]).squeeze(1)
        require(torch.isfinite(logits).all().item(), "nonfinite probe output")
        return logits.sigmoid().numpy()


def rates(probs, labels, scenes):
    """Pool out-of-fold predictions within each seed. Ties predict class zero."""
    correct = (probs > .5) == labels[None, :]
    unique, counts = np.unique(scenes, return_counts=True)
    require((counts == 2).all(), "incomplete scene pairs")
    groups = np.argsort(scenes).reshape(len(unique), 2)
    require((labels[groups].sum(1) == 1).all(), "unbalanced scene pairs")
    scores = correct.mean(1)
    return dict(accuracy=float(scores.mean()), sd=float(scores.std(ddof=1)),
                both=float(correct[:, groups].all(2).mean()),
                recall=[float(correct[:, labels == i].mean()) for i in (0, 1)],
                per_seed=scores.tolist())


def classify(task, data, rows, records):
    labels = np.array([PAIR_LABELS[task].index(records[r["file"]]["variant"]) for r in rows])
    scenes = np.array([r["scene"] for r in rows])
    folds = torch.tensor([r["fold"] for r in rows])
    require(len(rows) == len(data["y"]), "wrong task tensor count")
    for r, y in zip(rows, data["y"], strict=True):
        require(digest(y.numpy()) == records[r["file"]]["trajectory"], "wrong target order")
    labels_t = torch.from_numpy(labels)
    probs = np.full((len(TIMES), len(SEEDS), len(rows)), np.nan)
    results = {}
    for i, ms in enumerate(TIMES):
        x = features(data["hist"], data["y"], ms)
        for fold in range(FOLDS):
            train = folds != fold
            require(0 < train.sum().item() < len(rows), "empty split")
            normalized = standardize(x, train, data["mask"] if ms == 0 else None)
            for j, seed in enumerate(SEEDS):
                probs[i, j, (~train).numpy()] = fit_probe(normalized, labels_t, train, seed)
        require(np.isfinite(probs[i]).all(), "missing out-of-fold probability")
        results[ms] = rates(probs[i], labels, scenes)
    return results, probs


def for_display(values):
    """Little-endian float32 for compact offline HTML. Calculations use original values."""
    require(np.isfinite(values).all(), "invalid plot data")
    return base64.b64encode(np.asarray(values, dtype="<f4").tobytes()).decode("ascii")


def plot_head(w, mu, sd, target):
    winner = 0
    if len(w) > 1:
        with np.errstate(divide="ignore"):
            joint = np.log(w) - (np.log(sd) + .5 * ((target - mu) / sd)**2).sum((1, 2))
        winner = int(joint.argmax())
    return dict(w=w.tolist(), mu=for_display(mu), winner=winner,
                sd=None if sd is None else for_display(sd))


def single_head(path, rows, expected_y, method):
    with np.load(path, allow_pickle=False) as z:
        require(z["files"].tolist() == [r["file"] for r in rows]
                and np.array_equal(z["y"], expected_y), f"{path}: wrong episodes")
        mu = z["mean"]
        sd = None
        if method == "B":
            sd = z["sigma"][:, 0]
        if method == "C":
            sd = np.sqrt(z["diag_sd"]**2 + (z["factor"]**2).sum(-1))
        require(mu.shape == expected_y.shape and (sd is None or sd.shape == mu.shape),
                f"{path}: wrong shape")
    return mu, sd


def forecasts(models, rows, records, plot_seed):
    """Recompute D/E scores on all seeds. Keep individual curves only for the chosen seed."""
    plots = {task: {} for task in TASKS}
    matches = {task: {m: [] for m in METHODS} for task in TASKS}
    for fold in range(FOLDS):
        selected = [r for r in rows if r["fold"] == fold]
        groups = {t: indices(selected, t, records) for t in TASKS}
        for seed in SEEDS:
            prefix = f"fold{fold}-seed{seed}"
            curves = {}
            for method in METHODS:
                path = models / f"{prefix}-{method}.npz"
                w, mu, sd, y, _ = predictions(path, selected, records, HEADS[method]["k"])
                for task, (_, idx) in groups.items():
                    stats, _, _ = evaluate_pairs(w[idx], mu[idx], sd[idx], y[idx])
                    matches[task][method].append(np.stack(
                        [stats[f"ms{ms}" if ms else "prior"] for ms in TIMES], axis=1))
                if seed == plot_seed:
                    curves[method] = (w, mu, sd)
            if seed != plot_seed:
                continue
            for method in ("A", "B", "C"):
                mu, sd = single_head(models / f"{prefix}-{method}.npz", selected, y, method)
                curves[method] = (np.ones((len(y), 1)), mu[:, None],
                                  None if sd is None else sd[:, None])
            for task, (scenes, indices_by_pair) in groups.items():
                for scene, pair in zip(scenes, indices_by_pair, strict=True):
                    examples = []
                    for i in pair:
                        rec = records[selected[i]["file"]]
                        heads = {m: plot_head(w[i], mu[i], None if sd is None else sd[i], y[i])
                                 for m, (w, mu, sd) in curves.items()}
                        examples.append(dict(label=rec["variant"], status=rec["status"],
                                             touch=rec["touch_ms"], lift=rec["lift_ms"],
                                             y=for_display(y[i]), heads=heads))
                    plots[task][scene] = dict(fold=fold, examples=examples)
        print(f"[VTLA] Forecasts checked for fold {fold}, seeds={len(SEEDS)}")
    curves = {task: {m: np.concatenate(parts).mean(0).tolist() for m, parts in methods.items()}
              for task, methods in matches.items()}
    return plots, curves


def table(tasks):
    lines = ["task pairs history% full% sd_pp both% class0% class1% D% E%"]
    for task, entry in tasks.items():
        scores = entry["probe"]
        last = scores[1000]
        numbers = [scores[0]["accuracy"], last["accuracy"], last["sd"], last["both"],
                   *last["recall"], entry["D"][-1], entry["E"][-1]]
        lines.append(f"{task} {entry['pairs']} " + " ".join(f"{100*x:.1f}" for x in numbers))
    lines.append("task " + " ".join(f"{t}ms" for t in TIMES[1:]))
    for task, entry in tasks.items():
        lines.append(task + " " + " ".join(f"{100*entry['probe'][t]['accuracy']:.1f}"
                                           for t in TIMES[1:]))
        lines.append(f"  classes={entry['labels']} no_contact={entry['no_contact']} " +
                     ", ".join(entry["warnings"]))
    return "\n".join(lines) + "\n"


def report_html(payload):
    template = Path(__file__).with_name("trajectories.html").read_text(encoding="utf-8")
    require(template.count("__DATA__") == 1, "invalid report template")
    body = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return template.replace("__DATA__", body.replace("<", "\\u003c"))


def run(raw, ae, models, out, plot_seed):
    torch.use_deterministic_algorithms(True)
    config = json.loads((models / "design.json").read_text())
    require(config == json.loads((ae / "design.json").read_text()), "A-E manifest mismatch")
    print("[VTLA] Rechecking recorded windows and A-E split")
    dataset, audit = load(raw, out, paired=True)
    rows, records = check_data(raw, audit, config)
    require(config["dataset"] == {t: digest(*(v.numpy() for v in d.values())) for t, d in dataset.items()},
            "recorded tensors differ from A-E")
    plots, curves = forecasts(models, rows, records, plot_seed)
    torch.set_num_threads(1)
    tasks = {}
    with (out / "predictions.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["task", "file", "scene", "fold", "label", "seed", "prefix_ms", "p_class1"])
        for task in TASKS:
            selected = [r for r in rows if r["task"] == task]
            print(f"[VTLA] Fitting {task}, pairs={len(selected)//2}, seeds={len(SEEDS)}")
            scores, probabilities = classify(task, dataset[task], selected, records)
            for i, ms in enumerate(TIMES):
                for j, seed in enumerate(SEEDS):
                    for row, p in zip(selected, probabilities[i, j], strict=True):
                        writer.writerow([task, row["file"], row["scene"], row["fold"],
                                         records[row["file"]]["variant"], seed, ms, float(p)])
            stats = audit[task]["stats"]
            tasks[task] = dict(labels=PAIR_LABELS[task], pairs=len(selected)//2, probe=scores,
                               no_contact=sum(records[r["file"]]["status"] == "no_contact"
                                              for r in selected),
                               warnings=stats["interpretation_warnings"], **curves[task])
            print(f"[VTLA] {task} full={100*scores[1000]['accuracy']:.1f}%")
    payload = dict(tasks=tasks, plot_seed=plot_seed, seeds=list(SEEDS), times=list(TIMES),
                   epochs=EPOCHS, hidden=HIDDEN, lr=LR, folds=FOLDS)
    write_json(out / "summary.json", payload)
    result = table(tasks)
    (out / "summary.txt").write_text(result, encoding="utf-8")
    (out / "report.html").write_text(report_html(dict(**payload, plots=plots)), encoding="utf-8")
    print(result)
    print(f"[VTLA] Offline report: {out / 'report.html'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("raw", "ae", "models", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--plot-seed", type=int, choices=SEEDS, default=0)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    run(args.raw, args.ae, args.models, args.out, args.plot_seed)


if __name__ == "__main__":
    main()
