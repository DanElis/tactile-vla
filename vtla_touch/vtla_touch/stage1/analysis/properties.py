"""Do held-out mixture winners consistently identify a physical variant?"""
import argparse
import json
from pathlib import Path

import numpy as np

from ..compare import FOLDS, HEADS, observations
from ..data import digest
from ..protocol import HORIZON, PAIR_LABELS, REV, SEEDS, TASKS, require
from ..run import write_json

METHODS = ("D", "E")
TRUTH = np.array([1, -1])  # paired axes are ordered as PAIR_LABELS[task]


def property_label(task, metadata):
    value = metadata[TASKS[task]]
    if task == "roughness_guided_regrasp":
        side = metadata["initial_grasp_side"]
        require({side, value} <= {"left", "right"}, "unknown regrasp side")
        return "rough" if side == value else "smooth"
    if task == "empty_can_selection":
        require(value in ("fanta", "pepsi"), "unknown empty can")
        return "light" if value == "fanta" else "heavy"
    require(value in PAIR_LABELS[task], "unknown physical variant")
    return value


def check_data(raw, audit, config):
    rows = observations(audit)
    require(config["rev"] == REV and config["episodes"] == rows and config["folds"] == FOLDS
            and config["seeds"] == list(SEEDS) and config["heads"] == HEADS
            and config["horizon"] == HORIZON and config["tau"] == 1, "wrong A-E design")
    records = {r["filename"]: r for task in TASKS for r in audit[task]["attempts"] if "group" in r}
    require(len(records) == len(rows), "duplicate episode filenames")
    for row in rows:
        task, filename = row["task"], row["file"]
        record = records[filename]
        require(filename == f"{task}-{row['scene']}-{record['variant']}.npz", "unexpected filename")
        # Read only metadata. Derive the first object's label independently of the filename.
        with np.load(raw / filename, allow_pickle=False) as data:
            meta = json.loads(str(data["metadata"]))
            label = property_label(task, meta)
            require(str(data["task"]) == task and int(data["seed"]) == row["scene"]
                    and str(data["revision"]) == REV and str(data["variant"]) == meta[TASKS[task]]
                    and label == str(data["first_variant"]) == record["variant"],
                    f"metadata mismatch in {filename}")
    return rows, records


def predictions(path, rows, records, k):
    with np.load(path, allow_pickle=False) as z:
        for field, key in (("files", "file"), ("scene", "scene"), ("task", "task")):
            require(z[field].tolist() == [r[key] for r in rows], f"{path}: wrong {field}")
        w, mu, sd, y = (z[key].astype(np.float64, copy=False)
                        for key in ("weights", "mu", "sigma", "y"))
        changed = z["top_changed"]
    n = len(rows)
    require(w.shape == (n, k) and mu.shape == sd.shape == (n, k, HORIZON, 6)
            and y.shape == (n, HORIZON, 6) and changed.shape == (n,), f"{path}: wrong shapes")
    require(all(np.isfinite(a).all() for a in (w, mu, sd, y)) and (sd > 0).all()
            and (w >= 0).all() and np.allclose(w.sum(1), 1), f"{path}: invalid forecast")
    for r, target in zip(rows, y, strict=True):
        require(digest(target.astype("f4")) == records[r["file"]]["trajectory"],
                f"{path}: wrong target for {r['file']}")
    return w, mu, sd, y, changed


def indices(rows, task, records):
    pairs = {}
    for i, row in enumerate(rows):
        if row["task"] == task:
            label = records[row["file"]]["variant"]
            pairs.setdefault(row["scene"], {})[label] = i
    scenes = sorted(pairs)
    require(2 <= len(scenes) <= 10, f"{task}: need 2–10 complete scenes in each fold")
    return scenes, np.array([[pairs[s][label] for label in PAIR_LABELS[task]] for s in scenes])


def assignments(w, mu, sd, y):
    """Inputs ordered [scene, physical variant, ...]. Output one winner per observation."""
    with np.errstate(divide="ignore"):
        prior = np.log(w)

    def posterior(target):
        z = (target[:, :, None] - mu) / sd
        # The Gaussian constant cancels between components. One component per trajectory.
        ll = -(np.log(sd) + 0.5 * z**2).sum(-1)
        return prior[..., None] + np.cumsum(ll, axis=-1)

    joint = posterior(y)
    winners = joint.argmax(2)
    # Score the other recorded trajectory under the SAME pre-close prediction.
    other = posterior(y[:, ::-1])[..., -1].argmax(2)
    return w.argmax(2), winners, other


def contrasts(winners, k):
    """Per-pair difference in component counts for class 0 versus class 1."""
    hot = np.eye(k, dtype=np.int64)[winners]
    return hot[:, 0] - hot[:, 1]


def leave_pair_out(delta):
    """Sign of the majority on OTHER scenes. Zero denotes unused or tied."""
    return np.sign(delta.sum(axis=0, keepdims=True) - delta)


def evaluate_pairs(w, mu, sd, y):
    before, timeline, other = assignments(w, mu, sd, y)
    after = timeline[..., -1]
    delta = contrasts(after, w.shape[-1])
    mapping = leave_pair_out(delta)
    i = np.arange(len(w))[:, None]
    pre = mapping[i, before]
    post = mapping[i, after]
    crossed = mapping[i, other]
    by_time = mapping[np.arange(len(w))[:, None, None], timeline]
    fixed = (post == TRUTH) & (crossed == -TRUTH)
    active = np.minimum(np.take_along_axis(w, after[..., None], axis=2),
                        np.take_along_axis(w, other[..., None], axis=2))[..., 0] > 0.05
    # Separately check the component centers without using widths or prior weights.
    nearest = np.square(mu - y[:, :, None]).mean(axis=(3, 4)).argmin(axis=2)
    center_map = leave_pair_out(contrasts(nearest, w.shape[-1]))

    # Unknown assignments get half credit, never pick a class using row order.
    def credit(pred, truth):
        return (1 + pred * truth) / 2

    post_hits = credit(post, TRUTH)
    stats = dict(
        prior=credit(pre, TRUTH).mean(1),
        post=post_hits.mean(1),
        class0=post_hits[:, 0], class1=post_hits[:, 1],
        unknown=(post == 0).mean(1),
        separated=(after[:, 0] != after[:, 1]).astype(float),
        both=(post == TRUTH).all(1).astype(float),
        fixed_both=fixed.mean(1),
        fixed_active=(fixed & active).mean(1),
        nearest=credit(center_map[i, nearest], TRUTH).mean(1),
        changed=(after != before).mean(1),
    )
    for t in range(6, HORIZON + 1, 6):
        stats[f"ms{t * 1000 // HORIZON}"] = credit(by_time[..., t - 1], TRUTH).mean(1)
    details = dict(prior=before.tolist(), post=after.tolist(), other=other.tolist(),
                   mapping=mapping.tolist(), prior_weights=w.tolist())
    return stats, delta, details


def permutation_mass(deltas):
    """Exact fold null for the sum of signed hits, re-learning every mapping after swaps."""
    # [seed, scene, component]. Use the SAME swap for each scene across all seeds.
    seeds, n, _ = deltas.shape
    require(2 <= n <= 10, "invalid scene count for exact enumeration")
    bits = (np.arange(2 ** n)[:, None] >> np.arange(n)) & 1
    swapped = (1 - 2 * bits)[:, None, :, None] * deltas[None]
    maps = np.sign(swapped.sum(2, keepdims=True) - swapped)
    scores = (swapped * maps).sum((1, 2, 3))
    radius = 2 * seeds * n
    counts = np.bincount(scores + radius, minlength=2 * radius + 1)
    return int(scores[0]), counts


def exact_test(by_fold):
    # At most 2^50 assignments. Convolve integer histograms instead of enumerating all.
    counts, observed = np.array([1], dtype=np.int64), 0
    require(sum(d.shape[1] for d in by_fold) <= 50, "too many pairs for integer histogram")
    for deltas in by_fold:
        score, mass = permutation_mass(deltas)
        counts = np.convolve(counts, mass)
        observed += score
    return float(counts[len(counts) // 2 + observed:].sum() / counts.sum())


def holm(results):
    ordered = sorted(results, key=lambda x: x["p"])
    adjusted = 0.
    for i, row in enumerate(ordered):
        adjusted = max(adjusted, min(1., (len(ordered) - i) * row["p"]))
        row["p_holm"] = adjusted


def aggregate(folds):
    # Pool scenes within each seed, never turn ten seeds into ten independent datasets.
    deltas = [np.stack([item[1] for item in fold]) for fold in folds]
    pooled = {}
    for key in folds[0][0][0]:
        pooled[key] = np.concatenate([
            np.stack([stats[key] for stats, _ in fold]) for fold in folds
        ], axis=1)
    per_seed = [{key: float(values[i].mean()) for key, values in pooled.items()}
                for i in range(len(SEEDS))]
    means = {key: float(values.mean()) for key, values in pooled.items()}
    return dict(pairs=pooled["post"].shape[1], mean=means, per_seed=per_seed,
                post_sd=float(pooled["post"].mean(1).std(ddof=1)), p=exact_test(deltas))


def table(results):
    lines = ["task model pairs pre% post% sd_pp unknown% split% both% fixedBoth% activeBoth% near% pHolm"]
    for task, methods in results.items():
        for method, row in methods.items():
            m = row["mean"]
            cols = [m["prior"], m["post"], row["post_sd"], m["unknown"], m["separated"],
                    m["both"], m["fixed_both"], m["fixed_active"], m["nearest"]]
            lines.append(f"{task} {method} {row['pairs']} " +
                         " ".join(f"{100*x:.1f}" for x in cols) + f" {row['p_holm']:.4g}")
    lines.append("Accuracy (%) from start of closing, with the same held-out pairs")
    lines.append("task model 0ms 100ms 200ms 300ms 400ms 500ms 600ms 700ms 800ms 900ms 1000ms")
    for task, methods in results.items():
        for method, row in methods.items():
            m = row["mean"]
            curve = [m["prior"]] + [m[f"ms{t}"] for t in range(100, 1001, 100)]
            lines.append(f"{task} {method} " + " ".join(f"{100*x:.1f}" for x in curve))
    lines.append("Check pre-close leakage, motion differences and no_contact counts")
    for task, methods in results.items():
        flags = methods["D"]["audit"]
        lines.append(f"{task} no_contact={flags['counts'].get('no_contact', 0)} " +
                     ", ".join(flags["interpretation_warnings"]))
    return "\n".join(lines) + "\n"


def analyze(raw, ae, models, out):
    audit = json.loads((ae / "audit.json").read_text())
    config = json.loads((models / "design.json").read_text())
    require(config == json.loads((ae / "design.json").read_text()), "A-E manifest mismatch")
    rows, records = check_data(raw, audit, config)
    print(f"[VTLA] Validated {len(rows)} episodes from A-E")
    results = {task: {} for task in TASKS}
    for method in METHODS:
        k = HEADS[method]["k"]
        grouped = {task: [] for task in TASKS}
        for fold in range(FOLDS):
            selected = [r for r in rows if r["fold"] == fold]
            pairs = {task: indices(selected, task, records) for task in TASKS}
            for task in TASKS:
                grouped[task].append([])
            details = []
            for seed in SEEDS:
                path = models / f"fold{fold}-seed{seed}-{method}.npz"
                w, mu, sd, y, changed = predictions(path, selected, records, k)
                for task, (scenes, idx) in pairs.items():
                    stats, delta, info = evaluate_pairs(w[idx], mu[idx], sd[idx], y[idx])
                    observed = np.not_equal(info["prior"], info["post"])
                    require(np.array_equal(changed[idx], observed), f"{path}: TopChanged mismatch")
                    grouped[task][-1].append((stats, delta))
                    details.append(dict(task=task, seed=seed, scenes=scenes, labels=PAIR_LABELS[task],
                                        **info))
            write_json(out / f"fold{fold}-{method}.json", details)
            print(f"[VTLA] {method} fold={fold} seeds={len(SEEDS)} checked")
        for task in TASKS:
            result = aggregate(grouped[task])
            result.update(labels=PAIR_LABELS[task], audit=audit[task]["stats"])
            results[task][method] = result
    holm([row for methods in results.values() for row in methods.values()])
    write_json(out / "summary.json", dict(
        tasks=results, seeds=list(SEEDS), folds=FOLDS, primary="post",
        mapping="leave one complete pair out within each task, model, fold and seed",
        null="exact within-pair swaps shared across seeds, Holm over ten comparisons",
        baseline=0.5, unknown_credit=0.5))
    result = table(results)
    (out / "summary.txt").write_text(result, encoding="utf-8")
    print(result)
    print(f"[VTLA] Stage 1 diagnostics complete. See {out / 'summary.txt'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("raw", "ae", "models", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    analyze(args.raw, args.ae, args.models, args.out)


if __name__ == "__main__":
    main()
