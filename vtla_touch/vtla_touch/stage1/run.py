"""Server entry point. One fixed experiment, two task holdouts, paired seeds."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ..losses import loss_touch
from .data import load
from .model import Forecaster
from .protocol import HELD_OUT, HORIZON, REV, SEEDS, require
from .scores import peak, score

EPOCHS, BATCH, LR = 60, 32, 0.0005
# Student t, two-sided 95% interval with 9 degrees of freedom.
T_CRITICAL = 2.2621571628540993


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def split(dataset, held):
    parts = [d for name, d in dataset.items() if name != held]
    train = {k: torch.cat([d[k] for d in parts]) for k in parts[0]}
    y = train["y"]
    offset = y.mean((0, 1))
    scale = y.std((0, 1), correction=0).clamp_min(1e-4)
    threshold = torch.quantile(peak(y.double()), 0.5)
    return train, dataset[held], offset, scale, threshold


def inputs(data, offset, scale):
    return dict(rgb=data["rgb"], tokens=data["tokens"], age=data["age"], mask=data["mask"],
                hist=((data["hist"] - offset) / scale).masked_fill(~data["mask"][..., None], 0))


def fit(train, offset, scale, k, seed):
    torch.manual_seed(seed)
    model = Forecaster(k).to(offset.device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR)
    generator = torch.Generator(device=offset.device).manual_seed(seed)
    features = inputs(train, offset, scale)
    target = (train["y"] - offset) / scale
    valid = torch.ones_like(target[..., 0], dtype=torch.bool)
    for epoch in range(EPOCHS):
        order = torch.randperm(len(target), generator=generator, device=offset.device)
        total = offset.new_zeros(())
        for idx in order.split(BATCH):
            params = model(**{name: v[idx] for name, v in features.items()})
            # Sum within a trajectory first. Normalize only the final scalar loss.
            loss = loss_touch(target[idx], valid[idx], *params, tau=1.0) / (6 * HORIZON)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            total += loss.detach() * len(idx)
        if epoch in (0, EPOCHS - 1):
            print(f"[VTLA] seed={seed} k={k} epoch={epoch+1} train_nll_z={total.item()/len(order):.5f}")
    return model.eval()


@torch.no_grad()
def evaluate(model, test, offset, scale, threshold, ids, path, seed):
    logp, mu, sigma = model(**inputs(test, offset, scale))
    mu, sigma = mu * scale + offset, sigma * scale
    generator = torch.Generator(device=offset.device).manual_seed(10000 + seed)
    values, grids = score(test["y"], logp, mu, sigma, scale, threshold, generator)
    arrays = dict(weights=logp.exp(), mu=mu, sigma=sigma, y=test["y"], **values,
                  **{"grid_" + k: v for k, v in grids.items()})
    require(all(torch.isfinite(x).all().item() for x in arrays.values()), "nonfinite scores")
    np.savez_compressed(path, episode_seed=ids,
                        **{key: x.cpu().numpy() for key, x in arrays.items()})
    return {key: x.mean().item() for key, x in values.items()}, values["nll"].cpu().numpy()


def summary(results):
    require(set(results) == set(HELD_OUT), "missing holdout")
    tasks, differences = {}, []
    for task, rows in results.items():
        require([r["seed"] for r in rows] == list(SEEDS), "incomplete seed pairs")
        delta = [r["k6"]["nll"] - r["k1"]["nll"] for r in rows]
        differences.append(delta)
        stats = {k: {m: float(np.mean([r[k][m] for r in rows])) for m in rows[0][k]}
                 for k in ("k1", "k6")}
        coverage = stats["k6"]["coverage90"]
        passed = bool(np.mean(delta) < 0 and 0.85 <= coverage <= 0.95)
        tasks[task] = dict(**stats, delta=float(np.mean(delta)), paired=delta,
                           event_constant=stats["k6"]["event"] in (0, 1), passed=passed)
    paired = np.mean(differences, axis=0)
    mean, sd = float(paired.mean()), float(paired.std(ddof=1))
    half = T_CRITICAL * sd / len(SEEDS) ** 0.5
    passed = mean + half < 0 and all(t["passed"] for t in tasks.values())
    return dict(verdict="PASS" if passed else "FAIL", delta=mean, sd=sd,
                ci95=[mean - half, mean + half], paired=paired.tolist(), tasks=tasks)


def experiment(dataset, audit, out, store):
    require(torch.cuda.is_available(), "CUDA required on training server")
    store.mkdir(parents=True, exist_ok=False)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    write_json(out / "design.json", dict(rev=REV, torch=torch.__version__, gpu=torch.cuda.get_device_name(),
               epochs=EPOCHS, batch=BATCH, lr=LR, seeds=list(SEEDS), holdouts=HELD_OUT,
               coverage90=[0.85, 0.95], tau=1.0, k=[1, 6]))
    results, spread = {}, {}
    for held in HELD_OUT:
        valid = [r for r in audit[held]["attempts"] if "group" in r]
        ids = [r["seed"] for r in valid]
        groups = np.array([r["group"] for r in valid])
        train, test, offset, scale, threshold = split(dataset, held)
        print(f"[VTLA] held={held} train={len(train['y'])} test={len(ids)} threshold={threshold.item()}")
        train = {k: v.cuda() for k, v in train.items()}
        test = {k: v.cuda() for k, v in test.items()}
        offset, scale, threshold = offset.cuda(), scale.cuda(), threshold.cuda()
        rows, deltas = [], []
        for seed in SEEDS:
            row = dict(seed=seed, threshold=threshold.item())
            nll = {}
            for k in (1, 6):
                prefix = store / f"{held}-{seed}-k{k}"
                model = fit(train, offset, scale, k, seed)
                torch.save(dict(model=model.state_dict(), offset=offset, scale=scale,
                                k=k, seed=seed, held=held), prefix.with_suffix(".pt"))
                row[f"k{k}"], nll[k] = evaluate(model, test, offset, scale, threshold,
                                               ids, prefix.with_suffix(".npz"), seed)
            rows.append(row)
            deltas.append(nll[6] - nll[1])
            write_json(out / f"{held}.json", rows)
        results[held] = rows
        diff = np.mean(deltas, 0)
        by_group = [float(diff[groups == g].mean()) for g in np.unique(groups)]
        spread[held] = dict(groups=len(by_group), delta_by_input=by_group,
                            sd=float(np.std(by_group, ddof=1)) if len(by_group) > 1 else None)
    report = summary(results)
    report["input_groups"] = spread
    for name, result in report["tasks"].items():
        warnings = list(audit[name]["stats"]["interpretation_warnings"])
        if result["k6"]["matched_nll"] <= result["k6"]["nll"]:
            warnings.append("moment-matched Gaussian scores at least as well")
        if result["event_constant"]:
            warnings.append("constant event")
        result["interpretation_warnings"] = warnings
    write_json(out / "summary.json", report)
    print(f"[VTLA] {report['verdict']} delta={report['delta']} 95% CI={report['ci95']}")
    for name, data in report["tasks"].items():
        print(f"[VTLA] {name} delta={data['delta']} coverage90={data['k6']['coverage90']} "
              f"constant_event={data['event_constant']} passed={data['passed']}")
    print("[VTLA] Stage 1 complete. Stop for review.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["pilot", "audit", "train"])
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--store", type=Path)
    args = parser.parse_args()
    dataset, audit = load(args.root, args.out, args.mode == "pilot")
    if args.mode == "train":
        require(args.store is not None, "provide --store")
        experiment(dataset, audit, args.out, args.store)


if __name__ == "__main__":
    main()
