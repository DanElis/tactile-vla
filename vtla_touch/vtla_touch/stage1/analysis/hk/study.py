"""Additional preregistered comparison for T. Only B-time is fitted here."""
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from ... import compare, run
from ...protocol import PAIR_LABELS, SEEDS, TASKS, require
from .. import alarms, fg, hl, mr, properties, replay, sequential as seq, solo, sweep, verify_pairs

# (training plan, head). B-time uses H's target scaling, optimizer and likelihood.
MODELS = {"B-time": ("H", "B"), "K2": ("K", "D"), "H2": ("H", "D"),
          "K6": ("K", "E"), "H6": ("H", "E"), "B": ("", "B")}
PRIMARY = "K2"
TOTAL = len(TASKS)*len(solo.FOLDS)*len(SEEDS)


def archive(root, key, task, fold, seed):
    plan, head = MODELS[key]
    group = "queue-hk" if key == "B-time" else ("hl" if plan else "solo")
    return sweep.path_for(root, group, plan, task, fold, seed, head)


def pin(path, config):
    if path.exists():
        require(sweep.read(path) == config, f"changed design or data: {path}")
    else:
        run.write_json(path, config)


def design(root, dataset, rows):
    config = compare.design(dataset, rows)
    original = sweep.read(root/"external/stage1/hl-v1/models/design.json")
    for module in (solo, properties, fg, hl):
        src = Path(module.__file__)
        config["sources"][src.name] = replay.checksum(src)
    for k in ("rev", "dataset", "episodes", "seeds", "folds", "epochs", "lr", "batch", "tau", "sources"):
        require(config[k] == original[k], f"H-L mismatch: {k}")
    require(original["plans"] == hl.PLANS and original["warmup"] == hl.WARMUP and
            original["end_temperature"] == hl.END_TEMP, "H-L schedule mismatch")
    config.update(primary=PRIMARY+" minus B-time, new T pairs", models={k: list(v) for k, v in MODELS.items()},
                  paired_unit="seed x scene, variants and folds averaged within cell",
                  training="B-time on historical train folds only", target_stats="H",
                  mapping="training responsibilities", evaluation_tau=1, replay=replay.plan())
    return config


class Progress:
    def __init__(self, out, phase, total):
        self.path = out/"progress.json"
        self.phase, self.total = phase, total
        self.start, self.done, self.fresh = monotonic(), 0, 0

    def step(self, key, task, fold, seed, cached):
        self.done += 1
        self.fresh += int(not cached)
        eta = (monotonic()-self.start)*(self.total-self.done)/self.fresh/60 if self.fresh else None
        run.write_json(self.path, dict(phase=self.phase, completed=self.done, total=self.total,
                                       model=key, task=task, fold=fold, seed=seed, eta_minutes=eta))
        if self.done % 10 == 0:
            print(f"[VTLA] {self.phase} {self.done}/{self.total} {task} {key} fold={fold} seed={seed}")


def train(root, out, old):
    dataset, rows, records = old
    progress = Progress(out, "train", TOTAL)
    results, deltas = {}, {k: [] for k in MODELS if k != "B-time"}
    for task in TASKS:
        blocks = {k: [] for k in MODELS}
        for fold in solo.FOLDS:
            selected, train_set, test_set, offset, scale, threshold = solo.split_task(task, dataset[task], rows, fold)
            center, spread = hl.target_stats("H", train_set["y"], offset, scale)
            batch = (sweep.cuda(train_set), sweep.cuda(test_set), offset.cuda(), scale.cuda(),
                     threshold.cuda(), center.cuda(), spread.cuda())
            folder = archive(root, "B-time", task, fold, 0).parent
            folder.mkdir(parents=True, exist_ok=True)
            local = {k: [] for k in MODELS}
            for seed in SEEDS:
                _, cached = hl.run_one(folder, "B", seed, fold, selected, batch, "H")
                for key, (_, head) in MODELS.items():
                    path = archive(root, key, task, fold, seed)
                    properties.predictions(path, selected, records, compare.HEADS[head]["k"])
                    with np.load(path) as z:
                        local[key].append(np.stack([z[k] for k in ("nll", "energy", "coverage90")], 1))
                progress.step("B-time", task, fold, seed, cached)
            for key, values in local.items():
                blocks[key].append(np.stack(values))
        # Historical OOF scenes occur in exactly one test fold each.
        per_seed = {k: np.concatenate(v, axis=1).mean(1) for k, v in blocks.items()}
        results[task] = {k: dict(zip(("nll", "energy", "coverage90"), v.mean(0).tolist()))
                         for k, v in per_seed.items()}
        for k in deltas:
            diff = per_seed[k][:, 0]-per_seed["B-time"][:, 0]
            deltas[k].append(diff)
            results[task][k]["vs_B_time"] = compare.paired_interval(diff)
        run.write_json(out/"historical.partial.json", results)
    results["macro_vs_B_time"] = {k: compare.paired_interval(np.mean(v, 0)) for k, v in deltas.items()}
    run.write_json(out/"historical.json", results)
    print("[VTLA] Historical NLL differences vs B-time", results["macro_vs_B_time"])


def check_pairs(task, rows):
    expected = list(PAIR_LABELS[task])
    require(len(rows) >= 4 and len(rows) % 2 == 0, "missing pairs")
    seen = set()
    for a, b in zip(rows[::2], rows[1::2], strict=True):
        require(a["scene"] == b["scene"] and a["scene"] not in seen and
                [a["label"], b["label"]] == expected, "misaligned T pairs")
        seen.add(a["scene"])


def check_stats(path, center, spread):
    state = torch.load(path, weights_only=True, map_location="cpu")
    require(torch.equal(state["center"], center) and torch.equal(state["spread"], spread),
            f"training-only time normalization mismatch: {path}")


def score(root, store, key, task, fold, seed, train_set, test, labels, stats, scene_ids):
    offset, scale, threshold, center, spread = stats
    plan, method = MODELS[key]
    path = archive(root, key, task, fold, seed)
    checkpoint = path.with_suffix(".pt")
    digest = replay.checksum(checkpoint)
    dest = store/"forecasts"/task/key/path.name
    if dest.exists():
        with np.load(dest) as z:
            require(str(z["_checkpoint"]) == digest and np.array_equal(z["_scenes"], scene_ids),
                    f"stale cached result: {dest}")
            return {k: z[k] for k in z.files if not k.startswith("_")}, True
    if plan:
        check_stats(checkpoint, center, spread)
    model = sweep.restore(path, plan, task, method, seed, fold, offset, scale)
    # Fit the physical label map solely on the historical training split.
    probs = seq.mapping(sweep.distribution(model, train_set, offset, scale), labels)
    arrays, metrics = compare.predict(model, test, offset.cuda(), scale.cuda(), threshold.cuda(), seed)
    params = tuple(arrays[k] for k in ("weights", "mu", "sigma", "y"))
    values, posterior, surprise = seq.curves(params, scale, seed)
    require(np.allclose(values["updated"][:, 4], metrics["second_cond_nll"], atol=1e-7, rtol=1e-6)
            and np.allclose(values["nll"], metrics["nll"], atol=1e-7, rtol=1e-6), "NLL mismatch")
    values.update(seq.physical(params, posterior, probs))
    for k in ("energy", "coverage90", "width90", "top_probability"):
        values[k] = metrics[k]
    if key == "B-time":
        with np.load(path) as z:
            reference = np.abs(z["y"]-z["mu"][:, 0]).mean(2)
        values.update(alarms.single(params, reference))
    if method != "B":
        values["surprise"] = surprise
    sweep.save(dest, _checkpoint=digest, _scenes=scene_ids, _map=probs, _posterior=posterior,
               _weights=params[0], _mu=params[1], _sigma=params[2], _y=params[3], **values)
    return values, False


def combine(folds):
    # The same T scenes were seen by every frozen fold. Average metrics, never component IDs.
    require(len(folds) == len(solo.FOLDS) and all(len(f) == len(SEEDS) for f in folds),
            "missing folds or seeds")
    values = {k: np.mean([[r[k] for r in f] for f in folds], axis=0) for k in folds[0][0]}
    signals = {k: values.pop(k) for k in ("absolute", "standardized", "kde", "surprise") if k in values}
    return {k: x.reshape(len(SEEDS), -1, 2, *x.shape[2:]) for k, x in values.items()}, signals


def task_scores(root, store, old, task, test, rows, progress):
    dataset, original, records = old
    check_pairs(task, rows)
    scenes = [r["scene"] for r in rows]
    folds = {k: [] for k in MODELS}
    for fold in solo.FOLDS:
        _, train_set, _, offset, scale, threshold = solo.split_task(task, dataset[task], original, fold)
        stats = offset, scale, threshold, *hl.target_stats("H", train_set["y"], offset, scale)
        labels = mr.training_labels(task, fold, original, records).numpy()
        train_set = sweep.cuda(train_set)
        for key in MODELS:
            block = []
            for seed in SEEDS:
                values, cached = score(root, store, key, task, fold, seed, train_set, test,
                                       labels, stats, scenes)
                block.append(values)
                progress.step(key, task, fold, seed, cached)
            folds[key].append(block)
    return {k: combine(v) for k, v in folds.items()}


def contrasts(matrices):
    base = matrices["B-time"]
    result = {}
    for key, v in matrices.items():
        if key == "B-time":
            continue
        result[key] = dict(nll=v["nll"]-base["nll"], energy=v["energy"]-base["energy"],
                           suffix500=v["updated"][..., 4]-base["updated"][..., 4],
                           update500=v["delta"][..., 4], gaussian500=v["vs_gaussian"][..., 4])
        if key in ("K2", "K6"):
            result[key]["vs_H_nll"] = v["nll"] - matrices["H"+key[1:]]["nll"]
    return {k: {m: x.mean(2) for m, x in scores.items()} for k, scores in result.items()}


def decision(interval, tasks):
    return "PASS" if (interval["ci95"][1] < 0 and
                      all(delta < 0 and .85 <= coverage <= .95 for delta, coverage in tasks)) else "FAIL"


def report_text(results):
    lines = ["task model pairs NLL delta_vs_Btime Energy Cov90 Width90_N ActiveK TopProb "
             "Pre% Post500% Post1000% ActiveBoth% Brier500 update500"]
    for task in TASKS:
        if task not in results:
            continue
        r = results[task]
        for key in MODELS:
            v = r[key]
            values = [v["nll"], v["nll"]-r["B-time"]["nll"], v["energy"], v["coverage90"],
                      v["width90"], v["active"], v["top_probability"],
                      *(100*v["accuracy"][i] for i in (0, 5, 10)), 100*v["active_both"],
                      v["brier"][5], v["delta"][4]]
            lines.append(f"{task} {key} {r['pairs']} " + " ".join(f"{n:.6g}" for n in values))
        a = r["audit"]
        lines.append(f"Check {task} excluded={a['excluded']} no_contact={a['no_contact']} {a['warnings']}")
    for key, contrasts_by_name in results.get("macro", {}).items():
        for name, row in contrasts_by_name.items():
            lines.append(f"{key} {name} mean={row['mean']:.6g} CI95={row['ci95']}")
        if key != "B":
            lines.append(f"{key} vs_B_time={results['verdict'][key]}")
    if "verdict" in results:
        lines.append(f"Primary {PRIMARY} vs B-time {results['verdict'][PRIMARY]}")
    return "\n".join(lines)+"\n"


def evaluate(root, out, store, old):
    raw = root/"external/stage1/queue-v1/raw"
    spec = replay.plan()
    require((raw/"design.json").is_file() and sweep.read(raw/"design.json") == spec, "missing T design")
    pairs = [raw/(replay.key(row)+".json") for row in spec["rows"] if row["block"] >= 0]
    missing = [p for p in pairs if not p.is_file()]
    require(not missing, f"T missing {len(missing)} of {len(pairs)} pairs. Resume parent, then rerun this job.")
    pin(store/"T-inputs.json", {p.name: replay.checksum(p) for p in pairs})
    results, contrasts_by_task, events = {}, {}, {}
    progress = Progress(out, "evaluate", TOTAL*len(MODELS))
    for task in TASKS:
        test, rows, audit = verify_pairs.load_task(raw, task, out)
        scored = task_scores(root, store, old, task, test, rows, progress)
        matrices = {k: v[0] for k, v in scored.items()}
        events[task] = rows, {k: v[1] for k, v in scored.items()}
        results[task] = {k: sweep.summarize(v) for k, v in matrices.items()}
        contrasts_by_task[task] = contrasts(matrices)
        intervals = {k: {m: seq.paired_bootstrap([x]) for m, x in v.items()}
                     for k, v in contrasts_by_task[task].items()}
        results[task].update(audit=audit, pairs=len(rows)//2, comparisons=intervals)
        run.write_json(out/"partial.json", results)
        (out/"partial.txt").write_text(report_text(results))
    results["macro"], results["verdict"] = {}, {}
    for key, scores in contrasts_by_task[next(iter(TASKS))].items():
        macro = {m: seq.paired_bootstrap([contrasts_by_task[t][key][m] for t in TASKS]) for m in scores}
        results["macro"][key] = macro
        if key != "B":
            results["verdict"][key] = decision(macro["nll"], [
                (contrasts_by_task[t][key]["nll"].mean(), results[t][key]["coverage90"]) for t in TASKS])
    run.write_json(out/"summary.json", results)
    text = report_text(results)
    (out/"summary.txt").write_text(text)
    print(text)
    for key, (_, head) in MODELS.items():
        if head != "B":
            alarms_by_task = {t: (rows, {**signals["B-time"], **signals[key]})
                              for t, (rows, signals) in events.items()}
            run.write_json(out/f"U-{key}.json", alarms.evaluate(alarms_by_task))


def main(mode):
    root = Path.cwd()
    out, store = root/"runs/ovt_queue_hk_v1", root/"external/stage1/queue-hk-v1"
    require(torch.cuda.is_available(), "CUDA required on training server")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    old = sweep.load_inputs(root, out)
    config = design(root, old[0], old[1])
    pin(store/"design.json", config)
    run.write_json(out/"design.json", config)
    if mode == "train":
        train(root, out, old)
    else:
        evaluate(root, out, store, old)
