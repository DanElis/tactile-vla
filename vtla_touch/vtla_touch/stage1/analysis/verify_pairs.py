"""Confirm frozen single-task forecasts on new common-action pairs."""
import json

import numpy as np
import torch

from .. import data, run
from ..protocol import HZ, PAIR_LABELS, SEEDS, TASKS, require, validate, window
from ..scores import quantile
from . import alarms, mr, properties, replay, sequential as seq, solo, sweep

MODELS = {"B": ("solo", "", "B"), "G60": ("fg", "G60", "E"), "Q": ("mr", "Q", "E")}


def load_task(folder, task, out):
    rows, samples, motion = [], [], []
    for row in replay.plan()["rows"]:
        if row["block"] < 0 or row["task"] != task:
            continue
        require(replay.complete(folder, row), "missing replay")
        seed = row["seed"]
        pair, candidates = [], []
        for label in PAIR_LABELS[task]:
            path = folder/f"{replay.key(row)}-{label}.npz"
            with np.load(path) as z:
                r = dict(z)
            status = validate(r, task, seed)
            require(properties.property_label(task, json.loads(str(r["metadata"]))) ==
                    str(r["first_variant"]) == label, "variant mismatch")
            pair.append((r, status))
            entry = dict(scene=seed, label=label, status=status, expert=bool(r["expert"]),
                         success=bool(r["success"]), validation=row["block"] < 2,
                         steps=len(r["full_commands"]), kind="excluded")
            rows.append(entry)
            if status not in ("ok", "no_contact"):
                continue
            c = int(r["rgb_tick"])
            hit = np.flatnonzero(r["fractured"])
            onset = int(hit[0]+1-c) if len(hit) else None
            lifts = np.flatnonzero(r["ee_z"][c-1:] - r["ee_z"][c-1] >= .001)
            entry.update(onset=onset, lift_ms=float(lifts[0]*1000/HZ) if len(lifts) else None)
            hist, age, mask, target = window(r)
            text = torch.tensor([b+1 for b in str(r["instruction"]).encode()], dtype=torch.long)
            require(0 < len(text) <= 256, "invalid instruction")
            candidates.append(dict(rgb=data.rgb_pair(r), tokens=torch.nn.functional.pad(text, (0, 256-len(text))),
                                   hist=torch.from_numpy(hist), age=torch.from_numpy(age),
                                   mask=torch.from_numpy(mask), y=torch.from_numpy(target)))
        if len(candidates) != 2:
            continue
        check = replay.compare(pair)
        require(all(check[k] for k in ("timing_equal", "model_text_equal", "approach_equal", "window_equal")),
                "invalid common command")
        for (r, _), entry in zip(pair, rows[-2:]):
            entry["kind"] = "unlabeled"
            if entry["onset"] is not None and 1 <= entry["onset"] <= 96:
                entry["kind"] = "event"
            if entry["onset"] is None and entry["success"] and entry["status"] == "ok":
                entry["kind"] = "normal"
            motion.append(r["actions"][-120:])
        samples.extend(candidates)
    run.write_json(out/f"{task}-attempts.json", rows)
    valid = [r for r in rows if r["kind"] != "excluded"]
    require(len(valid) >= 4, "insufficient complete scenes")
    batch = {k: torch.stack([x[k] for x in samples]) for k in samples[0]}
    labels, groups = [r["label"] for r in valid], [r["scene"] for r in valid]
    checks = {k: data.probe(x, labels, groups) for k, x in
              (("rgb", batch["rgb"].numpy()), ("history", batch["hist"].numpy()),
               ("commands", np.stack(motion)), ("text", batch["tokens"].numpy()))}
    checks["warnings"] = [k for k, v in checks.items() if not v or v["accuracy"] > v["majority"]]
    checks["excluded"] = len(rows)-len(valid)
    checks["no_contact"] = sum(r["status"] == "no_contact" for r in valid)
    checks["success_counts"] = {role: sum(r["success"] for r in rows if r["expert"] == flag)
                                for role, flag in (("expert", True), ("replay", False))}
    return sweep.cuda(batch), valid, checks


def score_model(root, store, old, task, test, rows, key):
    dataset, original, records = old
    group, plan, method = MODELS[key]
    blocks = []
    for fold in solo.FOLDS:
        _, train, _, offset, scale, _ = solo.split_task(task, dataset[task], original, fold)
        labels = mr.training_labels(task, fold, original, records).numpy()
        train = sweep.cuda(train)
        all_seeds = []
        for seed in SEEDS:
            path = sweep.path_for(root, group, plan, task, fold, seed, method)
            dest = store/"T"/task/key/path.name
            model = sweep.restore(path, plan, task, method, seed, fold, offset, scale)
            probs = seq.mapping(sweep.distribution(model, train, offset, scale), labels)
            params = sweep.distribution(model, test, offset, scale)
            w, mu, sd, y = params
            scores, post, surprise = seq.curves(params, scale, seed)
            scores.update(seq.physical(params, post, probs))
            a, b, c, d = (torch.from_numpy(v).cuda() for v in params)
            lo, hi = (quantile(q, a.log(), b, c) for q in (.05, .95))
            scores["coverage90"] = ((lo <= d) & (hi >= d)).double().mean((1, 2)).cpu().numpy()
            scores["width90"] = (hi-lo).mean((1, 2)).cpu().numpy()
            if key == "B":
                with np.load(path) as z:
                    ref = np.abs(z["y"]-z["mu"][:, 0]).mean(2)
                scores.update(alarms.single(params, ref))
            if key == "G60":
                scores["surprise"] = surprise
            sweep.save(dest, weights=w, mu=mu, sigma=sd, y=y, posterior=post, mapping=probs,
                       scenes=[r["scene"] for r in rows], **scores)
            all_seeds.append(scores)
        blocks.append({k: np.stack([s[k] for s in all_seeds]) for k in all_seeds[0]})
    # Average scores within each scene/seed, never treat folds as extra observations.
    values = {k: np.mean([b[k] for b in blocks], axis=0) for k in blocks[0]}
    alarms_by_seed = {k: values.pop(k) for k in ("absolute", "standardized", "kde", "surprise") if k in values}
    # Recompute calibration of the fold-averaged probability.
    p = values["probability"]
    values["ensemble_brier"] = (p-np.arange(len(rows))[None, :, None] % 2)**2
    reshaped = {k: v.reshape(len(SEEDS), -1, 2, *v.shape[2:]) for k, v in values.items()}
    return sweep.summarize(reshaped), reshaped, alarms_by_seed


def evaluate(root, out, store, old):
    results, alarm_inputs, missing = {}, {}, []
    comparisons = {k: [] for k in ("updated_minus_fixed", "updated_minus_gaussian", "G60_minus_B", "G60_minus_Q")}
    for task in TASKS:
        test, rows, checks = load_task(store/"raw", task, out)
        results[task] = dict(audit=checks)
        events, matrices = {}, {}
        for key in MODELS:
            if key == "Q" and not sweep.path_for(root, "mr", "Q", task, 0, 0, "E").exists():
                missing.append(task+" Q")
                continue
            report, matrices[key], scores = score_model(root, store, old, task, test, rows, key)
            events.update(scores)
            results[task][key] = report
            print(f"[VTLA] T {task} {key} pairs={len(rows)//2} activeBoth={report['active_both']:.4g} "
                  f"delta500={report['delta'][4]:.6g} warnings={checks['warnings']}")
            run.write_json(out/"partial.json", results)
        alarm_inputs[task] = rows, events
        for name, k in (("updated_minus_fixed", "delta"), ("updated_minus_gaussian", "vs_gaussian")):
            comparisons[name].append(matrices["G60"][k].mean(2)[:, :, 4])
        for key in ("B", "Q"):
            if key in matrices:
                diff = matrices["G60"]["nll"] - matrices[key]["nll"]
                comparisons["G60_minus_"+key].append(diff.mean(2))
    results["macro"] = {k: seq.paired_bootstrap(v) for k, v in comparisons.items() if len(v) == len(TASKS)}
    results["missing"] = missing
    run.write_json(out/"summary.json", results)
    u = alarms.evaluate(alarm_inputs)
    run.write_json(out/"U.json", u)
    print(f"[VTLA] T {results['macro']} U {u['surprise'][0]['pooled']}")
    require(not missing, f"incomplete Q {missing}")
