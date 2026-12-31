"""Build an in-memory whitelist of tensors. No expert metadata in model.forward."""
from collections import Counter
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .protocol import HZ, PAIR_LABELS, TASKS, VIEWS, attempts, paired_seeds, require, validate, window
from .randomization import SCENES, layout


def digest(*arrays):
    key = hashlib.sha256()
    for x in arrays:
        key.update(str(x.shape).encode())
        key.update(x.tobytes())
    return key.hexdigest()


def rgb_pair(record):
    images = []
    for view in VIEWS:
        image = torch.from_numpy(record[view]).permute(2, 0, 1).float() / 255
        images.append(F.interpolate(image[None], (72, 96), mode="bilinear",
                                    align_corners=False, antialias=True)[0])
    return torch.stack(images)


def probe(x, labels, groups):
    """Leave a complete group out. Compare nearest centroid and training majority."""
    y = np.asarray(labels)
    classes, group_ids = np.unique(y), np.unique(groups)
    if len(classes) < 2 or len(group_ids) < 2:
        return None
    # Compute squared distances from the Gram matrix to avoid repeated RGB passes.
    x = x.reshape(len(y), -1).astype(float)
    x -= x[0].copy()
    gram = x @ x.T
    hits = baseline = 0
    for group in group_ids:
        test = np.asarray(groups) == group
        w = (classes[:, None] == y[None, :]) & ~test
        count = w.sum(1)
        if count.min() == 0:
            return None
        weights = w / count[:, None]
        dist = (weights @ gram * weights).sum(1) - 2 * gram[test] @ weights.T
        hits += (classes[dist.argmin(1)] == y[test]).sum()
        baseline += (classes[count.argmax()] == y[test]).sum()
    return dict(accuracy=float(hits / len(y)), majority=float(baseline / len(y)))


def differences(rows, key):
    """Do the sets of exact command sequences differ between variants?"""
    groups = {}
    for row in rows:
        groups.setdefault(row["variant"], set()).add(row[key])
    sets = list(groups.values())
    return None if len(sets) < 2 else any(s != sets[0] for s in sets[1:])


def audit_task(rows, tensors):
    used = [r for r in rows if "group" in r]
    stats = dict(counts=dict(Counter(r["status"] for r in rows)),
                 variants=dict(Counter(r["variant"] for r in rows)))
    if not used:
        return stats
    for key in ("group", "trajectory", "approach", "motion"):
        stats[key + "_unique"] = len(set(r[key] for r in used))
    labels = [r["variant"] for r in used]
    groups = [r.get("scene", r["group"]) for r in used]
    if "scene" in used[0]:
        stats["complete_pairs"] = len(set(groups))
        for key in ("approach", "motion"):
            stats[key + "_differs"] = any(a[key] != b[key] for a, b in zip(used[::2], used[1::2]))
        if "expert_success" in rows[0]:
            stats["expert_successes"] = sum(r["expert_success"] for r in rows)
    stats["valid_variants"] = dict(Counter(labels))
    if "scene" not in used[0]:
        stats["approach_differs"] = differences(used, "approach")
        stats["motion_differs"] = differences(used, "motion")
    stats["rgb_probe"] = probe(tensors["rgb"].numpy(), labels, groups)
    history = torch.cat([tensors["hist"], tensors["age"][:, :, None],
                         tensors["mask"][:, :, None].float()], -1)
    stats["history_probe"] = probe(history.numpy(), labels, groups)
    stats["lift_in_window"] = sum(r["lift_ms"] is not None for r in used)
    stats["normal_peak_N"] = [min(r["peak_N"] for r in used), max(r["peak_N"] for r in used)]
    stats["zero_fraction"] = float((tensors["y"] == 0).float().mean())
    stats["interpretation_warnings"] = []
    for key in ("rgb_probe", "history_probe"):
        check = stats[key]
        if check is None:
            stats["interpretation_warnings"].append(f"{key}: insufficient groups/classes")
        elif check["accuracy"] > check["majority"]:
            stats["interpretation_warnings"].append(f"{key}: beats majority")
    for key in ("approach_differs", "motion_differs"):
        if stats[key]:
            stats["interpretation_warnings"].append(key)
    if stats["trajectory_unique"] < 2:
        stats["interpretation_warnings"].append("constant target")
    return stats


def records(root, name, pilot, paired, block):
    if not paired:
        for task, seed in attempts(pilot):
            if task == name:
                yield seed, None, root / f"{seed:03}.npz"
        return
    for seed in (SCENES if pilot else paired_seeds(name, block)):
        for label in PAIR_LABELS[name]:
            yield seed, label, root / f"{name}-{seed}-{label}.npz"


def keep_pairs(rows, samples):
    by_seed = Counter(r["seed"] for r in rows if "group" in r)
    kept = []
    for r, sample in zip((row for row in rows if "group" in row), samples, strict=True):
        if by_seed[r["seed"]] == 2:
            kept.append(sample)
        else:
            del r["group"]
            r["excluded"] = "incomplete pair"
    return kept


def load(root: Path, out: Path, pilot=False, *, paired=False, block=None):
    out.mkdir(exist_ok=True, parents=True)
    report, dataset = {}, {}
    for name in TASKS:
        samples, rows, commands = [], [], set()
        for seed, label, path in records(root, name, pilot, paired, block):
            with np.load(path, allow_pickle=False) as archive:
                r = dict(archive)
            status = validate(r, name, seed)
            command = str(r["instruction"])
            commands.add(command)
            require(command.strip() and len(commands) == 1, f"varying/empty instruction in {name}")
            row = dict(seed=seed, status=status, variant=label or str(r["variant"]),
                       sensor_shape=list(r["field"].shape), last_tick=int(r["ticks"][-1]),
                       camera_drift_ticks=float(np.abs((r["camera_times"] - r["reset_times"])
                                                       * HZ - r["ticks"][:, None]).max()))
            if paired:
                require(str(r["first_variant"]) == label and
                        str(r["layout"]) == json.dumps(asdict(layout(seed))) and
                        "intensity" in json.loads(str(r["measured"])), f"invalid pair: {path}")
                row.update(scene=seed, filename=path.name)
                if pilot:
                    row["expert_success"] = bool(r["expert_success"])
            rows.append(row)
            if status not in ("ok", "no_contact"):
                continue
            hist, age, mask, target = window(r)
            rgb = rgb_pair(r)
            c = int(np.flatnonzero(r["phase"] == "CloseTo")[0])
            # First actual upward displacement >= 1 mm, for diagnostics only.
            lifts = np.flatnonzero(r["ee_z"][c:] - r["ee_z"][c] >= 0.001)
            touches = np.flatnonzero(r["contacts"][c:].any(axis=1))
            row.update(group=digest(rgb.numpy(), hist, age, mask), trajectory=digest(target),
                       close_tick=int(r["ticks"][c]), peak_N=float((target[:, 2] + target[:, 5]).max()),
                       touch_ms=float(touches[0] * 1000 / HZ) if len(touches) else None,
                       approach=digest(r["initial_action"], r["actions"][:c]),
                       motion=digest(r["actions"][c:]),
                       lift_ms=float(lifts[0] * 1000 / HZ) if len(lifts) else None)
            text = torch.tensor([b + 1 for b in command.encode()], dtype=torch.long)
            require(text.numel() <= 256, "instruction too long")
            samples.append(dict(rgb=rgb, tokens=F.pad(text, (0, 256 - len(text))),
                                hist=torch.from_numpy(hist), age=torch.from_numpy(age),
                                mask=torch.from_numpy(mask), y=torch.from_numpy(target)))
        if paired:
            samples = keep_pairs(rows, samples)
        batch = {key: torch.stack([x[key] for x in samples]) for key in samples[0]} if samples else {}
        stats = audit_task(rows, batch)
        print(f"[VTLA] {name} {stats}")
        report[name] = dict(stats=stats, attempts=rows, instruction=next(iter(commands)))
        dataset[name] = batch
    (out / "audit.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    require(all(dataset.values()), "INAPPLICABLE: task without complete precontact windows")
    if paired and not pilot:
        for name, task in report.items():
            stats = task["stats"]
            require(stats["complete_pairs"] >= 2 and stats["group_unique"] > 2
                    and stats["trajectory_unique"] > 1, f"INAPPLICABLE: insufficient diversity in {name}")
    return dataset, report
