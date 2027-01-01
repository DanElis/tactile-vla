"""OpenViTac only. Record a complete expert command tape, then replay it without feedback."""
import argparse
from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import random

import numpy as np

from ..collect import camera_clock, configure_transport, sample
from ..protocol import (HZ, PAIR_LABELS, REV, TASKS, TICKS, VIEWS, paired_seeds,
                        require, validate)
from ..randomization import SCENES, camera_hook, compare, layout, paired_tasks

BLOCKS = range(-1, 10)


def plan():
    rows = []
    used = set(SCENES).union(*(set(paired_seeds(t)) for t in TASKS))
    for block in BLOCKS:
        for i, task in enumerate(TASKS):
            start = (91000 if block == -1 else 92000 + block*5) + 100*i
            for seed in range(start, start + (2 if block == -1 else 5)):
                require(seed not in used, "reused scene")
                used.add(seed)
                order = list(PAIR_LABELS[task])
                random.Random(420000+seed).shuffle(order)
                rows.append(dict(task=task, seed=seed, order=order, block=block))
    return dict(revision=REV, hz=HZ, rows=rows)


def write(path, x):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(x, indent=2, allow_nan=False))
    tmp.replace(path)


def key(row):
    return f"{row['task']}-{row['seed']}"


def checksum(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def complete(folder, row):
    file = folder/(key(row)+".json")
    if not file.exists():
        return False
    info = json.loads(file.read_text())
    require(info["row"] == row, "changed scene")
    for label in row["order"]:
        path = folder/f"{key(row)}-{label}.npz"
        require(checksum(path) == info["cases"][label]["sha256"], f"corrupt {path}")
    return True


def rollout(env, seed, tape=None):
    from openvitac_tasks.steps import CloseTo

    obs = env.reset(seed=seed)
    require(env.randomization.seed == seed and env.scene._physics_steps_total == 0, "bad reset")
    frames, times = camera_clock(env)
    task = env.task
    expert = task.expert(task) if tape is None else None
    r = dict(task=task.name, seed=seed, revision=REV, instruction=task.instruction,
             reset_frames=np.array(frames), reset_times=np.array(times),
             raw_instruction=obs.instruction, variant=env.randomization_metadata[TASKS[task.name]],
             metadata=json.dumps(env.randomization_metadata, sort_keys=True),
             reset_ee=np.array(obs.ee_pos).copy(), reset_state=obs.state.copy(), expert=expert is not None)
    commands, phases, rows, images, img_ticks, saved = [], [], [], [], [], []
    poses, forces, contacts, clocks = [], [], [], []
    states, fractures, reasons = [], [], []
    closing = None
    step = None
    while step is None or not (step.success or step.terminated or step.truncated):
        i = len(commands)
        if expert is not None:
            action = expert.step(env.scene)
            if action is None:
                break
            state = expert.steps.current
            phase = "CloseTo" if isinstance(state, CloseTo) else type(state).__name__
            saved.append((deepcopy(action), phase))
        else:
            if i == len(tape):
                break
            action, phase = deepcopy(tape[i])
        if phase == "CloseTo" and closing is None:
            require(i > 0, "missing approach")
            closing = i
            r.update({k: obs.images[k].copy() for k in VIEWS}, rgb_tick=i)
        if i and (i % (HZ//2) == 0 or i == closing):
            images.append(np.stack([obs.images[k][::4, ::4].copy() for k in VIEWS])
                          if obs.images[VIEWS[0]].shape == obs.images[VIEWS[1]].shape else
                          np.stack([obs.images[k][np.linspace(0, obs.images[k].shape[0]-1, 72).astype(int)[:, None],
                                                   np.linspace(0, obs.images[k].shape[1]-1, 96).astype(int)]
                                    for k in VIEWS]))
            img_ticks.append(i)
        phases.append(phase)
        commands.append([*action.ee_pos, *action.ee_quat, action.gripper_qpos])
        step = env.step(action)
        obs = step.obs
        row = sample(env, obs)
        require(row["ticks"] == i+1 and np.all(np.asarray(row["frames"])-frames == i+1)
                and np.allclose((np.asarray(row["camera_times"])-times)*HZ, i+1, rtol=0, atol=.05)
                and (not clocks or row["seq"] > clocks[-1][2]), "full episode clock mismatch")
        if closing is None or i < closing + TICKS:
            rows.append(row)
        poses.append(np.array(obs.ee_pos).copy())
        states.append(np.r_[obs.ee_quat, obs.state])
        fractures.append(bool(step.info.get("fractured", False)))
        reasons.append(str(step.info.get("fracture_reason", "")))
        contacts.append(row["contacts"])
        forces.append(row["field"].sum((1, 2), dtype=np.float64).reshape(6))
        clocks.append([row["ticks"], row["source_tick"], row["seq"], row["finger_seq"], obs.timestamp_us])
    require(len(rows) >= 2, "short tape")
    n = len(rows)
    r.update({k: np.asarray([row[k] for row in rows]) for k in rows[0]})
    r.update(camera_ticks=np.rint((r["camera_times"]-times)*HZ).astype("i8"),
             initial_action=np.asarray(commands[0]), actions=np.asarray(commands[1:n], dtype="f8"),
             phase=np.asarray(phases[1:n], dtype="U64"), success=bool(step.success),
             terminated=bool(step.terminated), truncated=bool(step.truncated),
             full_commands=np.asarray(commands, dtype="f8"), full_phase=np.asarray(phases, dtype="U64"),
             full_xyz=np.asarray(poses), full_forces=np.asarray(forces), full_contacts=np.asarray(contacts),
             full_state=np.asarray(states), fractured=np.asarray(fractures), reason=np.asarray(reasons),
             full_clock=np.asarray(clocks), slow_rgb=np.asarray(images), slow_tick=np.asarray(img_ticks))
    require(all(np.isfinite(r[k]).all() for k in ("full_commands", "full_xyz", "full_forces")),
            "invalid full episode")
    return r, saved


def collect(sim, cfg, base, folder, row):
    seed, name = row["seed"], row["task"]
    cases = {label: (stock, task) for label, stock, task in paired_tasks(base, seed)}
    report = dict(row=row, cases={})
    pair, tape = [], None
    for label in row["order"]:
        donor, task = cases[label]
        measured = {}
        with sim.Env(task, cfg, evaluate_success=True) as env:
            require(env.tactile_cfg.sync.mode == "lockstep", "UIPC not synchronous")
            with camera_hook(task, layout(seed), measured):
                r, saved = rollout(env, seed, tape)
        if tape is None:
            tape = saved
        require("intensity" in measured and str(r["variant"]) == task.setup(seed).metadata[TASKS[name]],
                "wrong scene or variant")
        r.update(layout=json.dumps(asdict(layout(seed))), donor=donor,
                 measured=json.dumps(measured), first_variant=label)
        status = validate(r, name, seed)
        path = folder/f"{key(row)}-{label}.npz"
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, **r)
        tmp.replace(path)
        report["cases"][label] = dict(sha256=checksum(path), status=status, expert=r["expert"],
                                      success=r["success"], ticks=len(r["full_commands"]),
                                      terminated=r["terminated"], truncated=r["truncated"])
        pair.append((r, status))
    a, b = [v[0] for v in pair]
    require(np.array_equal(a["full_commands"][:len(b["full_commands"])], b["full_commands"]),
            "replayed command differs")
    for k in ("reset_ee", "reset_state"):
        require(np.allclose(a[k], b[k], atol=1e-6, rtol=0), "different start pose")
    report["comparison"] = compare(pair)
    write(folder/(key(row)+".json"), report)
    print(f"[VTLA] {key(row)} {report}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("block", type=int, choices=BLOCKS)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    folder = args.folder
    folder.mkdir(exist_ok=True, parents=True)
    spec = plan()
    manifest = folder/"design.json"
    if manifest.exists():
        require(json.loads(manifest.read_text()) == spec, "changed replay protocol")
    else:
        write(manifest, spec)
    rows = [r for r in spec["rows"] if r["block"] == args.block]
    missing = [row for row in rows if not complete(folder, row)]
    print(f"[VTLA] replay block={args.block} missing={len(missing)}/{len(rows)}")
    if not missing:
        if args.block == -1:
            for row in rows:
                check = json.loads((folder/(key(row)+".json")).read_text())["comparison"]
                require(check.get("approach_equal") and check.get("window_equal")
                        and check.get("model_text_equal") and check.get("timing_equal"),
                        f"pilot failed {row}")
        return
    if args.check:
        raise SystemExit(3)
    import openvitac_sim as sim
    from openvitac_cli.runner import resolve_task

    configure_transport()
    with sim.launch(dt=1/HZ) as cfg:
        require(abs(cfg.dt*HZ-1) < 1e-6, "wrong dt")
        for task in TASKS:
            base = resolve_task(task, embodiment="franka_panda_gsmini", sensor="neote")
            for row in missing:
                if row["task"] == task:
                    collect(sim, cfg, base, folder, row)


if __name__ == "__main__":
    main()
