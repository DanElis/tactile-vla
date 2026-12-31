"""Record the official scripted expert with a synchronous clock audit, on Linux."""
import argparse
from functools import partial
import json
import os
from pathlib import Path
import traceback

import numpy as np

from .protocol import HZ, REV, TASKS, TICKS, VIEWS, attempts, published_finger_seq, require, validate


def scalar(value):
    # Isaac Lab uses both ProxyArray and Warp arrays.
    value = getattr(value, "torch", value)
    if not hasattr(value, "item"):
        value = value.numpy()
    return value.item()


def camera_clock(env):
    cams = {cam.role: env.scene._cameras[cam.prim_path] for cam in env.task.cameras}
    frames = [int(scalar(cams[v].frame)) for v in VIEWS]
    times = [float(scalar(cams[v]._timestamp_last_update)) for v in VIEWS]
    return frames, times


def sample(env, obs):
    scene = env.scene
    tick = scene._physics_steps_total
    touch = obs.tactile
    require(touch is not None and not touch.stale, "missing or stale tactile state")
    sides = ("left", "right")
    pads = [touch.pads[s] for s in sides]
    require(all(p.valid and not p.stale and p.seq == touch.seq for p in pads),
            "invalid or mismatched pad")
    expected = published_finger_seq(tick)
    require(touch.physx_step == tick and touch.finger_seq == expected,
            f"UIPC clock mismatch: tick={tick} source={touch.physx_step} "
            f"finger_seq={touch.finger_seq} expected={expected} state_seq={touch.seq}")
    frames, times = camera_clock(env)
    return dict(ticks=tick, source_tick=touch.physx_step, finger_seq=touch.finger_seq,
                seq=touch.seq, frames=frames, camera_times=times,
                contacts=[p.contact_vertices for p in pads],
                field=np.stack([touch.tactile_force_field[s] for s in sides]),
                ee_z=obs.ee_pos[2])


def episode(env, seed, *, finish_task=False):
    from openvitac_tasks.steps import CloseTo

    obs = env.reset(seed=seed)
    require(env.randomization.seed == seed, "unexpected seed substitution")
    require(env.scene._physics_steps_total == 0, "missing reset clock origin")
    reset_frames, reset_times = camera_clock(env)
    task = env.task
    expert = task.expert(task)
    result = dict(task=task.name, seed=seed, revision=REV, instruction=task.instruction,
                  reset_frames=np.array(reset_frames), reset_times=np.array(reset_times),
                  raw_instruction=obs.instruction, variant=env.randomization_metadata[TASKS[task.name]],
                  metadata=json.dumps(env.randomization_metadata, sort_keys=True))
    # Warm-up renders have no acquisition step. Start with the first real transition.
    initial = expert.step(env.scene)
    require(initial is not None and not isinstance(expert.steps.current, CloseTo),
            "no approach before closing")
    step = env.step(initial)
    rows, actions, phases = [], [], []
    closing = None
    while True:
        obs = step.obs
        rows.append(sample(env, obs))
        if (closing is not None and len(actions) == closing + TICKS) or (
                step.success or step.terminated or step.truncated):
            break
        action = expert.step(env.scene)
        if action is None:
            break
        phase = expert.steps.current
        if closing is None and isinstance(phase, CloseTo):
            closing = len(actions)
            result.update({k: obs.images[k].copy() for k in VIEWS}, rgb_tick=rows[-1]["ticks"])
        phases.append(type(phase).__name__)
        actions.append([*action.ee_pos, *action.ee_quat, action.gripper_qpos])
        step = env.step(action)
    result["initial_action"] = [*initial.ee_pos, *initial.ee_quat, initial.gripper_qpos]
    result["phase"] = np.asarray(phases, dtype="U64")
    result["actions"] = np.asarray(actions, dtype=np.float64).reshape(-1, 8)
    result.update({k: np.asarray([row[k] for row in rows]) for k in rows[0]})
    relative = (result["camera_times"] - result["reset_times"]) * HZ
    result["camera_ticks"] = np.rint(relative).astype("i8")
    if finish_task:
        # Audit task completion without extending the recorded forecast window.
        while not (step.success or step.terminated or step.truncated):
            action = expert.step(env.scene)
            if action is None:
                break
            step = env.step(action)
        result.update(expert_success=bool(step.success), expert_steps=int(step.step),
                      truncated=bool(step.truncated))
    return result


def check_transport():
    """Verify the installed OpenViTac protocol before starting Isaac Kit."""
    from openvitac_tactile import protocol

    buf = memoryview(bytearray(protocol.FINGER_SHM_SIZE))
    slot = last = 0
    for tick in (1, 2, 3):
        sample_in = protocol.FingerSample(tick, tick, np.eye(4), np.eye(4))
        _, slot = protocol.write_fingers(buf, sample_in, write_slot=slot)
        received = protocol.read_fingers(buf, last)
        require(received is not None and received.physx_step == tick
                and received.seq == published_finger_seq(tick),
                f"unexpected OpenViTac transport at tick={tick}: {received}")
        last = received.seq
    print(f"[VTLA] UIPC transport OK: source={tick} finger_seq={last}")


def configure_transport():
    from openvitac_sim import tactile_plan

    # Override the upstream bounded lag only in this isolated process.
    tactile_plan.SyncCfg = partial(tactile_plan.SyncCfg, mode="lockstep", max_lag_steps=0,
                                   state_timeout_ms=5000.0)
    check_transport()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--pilot", action="store_true")
    mode.add_argument("--screen", action="store_true")
    args = parser.parse_args()
    import openvitac_sim as sim
    from openvitac_cli.runner import resolve_task

    args.root.mkdir(parents=True, exist_ok=True)
    plan = list(attempts(args.pilot, screen=args.screen))
    missing = sum(not (args.root / f"{seed:03}.npz").exists() for _, seed in plan)
    print(f"[VTLA] planned={len(plan)} missing={missing}")
    configure_transport()
    with sim.launch(dt=1 / HZ) as cfg:
        require(abs(cfg.dt * HZ - 1) < 1e-6, "unexpected physics dt")
        for name in TASKS:
            seeds = [seed for key, seed in plan if key == name]
            if not seeds:
                continue
            task = resolve_task(name, embodiment="franka_panda_gsmini", sensor="neote")
            with sim.Env(task, cfg, evaluate_success=True) as env:
                require(env.tactile_cfg.sync.mode == "lockstep", "UIPC must run in lockstep")
                for seed in seeds:
                    target = args.root / f"{seed:03}.npz"
                    if target.exists():
                        with np.load(target, allow_pickle=False) as data:
                            status = validate(dict(data), name, seed)
                        print(f"[VTLA] {name} {seed} cached {status}")
                        continue
                    try:
                        data = episode(env, seed)
                        status = validate(data, name, seed)
                        tmp = target.with_suffix(".tmp.npz")
                        np.savez_compressed(tmp, **data)
                        os.replace(tmp, target)
                        print(f"[VTLA] {name} {seed} {status} field={data['field'].shape} "
                              f"RGB={data.get('head', np.empty(0)).shape} "
                              f"ticks={data['ticks'][[0,-1]]} frames={data['frames'][[0,-1]]}")
                    except Exception:
                        target.with_suffix(".error.txt").write_text(traceback.format_exc())
                        raise  # stop at the first unverified clock or missing stream


if __name__ == "__main__":
    main()
