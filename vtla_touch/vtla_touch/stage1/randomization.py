"""Paired OpenViTac feasibility check. No training or changes to benchmark files."""
import argparse
from dataclasses import asdict, dataclass, replace
import json
import math
from pathlib import Path
import random
from unittest.mock import patch

import numpy as np

from .collect import configure_transport, episode
from .protocol import HZ, PAIR_LABELS, REV, TASKS, TICKS, VIEWS, paired_seeds, require, validate, window

# One design across tasks. Each scene is used with BOTH stock physical variants.
SCENES = (71001, 71002)
REGRASP = "roughness_guided_regrasp"
CANS = "empty_can_selection"


@dataclass(frozen=True)
class Layout:
    xy: tuple
    yaw_deg: float
    brightness: float
    head_delta: tuple
    wrist_delta: tuple
    first_side: str


def layout(seed):
    rng = random.Random(seed)

    def displacement(bound, n):
        return tuple(rng.uniform(-bound, bound) for _ in range(n))

    return Layout(displacement(.005, 2), rng.uniform(-5, 5), rng.uniform(.8, 1.2),
                  displacement(.01, 3), displacement(.001, 3),
                  "left" if seed % 2 else "right")


def stock_variants(task, side):
    """Enumerate setup metadata only. Never select by rollout success."""
    variants = {}
    for donor in range(128):
        spec = task.setup(donor)
        label = spec.metadata[TASKS[task.name]]
        if task.name == REGRASP:
            if spec.metadata["initial_grasp_side"] != side:
                continue
            label = "rough" if label == side else "smooth"
        elif task.name == CANS:
            label = "light" if label == "fanta" else "heavy"
        variants.setdefault(label, (donor, spec))
        if len(variants) == 2:
            return variants
    raise ValueError(f"{task.name}: missing stock variant")


def paired_tasks(task, seed):
    from openvitac_spec import ActorPose

    cfg = layout(seed)
    head = next(c for c in task.cameras if c.role == "head")
    require(head.intrinsics is not None, "expected spawned head camera")
    cameras = tuple(replace(c, pos=tuple(x + d for x, d in zip(c.pos, cfg.head_delta)))
                    if c.role == "head" else c for c in task.cameras)
    light = replace(task.light, intensity=task.light.intensity * cfg.brightness)
    half = math.radians(cfg.yaw_deg) / 2
    rotation = (0., 0., math.sin(half), math.cos(half))
    cases = []
    slots = []
    for label, (donor, spec) in stock_variants(task, cfg.first_side).items():
        actors = {a.prim_path: a for a in task.episode_actors(spec)}
        poses, meta = {}, dict(spec.metadata)
        for path, old in spec.actor_poses.items():
            require(old.quaternion_xyzw == (0., 0., 0., 1.), "unexpected nominal orientation")
            # Replace the cans' own seed-dependent XY jitter. For regrasp retain
            # the selected left/right slot, not the actor's nominal asset pose.
            x, y, z = actors[path].pos if task.name == CANS else old.position
            pos = (x + cfg.xy[0], y + cfg.xy[1], z)
            poses[path] = ActorPose(pos, rotation)
            if task.name == CANS:
                brand = path.rsplit("/", 1)[-1].removesuffix("_can")
                require(f"{brand}_work_x" in meta, "unknown can")
                meta[f"{brand}_work_x"], meta[f"{brand}_work_y"] = pos[:2]
        require(bool(poses), "no movable objects")
        slots.append(sorted(p.position for p in poses.values()))
        fixed = replace(spec, seed=seed, actor_poses=poses, metadata=meta)

        def setup(_task, requested_seed, chosen=fixed):
            require(requested_seed == chosen.seed, "layout seed mismatch")
            return chosen

        paired = replace(task, cameras=cameras, light=light, randomizer=setup)
        require(paired.expert is task.expert and paired.success is task.success
                and paired.sensors == task.sensors, "benchmark contract changed")
        cases.append((label, donor, paired))
    require(slots[0] == slots[1], "the two variants have different starting slots")
    return sorted(cases, reverse=bool(seed % 2))


def camera_hook(task, cfg, measured):
    """Translate only the optical prim in the in-memory USD session layer."""
    from openvitac_sim import env as env_module
    from openvitac_sim.scene import sim_utils
    from pxr import Gf, Usd, UsdGeom

    original = env_module.prepare_episode_scene
    specs = {c.role: c for c in task.cameras}

    def prepare(scene, randomization, **kwargs):
        stage = sim_utils.get_current_stage()
        wrist = stage.GetPrimAtPath(specs["wrist"].prim_path)
        require(wrist.IsA(UsdGeom.Camera) and not wrist.IsInstanceProxy(), "wrist not editable")
        translate = wrist.GetAttribute("xformOp:translate")
        prior = translate.Get()
        target = Gf.Vec3d(*prior) + Gf.Vec3d(*cfg.wrist_delta)
        with Usd.EditContext(stage, stage.GetSessionLayer()):
            require(translate.Set(target), "cannot set wrist camera position")
        metadata = original(scene, randomization, **kwargs)
        for role, expected in (("head", specs["head"].pos), ("wrist", tuple(target))):
            prim = stage.GetPrimAtPath(specs[role].prim_path)
            matrix = UsdGeom.Xformable(prim).GetLocalTransformation()
            actual = tuple(matrix.ExtractTranslation())
            measured[role] = actual
            require(np.allclose(actual, expected, rtol=0, atol=1e-6),
                    f"{role} USD local position {actual} expected {expected}")
        lamp = stage.GetPrimAtPath("/World/light")
        intensity = lamp.GetAttribute("inputs:intensity").Get()
        require(intensity is not None and math.isclose(intensity, task.light.intensity, rel_tol=1e-5),
                f"unexpected dome intensity {intensity}, expected {task.light.intensity}")
        measured["intensity"] = float(intensity)
        return metadata

    return patch.object(env_module, "prepare_episode_scene", prepare)


def diagnostics(data, status):
    metadata = json.loads(str(data["metadata"]))
    result = dict(status=status)
    if "expert_success" in data:
        result.update(success=bool(data["expert_success"]),
                      steps=int(data["expert_steps"]), truncated=bool(data["truncated"]))
    # The task records actual poses after settling. Check achieved XY and yaw,
    # leaving gravity and the stock settling procedure unchanged.
    errors = {}
    for key in metadata:
        if not (key.startswith("actor.") and key.endswith(".pos_x")):
            continue
        leaf = key.split(".")[1]

        def pose(prefix):
            p = f"{prefix}.{leaf}."
            xy = np.array([metadata[p + "pos_" + axis] for axis in "xy"])
            x, y, z, w = [metadata[p + "quat_" + a] for a in "xyzw"]
            return xy, math.atan2(2 * (w*z + x*y), 1 - 2 * (y*y + z*z))

        desired, yaw = pose("actor")
        actual, angle = pose("actual")
        errors[leaf] = dict(xy_mm=float(np.linalg.norm(actual - desired) * 1000),
                            yaw_deg=abs(math.degrees(math.remainder(angle - yaw, 2*math.pi))))
    require(bool(errors), "no settled pose metadata")
    result["settle_error"] = errors
    if status in ("ok", "no_contact"):
        c = int(np.flatnonzero(data["phase"] == "CloseTo")[0])
        dy = data["ee_z"][c:] - data["ee_z"][c]
        result["max_tool_rise_mm"] = float(dy.max()*1000)
    return result


def compare(pair):
    (a, sa), (b, sb) = pair
    if any(s not in ("ok", "no_contact") for s in (sa, sb)):
        return {"incomplete_pair": True}
    ha, ta, ma, ya = window(a)
    hb, tb, mb, yb = window(b)
    result = {v + "_mae": float(np.abs(a[v].astype(float)-b[v]).mean()) for v in VIEWS}
    result["history_max_N"] = float(np.abs(ha-hb).max())
    result["timing_equal"] = np.array_equal(ta, tb) and np.array_equal(ma, mb)
    result["future_rms_N"] = float(np.sqrt(np.mean((ya.astype(float)-yb)**2)))
    result["model_text_equal"] = str(a["instruction"]) == str(b["instruction"])
    for label, part in (("approach", slice(None, -TICKS)), ("window", slice(-TICKS, None))):
        x, y = [np.vstack([r["initial_action"], r["actions"]])[part] for r in (a, b)]
        result[label + "_equal"] = np.array_equal(x, y)
        if x.shape == y.shape:
            result[label + "_max_mm"] = float(np.linalg.norm(x[:, :3]-y[:, :3], axis=1).max()*1000)
            result[label + "_grip_delta"] = float(np.abs(x[:, 7]-y[:, 7]).max())
    return result


def build_plan(resolve_task, block=None):
    """Verify all pairs against the actual task definitions before Kit startup."""
    plan = {}
    for name in TASKS:
        base = resolve_task(name, embodiment="franka_panda_gsmini", sensor="neote")
        for seed in (SCENES if block is None else paired_seeds(name, block)):
            cases = paired_tasks(base, seed)
            require(sorted(c[0] for c in cases) == list(PAIR_LABELS[name]), "unexpected variants")
            for _, donor, task in cases:
                setup = task.setup(seed)
                stock = base.setup(donor)
                require(setup.actors == stock.actors and setup.contact_object == stock.contact_object
                        and setup.instruction == stock.instruction
                        and setup.expert_params == stock.expert_params, "stock task changed")
                require(task.instruction == base.instruction, "model command changed")
                require(setup.metadata[TASKS[name]] == stock.metadata[TASKS[name]], "label changed")
                require(task.scene_spec(setup).sensors == base.scene_spec(stock).sensors,
                        "sensor configuration changed")
            a, b = [task for _, _, task in cases]
            require(a.cameras == b.cameras and a.light == b.light, "unpaired camera or light")
            plan[name, seed] = cases
    print(f"[VTLA] Stock setup checks passed for {len(plan)} pairs")
    return plan


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("raw", type=Path)
    parser.add_argument("--block", type=int)
    args = parser.parse_args()
    import openvitac_sim as sim
    from openvitac_cli.runner import resolve_task

    configure_transport()
    plan = build_plan(resolve_task, args.block)
    args.raw.mkdir(parents=True, exist_ok=True)
    report = {}
    with sim.launch(dt=1/HZ) as cfg:
        require(abs(cfg.dt*HZ - 1) < 1e-6, "unexpected physics dt")
        for name in TASKS:
            first_views = {}
            for seed in (SCENES if args.block is None else paired_seeds(name, args.block)):
                params = layout(seed)
                key = f"{name}-{seed}"
                entry = report[key] = dict(layout=asdict(params), cases={})
                pair = []
                for label, donor, task in plan[name, seed]:
                    path = args.raw / f"{key}-{label}.npz"
                    print(f"[VTLA] {key} {label} stock={donor} cached={path.exists()}")
                    if path.exists():
                        with np.load(path, allow_pickle=False) as archive:
                            data = dict(archive)
                        require(str(data["layout"]) == json.dumps(asdict(params))
                                and int(data["donor"]) == donor and str(data["first_variant"]) == label,
                                "incompatible cached pair")
                        measured = json.loads(str(data["measured"]))
                    else:
                        measured = {}
                        with sim.Env(task, cfg, evaluate_success=True) as env:
                            require(env.tactile_cfg.sync.mode == "lockstep", "UIPC not synchronous")
                            with camera_hook(task, params, measured):
                                data = episode(env, seed, finish_task=args.block is None)
                        require("intensity" in measured, "camera/light hook not called")
                        data.update(layout=json.dumps(asdict(params)), donor=donor,
                                    measured=json.dumps(measured), first_variant=label)
                    status = validate(data, name, seed)
                    require(str(data["variant"]) == task.setup(seed).metadata[TASKS[name]],
                            "recorded variant does not match planned stock case")
                    stats = diagnostics(data, status)
                    if all(v in data for v in VIEWS):
                        if label in first_views:
                            stats["across_layout_mae"] = {
                                v: float(np.abs(data[v].astype(float) - first_views[label][v]).mean())
                                for v in VIEWS}
                        else:
                            first_views[label] = {v: data[v] for v in VIEWS}
                    entry["cases"][label] = dict(donor=donor, measured=measured, **stats)
                    if not path.exists():
                        tmp = path.with_suffix(".tmp.npz")
                        np.savez_compressed(tmp, **data)
                        tmp.replace(path)
                    print(f"[VTLA] {key} {label} {stats}")
                    pair.append((data, status))
                entry["pair"] = compare(pair)
                print(f"[VTLA] {key} pair={entry['pair']}")
                filename = "layout.json" if args.block is None else f"block-{args.block}.json"
                dest = args.out / filename
                tmp = dest.with_suffix(".tmp")
                tmp.write_text(json.dumps(dict(revision=REV, pairs=report), indent=2, allow_nan=False))
                tmp.replace(dest)
        # Kit may terminate Python when the simulation context closes.
        cases = [v for item in report.values() for v in item["cases"].values()]
        if args.block is not None:
            require(len(cases) == 50, "missing attempts")
            print(f"[VTLA] finished block {args.block} episodes={len(cases)}")
        else:
            print(f"[VTLA] expert successes {sum(v['success'] for v in cases)}/{len(cases)}; "
                  f"review {args.out / 'layout.json'}")


if __name__ == "__main__":
    main()
