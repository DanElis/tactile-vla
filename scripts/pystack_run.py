"""Run a Python script with periodic stack dumps of all threads (no ptrace / py-spy / sudo needed).

On the GPU box ptrace is restricted, so py-spy cannot attach to a hung Isaac Sim process.
faulthandler runs inside the process instead: a watchdog thread writes every thread's Python
stack to a file every PYSTACK_EVERY seconds, even while the main thread is busy in C/C++.
`kill -USR1 <pid>` writes an extra dump immediately.

    PYSTACK_FILE=runs/pystack.log PYSTACK_EVERY=120 python scripts/pystack_run.py scripts/collect_data.py <args...>
"""
import faulthandler
import os
import runpy
import signal
import sys

every = int(os.environ.get("PYSTACK_EVERY", "120"))
out = open(os.environ.get("PYSTACK_FILE", "pystack.log"), "w", buffering=1)
out.write(f"[N0VTLA] pystack: pid={os.getpid()} every={every}s argv={sys.argv[1:]}\n")
faulthandler.enable(file=out, all_threads=True)          # crashes (segfault etc.)
faulthandler.dump_traceback_later(every, repeat=True, file=out)
if hasattr(faulthandler, "register"):  # not on Windows
    faulthandler.register(signal.SIGUSR1, file=out, all_threads=True)


# Diagnostic overrides for the target script's isaaclab SimulationContext (no edits in UniVTAC):
#   N0VTLA_SIM_DEVICE=cpu        -> SimulationCfg.device
#   N0VTLA_NO_CCD=1              -> SimulationCfg.physx.enable_ccd = False
#   N0VTLA_CARB="/a/b=false;/c=1" -> carb settings set right before SimulationContext is created
_dev = os.environ.get("N0VTLA_SIM_DEVICE", "")
_noccd = os.environ.get("N0VTLA_NO_CCD", "") == "1"
_carb = [kv for kv in os.environ.get("N0VTLA_CARB", "").split(";") if "=" in kv]


def _carb_value(s):
    if s.lower() in ("true", "false"):
        return s.lower() == "true"
    for t in (int, float):
        try:
            return t(s)
        except ValueError:
            pass
    return s


def _patch_sim_context(mod):
    sc = mod.SimulationContext
    orig = sc.__init__

    def __init__(self, cfg=None, *a, **k):
        if cfg is not None:
            if _dev:
                cfg.device = _dev
            if _noccd:
                cfg.physx.enable_ccd = False
            print(f"[N0VTLA] override SimulationCfg: device={cfg.device} enable_ccd={cfg.physx.enable_ccd}", flush=True)
        if _carb:
            import carb
            st = carb.settings.get_settings()
            for kv in _carb:
                key, val = kv.split("=", 1)
                st.set(key.strip(), _carb_value(val.strip()))
                print(f"[N0VTLA] override carb {key.strip()} = {st.get(key.strip())!r}", flush=True)
        orig(self, cfg, *a, **k)

    sc.__init__ = __init__


# N0VTLA_TRACE=<dir>: trace the UniVTAC expert (collect_data.py). After every BaseTask.move() print the
# gripper and actor poses and save a head-camera PNG to <dir>; print every cuRobo plan (success, status,
# target, constraints, start joints). Pre-move steps are never written to video, so this is the only
# way to see where a scripted episode goes wrong.
_trace_dir = os.environ.get("N0VTLA_TRACE", "")
_trace = {"n": 0, "seed": None}


def _fmt(pose):
    try:
        v = pose.tolist() if hasattr(pose, "tolist") else list(pose)
        return "[" + ", ".join(f"{float(x):.3f}" for x in v[:7]) + "]"
    except Exception:
        return repr(pose)[:80]


def _geom_profile(task):
    # N0VTLA_GEOM=1: radial profile of the tube and its holder hole from the uipc surface vertices
    # (Actor.vertices, world frame). Tube r_max per 5 mm z-slice vs hole r_min per slice: if the hole
    # is narrower than the tube anywhere, the tube is wedged (exp4: falling tube stops at z=0.039).
    import numpy as np
    acts = {n: v for n, v in vars(task).items() if not n.startswith("_") and hasattr(v, "vertices")}
    pr = acts.get("prism")
    if pr is None:
        print(f"[N0VTLA] geom: no prism among {list(acts)}", flush=True)
        return
    def pts(a):
        v = a.vertices
        return np.asarray(v.cpu().numpy() if hasattr(v, "cpu") else v, dtype=np.float64).reshape(-1, 3)
    P = pts(pr)
    c = P[:, :2].mean(0)
    for n, a in acts.items():
        try:
            V = pts(a)
            print(f"[N0VTLA] geom {n}: nverts={len(V)} bbox_min={np.round(V.min(0), 4).tolist()} "
                  f"bbox_max={np.round(V.max(0), 4).tolist()}", flush=True)
        except Exception as e:
            print(f"[N0VTLA] geom {n}: error {e!r}", flush=True)
    rp = np.linalg.norm(P[:, :2] - c, axis=1)
    print(f"[N0VTLA] geom axis=({c[0]:.4f},{c[1]:.4f}) tube r_max={rp.max()*1e3:.2f}mm z=[{P[:,2].min():.4f},{P[:,2].max():.4f}]", flush=True)
    zs = np.arange(np.floor(P[:, 2].min() * 200) / 200, P[:, 2].max() + 0.005, 0.005)
    tube = []
    for z in zs:
        m = (P[:, 2] >= z) & (P[:, 2] < z + 0.005)
        tube.append(f"{z*1e3:.0f}:{rp[m].max()*1e3:.2f}" if m.any() else f"{z*1e3:.0f}:-")
    print(f"[N0VTLA] geom tube r_max by z[mm]: {' '.join(tube)}", flush=True)
    for n, a in acts.items():
        if n == "prism":
            continue
        V = pts(a)
        r = np.linalg.norm(V[:, :2] - c, axis=1)
        near = r < 0.03
        if not near.any():
            continue
        zz = np.arange(np.floor(V[near, 2].min() * 200) / 200, V[near, 2].max() + 0.005, 0.005)
        hole = []
        for z in zz:
            m = near & (V[:, 2] >= z) & (V[:, 2] < z + 0.005)
            hole.append(f"{z*1e3:.0f}:{r[m].min()*1e3:.2f}" if m.any() else f"{z*1e3:.0f}:-")
        print(f"[N0VTLA] geom {n} r_min(<30mm) by z[mm]: {' '.join(hole)}", flush=True)


def _patch_mesh_gen(mod):
    # log every runtime tetrahedralization (wildmeshing) with input vs output bbox
    try:
        from importlib.metadata import version
        wv = version("wildmeshing")
    except Exception as e:
        wv = repr(e)
    print(f"[N0VTLA] wildmeshing version {wv}", flush=True)
    import numpy as np

    def _desc(x):
        try:
            a = np.asarray(x.cpu().numpy() if hasattr(x, "cpu") else x)
            if a.ndim == 2 and a.shape[1] == 3 and a.dtype.kind == "f":
                return f"{a.shape} min={np.round(a.min(0), 4).tolist()} max={np.round(a.max(0), 4).tolist()}"
            return f"{a.shape} {a.dtype}"
        except Exception:
            return type(x).__name__

    def wrap(owner, attr):
        orig = getattr(owner, attr)

        def f(*a, **k):
            args = [x for x in a if not isinstance(x, mod.MeshGenerator)] if hasattr(mod, "MeshGenerator") else list(a)
            ins = " | ".join(str(getattr(x, "GetPath", lambda: None)() or _desc(x)) for x in args)
            r = orig(*a, **k)
            outs = " | ".join(_desc(x) for x in (r if isinstance(r, (tuple, list)) else [r]))
            print(f"[N0VTLA] meshgen {attr}: in {ins} -> out {outs}", flush=True)
            return r
        setattr(owner, attr, f)

    for owner in (getattr(mod, "MeshGenerator", None), mod):
        if owner is None:
            continue
        for attr in ("generate_tet_mesh_for_prim", "compute_tet_mesh"):
            if attr in vars(owner):
                wrap(owner, attr)


def _patch_base_task(mod):
    bt = mod.BaseTask
    orig_move, orig_reset = bt.move, bt.reset

    def reset(self, *a, **k):
        _trace["seed"] = k.get("seed", a[0] if a else None)
        _trace["n"] = 0
        return orig_reset(self, *a, **k)

    def move(self, *a, **k):
        r = orig_move(self, *a, **k)
        _trace["n"] += 1
        tag = f"s{_trace['seed']}_m{_trace['n']:02d}"
        try:
            msg = (f"[N0VTLA] trace {tag} move ok={r} plan_success={self.plan_success} "
                   f"step={getattr(self, 'step_count', '?')} gripper={_fmt(self._robot_manager.get_gripper_center_pose())}")
            # does uipc advance (prism/gelpads live there) and do the fingers actually close?
            try:
                msg += f" uipc_frame={self.uipc_sim.world.frame()} uipc_steps={_trace.get('uipc_steps')}"
            except Exception as e:
                msg += f" uipc_frame=? ({e!r})"
            try:
                rb = self._robot_manager.robot
                msg += f" fingers={[round(float(x), 4) for x in rb.data.joint_pos[0, -2:].tolist()]}"
            except Exception as e:
                msg += f" fingers=? ({e!r})"
            for name, v in vars(self).items():
                if not name.startswith("_") and hasattr(v, "get_pose") and callable(v.get_pose):
                    try:
                        msg += f" {name}={_fmt(v.get_pose())}"
                    except Exception:
                        pass
            print(msg, flush=True)
            print(f"[N0VTLA] trace {tag} animate={_anim}", flush=True)
            obs = self._get_observations()
            img = obs["observation"]["head"]["rgb"]
            img = img.cpu().numpy() if hasattr(img, "cpu") else img
            import cv2
            import numpy as np
            img = np.asarray(img)
            if img.dtype != np.uint8:
                img = (np.clip(img, 0, 1) * 255).astype(np.uint8) if img.max() <= 1.0 else img.astype(np.uint8)
            os.makedirs(_trace_dir, exist_ok=True)
            cv2.imwrite(os.path.join(_trace_dir, tag + ".png"), cv2.cvtColor(img[..., :3], cv2.COLOR_RGB2BGR))
            # tactile: adaptive grasp closes the fingers until the gel depth shows contact, so a wrong
            # tactile depth means a grasp without force. Print stats, save depth (normalized) and rgb.
            try:
                far = getattr(self.cfg.robot, "tactile_far_plane", "?")
                md = self._tactile_manager.get_min_depth()
                tline = f"[N0VTLA] trace {tag} tactile far_plane={far} min_depth={[round(float(x), 4) for x in md.flatten().tolist()]}"
                for side in ("left_tactile", "right_tactile"):
                    t = obs["tactile"][side]
                    for kind in ("depth", "rgb", "rgb_marker"):
                        if kind not in t:
                            continue
                        a = t[kind]
                        a = np.asarray(a.cpu().numpy() if hasattr(a, "cpu") else a)
                        if kind == "depth":
                            af = a.astype(np.float32)
                            tline += (f" {side}.depth{tuple(a.shape)} {a.dtype} min={af.min():.4f} max={af.max():.4f}"
                                      f" mean={af.mean():.4f} uniq={len(np.unique(af[::4, ::4]))}")
                            rng = float(af.max() - af.min()) or 1.0
                            out_img = ((af - af.min()) / rng * 255).astype(np.uint8)
                            out_img = out_img[..., 0] if out_img.ndim == 3 else out_img
                        else:
                            out_img = a if a.dtype == np.uint8 else (np.clip(a, 0, 1) * 255).astype(np.uint8) if a.max() <= 1.0 else a.astype(np.uint8)
                            out_img = cv2.cvtColor(out_img[..., :3], cv2.COLOR_RGB2BGR)
                        cv2.imwrite(os.path.join(_trace_dir, f"{tag}_{side.split('_')[0]}_{kind}.png"), out_img)
                print(tline, flush=True)
            except Exception as e:
                print(f"[N0VTLA] trace {tag} tactile error: {e!r}", flush=True)
        except Exception as e:
            print(f"[N0VTLA] trace {tag} error: {e!r}", flush=True)
        return r

    orig_step = bt._step
    every = int(os.environ.get("N0VTLA_TRACE_EVERY", "4"))

    def _step(self, *a, **k):
        r = orig_step(self, *a, **k)
        # moves 1-2 of the expert = approach+grasp and lift: sample prism / gripper / tactile per step
        if os.environ.get("N0VTLA_GEOM") and not _trace.get("geom_done"):
            _trace["geom_done"] = True
            try:
                _geom_profile(self)
            except Exception as e:
                print(f"[N0VTLA] geom error: {e!r}", flush=True)
        if _trace["n"] < int(os.environ.get("N0VTLA_TRACE_MOVES", "2")) and self.step_count % every == 0:
            try:
                pr = getattr(self, "prism", None) or next(
                    (v for n_, v in vars(self).items() if not n_.startswith("_") and hasattr(v, "get_pose")), None)
                pz = pr.get_pose() if pr is not None else None
                g = self._robot_manager.get_gripper_center_pose()
                md = [round(float(x), 2) for x in self._tactile_manager.get_min_depth().flatten().tolist()]
                fq = [round(float(x), 4) for x in self._robot_manager.robot.data.joint_pos[0, -2:].tolist()]
                print(f"[N0VTLA] tstep {self.step_count:4d} move#{_trace['n'] + 1} gripper_z={float(g.tolist()[2]):.4f} "
                      f"obj={_fmt(pz)} fingers={fq} min_depth={md}", flush=True)
            except Exception as e:
                print(f"[N0VTLA] tstep error: {e!r}", flush=True)
        return r

    bt.move, bt.reset, bt._step = move, reset, _step


def _patch_planner(mod):
    cp = mod.CuroboPlanner
    orig = cp.plan_path

    def plan_path(self, *a, **k):
        res = orig(self, *a, **k)
        names = ["curr_joint_pos", "curr_joint_vel", "target_ee_pose", "real_robot_pose", "pre_dis",
                 "constraint_pose", "time_dilation_factor"]
        args = dict(zip(names, a)) | k
        try:
            ok = bool(res.success.item())
            q0 = [round(float(x), 3) for x in args["curr_joint_pos"].tolist()]
            print(f"[N0VTLA] plan ok={ok} status={getattr(res, 'status', None)} target={_fmt(args.get('target_ee_pose'))} "
                  f"pre_dis={args.get('pre_dis')} constraint={args.get('constraint_pose')} q0={q0}", flush=True)
        except Exception as e:
            print(f"[N0VTLA] plan trace error: {e!r}", flush=True)
        return res

    cp.plan_path = plan_path


_anim = {}  # actor name -> {"calls": n, "status": last next_status seen, "constrained": is_constrained after call}


_no_soft_constraint = set(filter(None, os.environ.get("N0VTLA_NO_SOFTCONSTRAINT", "").split(",")))


def _patch_actor(mod):
    # Actor._set_pose_animate is the uipc animator callback: next_status 'set' pins the body to a pose
    # (is_constrained=1), 'unset' (remove_animate after reset) frees it. Record what it really does.
    act = mod.Actor
    orig = act._set_pose_animate

    def _set_pose_animate(self, info):
        name = getattr(getattr(self, "cfg", None), "name", "?")
        st = self.next_status
        if name in _no_soft_constraint:
            # no SoftTransformConstraint attributes on this body: the original callback would fail on 'unset'
            self.next_status = None
            r = None
        else:
            r = orig(self, info)
        rec = _anim.setdefault(name, {"calls": 0, "status": None, "constrained": None})
        rec["calls"] += 1
        if st is not None:
            rec["status"] = st
        try:
            geo = info.geo_slots()[0].geometry()
            if getattr(self, "actor_type", "") == "affine_body":
                attr = geo.instances().find(mod.builtin.is_constrained)
            else:
                attr = geo.vertices().find(mod.builtin.is_constrained)
            rec["constrained"] = None if attr is None else [int(x) for x in mod.view(attr).flatten()[:3]]
        except Exception as e:
            rec["constrained"] = f"? {e!r}"[:80]
        return r

    act._set_pose_animate = _set_pose_animate


def _patch_uipc(mod):
    # UipcSim.step is registered as an Isaac physics callback in setup_sim(); count how often it fires
    us = mod.UipcSim
    orig = us.step
    _trace["uipc_steps"] = 0

    def step(self, *a, **k):
        _trace["uipc_steps"] += 1
        return orig(self, *a, **k)

    us.step = step

    # experiments (TacEx UipcSimCfg overrides):
    #   N0VTLA_UIPC_FRICTION=<ratio>      contact.default_friction_ratio (default 0.5)
    #   N0VTLA_UIPC_GRAVITY=<gz>          gravity z (default -9.8)
    #   N0VTLA_UIPC_NEWTON="velocity_tol=0.001,transrate_tol=0.001,ccd_tol=1.0,max_iter=1024"
    #   N0VTLA_UIPC_LOG=Warn|Info         libuipc logger level (default Error)
    #   N0VTLA_UIPC_NOSANITY=1            sanity_check_enable=False
    fr = os.environ.get("N0VTLA_UIPC_FRICTION", "")
    gz = os.environ.get("N0VTLA_UIPC_GRAVITY", "")
    newton = os.environ.get("N0VTLA_UIPC_NEWTON", "")
    lvl = os.environ.get("N0VTLA_UIPC_LOG", "")
    nosan = os.environ.get("N0VTLA_UIPC_NOSANITY", "")
    linsys = os.environ.get("N0VTLA_UIPC_LINSYS", "")  # e.g. "tol_rate=1e-6"
    contact = os.environ.get("N0VTLA_UIPC_CONTACT", "")  # e.g. "d_hat=0.0002,eps_velocity=0.01"
    orig_init = us.__init__

    def __init__(self, cfg=None, *a, **k):
        if cfg is not None:
            if fr:
                cfg.contact.default_friction_ratio = float(fr)
            if gz:
                cfg.gravity = (0.0, 0.0, float(gz))
            for kv in filter(None, newton.split(",")):
                key, val = kv.split("=")
                setattr(cfg.newton, key.strip(), type(getattr(cfg.newton, key.strip()))(val))
            if lvl:
                cfg.logger_level = lvl
            if nosan:
                cfg.sanity_check_enable = False
            for kv in filter(None, contact.split(",")):
                key, val = kv.split("=")
                cur = getattr(cfg.contact, key.strip())
                setattr(cfg.contact, key.strip(), (val.strip().lower() in ("1", "true")) if isinstance(cur, bool) else type(cur)(val))
            for kv in filter(None, linsys.split(",")):
                key, val = kv.split("=")
                setattr(cfg.linear_system, key.strip(), type(getattr(cfg.linear_system, key.strip()))(val))
            n = cfg.newton
            print(f"[N0VTLA] uipc cfg: dt={cfg.dt:.5f} gravity={cfg.gravity} log={cfg.logger_level} "
                  f"sanity={cfg.sanity_check_enable}/{cfg.sanity_check_mode} | contact friction_ratio="
                  f"{cfg.contact.default_friction_ratio} enable_friction={cfg.contact.enable_friction} "
                  f"d_hat={cfg.contact.d_hat} eps_velocity={cfg.contact.eps_velocity} resistance="
                  f"{cfg.contact.default_contact_resistance} | newton max_iter={n.max_iter} velocity_tol="
                  f"{n.velocity_tol} transrate_tol={n.transrate_tol} ccd_tol={n.ccd_tol} "
                  f"adaptive={n.use_adaptive_tol} | linsys solver={cfg.linear_system.solver} "
                  f"tol_rate={cfg.linear_system.tol_rate}", flush=True)
        orig_init(self, cfg, *a, **k)

    us.__init__ = __init__

    orig_setup = us.setup_sim

    def setup_sim(self, *a, **k):
        r = orig_setup(self, *a, **k)
        try:
            valid = self.world.is_valid() if hasattr(self.world, "is_valid") else "n/a"
        except Exception as e:
            valid = repr(e)
        print(f"[N0VTLA] uipc setup_sim: world.is_valid={valid} frame={self.world.frame()} "
              f"objects={[o.cfg.prim_path.split('/')[-1] for o in self.uipc_objects]}", flush=True)
        return r

    us.setup_sim = setup_sim


def _patch_actor_module(mod):
    _patch_actor(mod)
    # experiment: the soft constraint UniVTAC attaches to every actor (Actor.__init__).
    #   N0VTLA_NO_SOFTCONSTRAINT="prism"     do not apply it to these actors (set_pose then can't move them)
    #   N0VTLA_CONSTRAINT_RATIO="prism:0.01" strength ratio instead of ActorCfg default 100
    nosc = set(filter(None, os.environ.get("N0VTLA_NO_SOFTCONSTRAINT", "").split(",")))
    ratios = {n: float(r) for n, r in (x.split(":") for x in os.environ.get("N0VTLA_CONSTRAINT_RATIO", "").split(",")
                                       if ":" in x)}
    if nosc or ratios:
        act = mod.Actor
        orig_ainit = act.__init__

        class _NoConstraint:
            def apply_to(self, *a, **k):
                pass

        def __init__(self, task, cfg, *a, **k):
            name = cfg.name
            if name in ratios:
                print(f"[N0VTLA] override constraint_strength_ratio {name}: "
                      f"{cfg.constraint_strength_ratio} -> {ratios[name]}", flush=True)
                cfg.constraint_strength_ratio = ratios[name]
            if name in nosc:
                saved = (mod.SoftTransformConstraint, mod.SoftPositionConstraint)
                mod.SoftTransformConstraint = mod.SoftPositionConstraint = _NoConstraint
                print(f"[N0VTLA] override soft constraint {name}: not applied", flush=True)
                try:
                    return orig_ainit(self, task, cfg, *a, **k)
                finally:
                    mod.SoftTransformConstraint, mod.SoftPositionConstraint = saved
            return orig_ainit(self, task, cfg, *a, **k)

        act.__init__ = __init__
    # experiment: N0VTLA_LIFT_OBJ="prism:0.03" spawns that actor 3 cm higher. If the tube then just
    # hangs in the air, uipc does not simulate it dynamically at all; if it drops into the base,
    # dynamics work and the grasp problem is friction/jamming.
    # N0VTLA_SHIFT_OBJ="prism:0/0.1/0.03" spawns it shifted by dx/dy/dz (e.g. beside its holder)
    # N0VTLA_OBJ_DENSITY="prism:1000" overrides the actor's density (insert_hole uses 10 for the tube)
    spec = os.environ.get("N0VTLA_LIFT_OBJ", "")
    sspec = os.environ.get("N0VTLA_SHIFT_OBJ", "")
    dspec = os.environ.get("N0VTLA_OBJ_DENSITY", "")
    if not spec and not dspec and not sspec:
        return
    lifts = {n: [0.0, 0.0, float(dz)] for n, dz in (x.split(":") for x in spec.split(",") if ":" in x)}
    lifts |= {n: [float(c) for c in d.split("/")] for n, d in (x.split(":") for x in sspec.split(",") if ":" in x)}
    dens = {n: float(d) for n, d in (x.split(":") for x in dspec.split(",") if ":" in x)}
    am = mod.ActorManager
    orig = am.add_from_usd_file

    def add_from_usd_file(self, name, asset_path, pose, *a, **k):
        if name in lifts:
            pose = pose.add_bias(lifts[name])
            print(f"[N0VTLA] override spawn {name}: +{lifts[name]} m -> {_fmt(pose)}", flush=True)
        if name in dens:
            print(f"[N0VTLA] override density {name}: {k.get('density')} -> {dens[name]}", flush=True)
            k["density"] = dens[name]
        return orig(self, name, asset_path, pose, *a, **k)

    am.add_from_usd_file = add_from_usd_file


# module name -> (attribute that must exist, patch function); patched once, at the first audit event
# after the module is loaded (a meta_path finder is bypassed once Kit installs its import machinery).
_patches = {}
if _dev or _noccd or _carb:
    _patches["isaaclab.sim.simulation_context"] = ("SimulationContext", _patch_sim_context)
if _trace_dir:
    _patches["envs._base_task"] = ("BaseTask", _patch_base_task)
    _patches["envs.robot.curobo_planner"] = ("CuroboPlanner", _patch_planner)
    _patches["tacex_uipc.sim.uipc_sim"] = ("UipcSim", _patch_uipc)
    _patches["envs.utils.actor"] = ("ActorManager", _patch_actor_module)
    _patches["tacex_uipc.utils.mesh_gen"] = ("MeshGenerator", _patch_mesh_gen)

if _patches:
    def _audit(event, args):
        if not _patches:
            return
        for name in list(_patches):
            mod = sys.modules.get(name)
            attr, fn = _patches[name]
            if mod is not None and hasattr(mod, attr):
                del _patches[name]
                fn(mod)
                out.write(f"[N0VTLA] patched {name}.{attr} (at audit event {event})\n")

    out.write(f"[N0VTLA] overrides armed: device={_dev or '-'} no_ccd={_noccd} carb={_carb} trace={_trace_dir or '-'}\n")
    sys.addaudithook(_audit)

script = os.path.abspath(sys.argv[1])
sys.argv = sys.argv[1:]
sys.path[0] = os.path.dirname(script)  # as if started as `python <script>`
runpy.run_path(script, run_name="__main__")
