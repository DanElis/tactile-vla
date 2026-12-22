"""Run a Python script with periodic stack dumps of all threads (no ptrace / py-spy / sudo needed).

On the GPU box ptrace is restricted, so py-spy cannot attach to a hung Isaac Sim process.
faulthandler runs inside the process instead: a watchdog thread writes every thread's Python
stack to a file every PYSTACK_EVERY seconds, even while the main thread is busy in C/C++.
`kill -USR1 <pid>` writes an extra dump immediately.

    PYSTACK_FILE=runs/pystack.log PYSTACK_EVERY=120 python scripts/pystack_run.py scripts/collect_data.py <args...>
"""
import faulthandler
import inspect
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
#   N0VTLA_SCENE_QUERY=1         -> SimulationCfg.enable_scene_query_support = True (TacEx gel-pad attachments
#                                   find pad vertices by a PhysX sweep against the finger case: no scene queries = 0 points)
_dev = os.environ.get("N0VTLA_SIM_DEVICE", "")
_noccd = os.environ.get("N0VTLA_NO_CCD", "") == "1"
_sq = os.environ.get("N0VTLA_SCENE_QUERY", "") == "1"
_carb = [kv for kv in os.environ.get("N0VTLA_CARB", "").split(";") if "=" in kv]

#   N0VTLA_RENDER=q16            -> camera render quality. Headless Isaac Lab renders at 1 sample per pixel and relies on
#                                   DLSS ray reconstruction to denoise; A100/H20 do not have it, so the cameras are grainy
#                                   (UniVTAC issue #16). q<spp> = settings from that issue with <spp> samples per pixel;
#                                   n<spp> = the same with the DL denoiser off (classic denoisers).
_render = os.environ.get("N0VTLA_RENDER", "")


def _apply_render(cfg):
    import re
    m = re.fullmatch(r"([qn])(\d+)", _render)
    if not m:
        raise ValueError(f"N0VTLA_RENDER={_render!r}: expected q<samples> or n<samples>, e.g. q16")
    r = cfg.render
    r.rendering_mode, r.antialiasing_mode, r.dlss_mode = "quality", "DLAA", 2
    r.enable_dl_denoiser = m[1] == "q"
    r.enable_direct_lighting = r.enable_shadows = r.enable_ambient_occlusion = True
    r.samples_per_pixel = int(m[2])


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
            if _sq:
                cfg.enable_scene_query_support = True
            if _render:
                _apply_render(cfg)
            print(f"[N0VTLA] override SimulationCfg: device={cfg.device} enable_ccd={cfg.physx.enable_ccd} "
                  f"scene_query={getattr(cfg, 'enable_scene_query_support', None)}", flush=True)
        if _carb:
            import carb
            st = carb.settings.get_settings()
            for kv in _carb:
                key, val = kv.split("=", 1)
                st.set(key.strip(), _carb_value(val.strip()))
                print(f"[N0VTLA] override carb {key.strip()} = {st.get(key.strip())!r}", flush=True)
        orig(self, cfg, *a, **k)
        if _render:
            import carb
            st = carb.settings.get_settings()
            keys = ("/rtx/rendermode", "/rtx/directLighting/sampledLighting/samplesPerPixel", "/rtx-transient/dldenoiser/enabled",
                    "/rtx/post/dlss/execMode", "/rtx/post/aa/op", "/rtx/indirectDiffuse/enabled")
            print(f"[N0VTLA] override render {_render}: " + ", ".join(f"{x}={st.get(x)!r}" for x in keys), flush=True)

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


# N0VTLA_REC=<every k steps> (needs N0VTLA_TRACE): record the first N0VTLA_REC_MOVES (4) moves of each seed
#   video: head + wrist camera, both tactile rgb_marker/depth, with step/poses overlay -> <trace>/s<seed>_rec.mp4
#   3d:    every uipc surface vertex (tube, holder, slot, gel pads ...) -> <trace>/s<seed>_uipc.npz and a
#          standalone three.js viewer <trace>/s<seed>_uipc.html (scripts/uipc_viewer.py)
#   N0VTLA_REC_PARTS="video,3d" (default both), N0VTLA_REC_FPS (30)
_rec_every = int(os.environ.get("N0VTLA_REC", "0") or 0)
_rec_moves = int(os.environ.get("N0VTLA_REC_MOVES", "4"))
_rec_parts = set(os.environ.get("N0VTLA_REC_PARTS", "video,3d").split(","))
_rec = {"seed": None, "frames": [], "pos": [], "meta": [], "tris": None, "labels": None, "names": None,
        "size": None, "errors": set()}


def _u8(a):
    import numpy as np
    a = np.asarray(a.cpu().numpy() if hasattr(a, "cpu") else a)
    if a.ndim == 3 and a.shape[-1] == 1:
        a = a[..., 0]
    if a.dtype == np.uint8:
        return a
    af = a.astype(np.float32)
    if a.ndim == 2:  # depth: normalize per frame
        lo, hi = float(af.min()), float(af.max())
        return ((af - lo) / ((hi - lo) or 1.0) * 255).astype(np.uint8)
    return (np.clip(af, 0, 1) * 255).astype(np.uint8) if af.max() <= 1.0 else np.clip(af, 0, 255).astype(np.uint8)


def _rec_err(where, e):
    if where not in _rec["errors"]:
        _rec["errors"].add(where)
        print(f"[N0VTLA] rec {where} error (reported once): {e!r}", flush=True)


def _rec_meta(task):
    m = {"step": int(getattr(task, "step_count", -1)), "move": _trace["n"] + 1}
    try:
        m["gripper"] = [round(float(x), 5) for x in task._robot_manager.get_gripper_center_pose().tolist()[:7]]
        m["fingers"] = [round(float(x), 5) for x in task._robot_manager.robot.data.joint_pos[0, -2:].tolist()]
        m["min_depth"] = [round(float(x), 3) for x in task._tactile_manager.get_min_depth().flatten().tolist()]
        pr = getattr(task, "prism", None)
        if pr is not None:
            m["obj"] = [round(float(x), 5) for x in pr.get_pose().tolist()[:7]]
    except Exception as e:
        _rec_err("meta", e)
    return m


def _rec_video_frame(task, meta):
    import cv2
    import numpy as np
    obs = task._get_observations()
    row1, row2 = [], []
    for cam in ("head", "wrist"):
        try:
            img = _u8(obs["observation"][cam]["rgb"])[..., :3]
            row1.append(cv2.resize(img, (int(img.shape[1] * 360 / img.shape[0]), 360)))
        except Exception:
            pass
    for kind in ("rgb_marker", "rgb", "depth"):
        for side in ("left_tactile", "right_tactile"):
            t = obs.get("tactile", {}).get(side, {})
            if kind not in t or (kind == "rgb" and "rgb_marker" in t):
                continue
            img = _u8(t[kind])
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB) if img.ndim == 2 else img[..., :3]
            img = cv2.resize(img, (int(img.shape[1] * 200 / img.shape[0]), 200))
            cv2.putText(img, f"{side.split('_')[0]} {kind}", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1)
            row2.append(img)
    rows = [np.concatenate(r, axis=1) for r in (row1, row2) if r]
    w = max(r.shape[1] for r in rows)
    rows = [np.pad(r, ((0, 0), (0, w - r.shape[1]), (0, 0))) for r in rows]
    info = np.zeros((44, w, 3), np.uint8)
    g, o = meta.get("gripper", [0] * 3), meta.get("obj", [0] * 3)
    cv2.putText(info, f"seed {_rec['seed']} step {meta['step']} move#{meta['move']}  gripper z={g[2]:.4f}  "
                f"fingers={meta.get('fingers')}  min_depth={meta.get('min_depth')}",
                (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cv2.putText(info, f"obj xyz=({o[0]:.4f}, {o[1]:.4f}, {o[2]:.4f})", (6, 37), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (255, 255, 255), 1)
    frame = np.concatenate([info] + rows, axis=0)
    if _rec["size"] is None:
        _rec["size"] = (frame.shape[1] // 2 * 2, frame.shape[0] // 2 * 2)
    frame = cv2.resize(frame, _rec["size"])
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(frame, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
    _rec["frames"].append(buf)


def _rec_geo_frame(task):
    import numpy as np
    us = task.uipc_sim
    surf = us.sio.simplicial_surface(2)
    pos = np.asarray(surf.positions().view(), dtype=np.float32).reshape(-1, 3)
    if _rec["tris"] is None:
        _rec["tris"] = np.asarray(surf.triangles().topo().view()).reshape(-1, 3).astype(np.int32)
        labels = np.full(len(pos), -1, np.int16)
        names = []
        offs = None
        try:
            offs = [int(x) for x in np.asarray(us._surf_vertex_offsets).flatten()]
            for o in us.uipc_objects:
                oid = int(o.obj_id)
                names.append(o.cfg.prim_path.split("/")[-1])
                labels[offs[oid - 1]:offs[oid]] = len(names) - 1
        except Exception as e:
            _rec_err("3d labels", e)
        if (labels < 0).any():
            names.append("other")
            labels[labels < 0] = len(names) - 1
        _rec["labels"], _rec["names"] = labels, names
        print(f"[N0VTLA] rec 3d: {len(pos)} surface verts, {len(_rec['tris'])} tris, objects "
              f"{ {n: int((labels == i).sum()) for i, n in enumerate(names)} } offsets={offs}", flush=True)
    _rec["pos"].append(pos)


def _rec_step(task):
    if not _rec_every or _trace["n"] >= _rec_moves or task.step_count % _rec_every:
        return
    meta = _rec_meta(task)
    _rec["meta"].append(meta)
    if "video" in _rec_parts:
        try:
            _rec_video_frame(task, meta)
        except Exception as e:
            _rec_err("video", e)
    if "3d" in _rec_parts:
        try:
            _rec_geo_frame(task)
        except Exception as e:
            _rec_err("3d", e)


def _rec_save():
    import json
    import time
    if not _rec["meta"]:
        return
    t0 = time.time()
    base = os.path.join(_trace_dir, f"s{_rec['seed']}")
    os.makedirs(_trace_dir, exist_ok=True)
    out = []
    if _rec["frames"]:
        try:
            import cv2
            fps = float(os.environ.get("N0VTLA_REC_FPS", "30"))
            for codec in ("avc1", "mp4v"):
                vw = cv2.VideoWriter(base + "_rec.mp4", cv2.VideoWriter_fourcc(*codec), fps, _rec["size"])
                if vw.isOpened():
                    break
            for buf in _rec["frames"]:
                vw.write(cv2.imdecode(buf, cv2.IMREAD_COLOR))
            vw.release()
            out.append(f"{base}_rec.mp4 ({len(_rec['frames'])} frames, {codec}, "
                       f"{os.path.getsize(base + '_rec.mp4') / 1e6:.1f} MB)")
        except Exception as e:
            _rec_err("video save", e)
    if _rec["pos"]:
        try:
            import numpy as np
            P = np.stack(_rec["pos"])
            lo = P.reshape(-1, 3).min(0)
            scale = np.maximum(P.reshape(-1, 3).max(0) - lo, 1e-6) / 65000.0
            q = (np.round((P - lo) / scale) - 32500).astype(np.int16)
            np.savez_compressed(base + "_uipc.npz", q=q, lo=lo, scale=scale, tris=_rec["tris"],
                                labels=_rec["labels"], names=np.array(_rec["names"]),
                                meta=np.array(json.dumps(_rec["meta"][:len(P)])), seed=str(_rec["seed"]))
            out.append(f"{base}_uipc.npz ({P.shape[0]} frames x {P.shape[1]} verts, "
                       f"{os.path.getsize(base + '_uipc.npz') / 1e6:.1f} MB)")
            import importlib.util
            spec = importlib.util.spec_from_file_location(
                "uipc_viewer", os.path.join(os.path.dirname(os.path.abspath(__file__)), "uipc_viewer.py"))
            viewer = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(viewer)
            viewer.build(base + "_uipc.npz", base + "_uipc.html")
            out.append(f"{base}_uipc.html ({os.path.getsize(base + '_uipc.html') / 1e6:.1f} MB)")
        except Exception as e:
            _rec_err("3d save", e)
    print(f"[N0VTLA] rec saved in {time.time() - t0:.1f}s: {'; '.join(out)}", flush=True)


def _rec_reset(seed):
    if _rec_every and _rec["seed"] is not None:
        _rec_save()
    _rec.update(seed=seed, frames=[], pos=[], meta=[], size=None)


if _rec_every and _trace_dir:
    import atexit
    atexit.register(lambda: _rec_save() if _rec["meta"] else None)


_att = []  # UipcIsaacAttachments instances (gel pad <-> finger)


def _shape(v):
    try:
        if hasattr(v, "shape"):
            return f"{type(v).__name__}{tuple(v.shape)}"
        if isinstance(v, (list, tuple)):
            return f"{type(v).__name__}[{len(v)}]"
        if isinstance(v, (int, float, str, bool)) or v is None:
            return repr(v)[:80]
    except Exception:
        pass
    return type(v).__name__


def _patch_attachments(mod):
    # gel pads are uipc FEM bodies held on the fingers only by these attachments: tet vertices within
    # attachment_points_radius of the finger collision mesh are pinned (SoftPositionConstraint) to aim
    # positions that follow the finger pose. Zero vertices = falling pad. In __init__ nothing is computed yet
    # (_is_initialized=False): the data appears in _initialize_impl, aims are produced by _compute_aim_positions.
    import numpy as np
    cls = mod.UipcIsaacAttachments
    _raw = {}
    # N0VTLA_ATTACH_RADIUS=<m>: experiment, replace attachment_points_radius passed to compute_attachment_data
    _att_radius = float(os.environ.get("N0VTLA_ATTACH_RADIUS", "0") or 0)
    # N0VTLA_ATTACH_SNAP=1: the pad is created at the finger pose of the robot's USD (zero) configuration, while the
    # first aim positions are already at the reset pose (~0.75 m away): the soft constraint then drags 83 vertices
    # across the scene and uipc takes ~25 s/step. Instead, whenever the attached vertices are really further than
    # N0VTLA_ATTACH_SNAP_DIST (m) from their aims, put the undeformed pad rigidly onto the aims (Kabsch).
    _snap = os.environ.get("N0VTLA_ATTACH_SNAP", "") == "1"
    _snap_dist = float(os.environ.get("N0VTLA_ATTACH_SNAP_DIST", "0.03") or 0.03)

    def _kabsch(src, dst):
        cs, cd = src.mean(0), dst.mean(0)
        u, _, vt = np.linalg.svd((src - cs).T @ (dst - cd))
        d = np.sign(np.linalg.det(vt.T @ u.T))
        rot = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
        return rot, cd - cs @ rot.T

    def _pad_now(self):
        # Current pad vertices straight from uipc. NOT data.nodal_pos_w: that is a lazy buffer (stale right after
        # reset/replay_frame) and it shares its storage with surf_nodal_pos_w (other vertex set/order).
        uo = self.uipc_object
        slot, _ = uo._uipc_sim.scene.geometries().find(uo.obj_id)
        return np.array(slot.geometry().positions().view(), dtype=float).reshape(-1, 3)

    def _pad_lag(self, aim):
        idx = list(self.attachment_points_idx)
        return float(np.linalg.norm(_pad_now(self)[idx] - np.asarray(aim, dtype=float).reshape(-1, 3), axis=1).max())

    def _maybe_snap(self, aim):
        idx = list(getattr(self, "attachment_points_idx", []) or [])
        if not idx or aim is None or len(aim) != len(idx):
            return
        aim = np.asarray(aim, dtype=float).reshape(-1, 3)
        lag = _pad_lag(self, aim)
        if lag <= _snap_dist:
            return
        # undeformed pad (as created) placed rigidly on the aims
        import torch
        rest = _np(self.uipc_object.init_vertex_pos).reshape(-1, 3)
        rot, t = _kabsch(rest[idx], aim)
        new = rest @ rot.T + t
        res = np.abs(new[idx] - aim).max()
        self.uipc_object.write_vertex_positions_to_sim(torch.tensor(new, dtype=torch.float64))
        n = self._n0_snaps = getattr(self, "_n0_snaps", 0) + 1
        if n <= 20 or n % 100 == 0:
            print(f"[N0VTLA] attach snap {_tag(self)} #{n} (aim call {getattr(self, '_n0_aim', '?')}): pad was {lag:.4f} m "
                  f"off, fit residual {res * 1000:.3f} mm, pad now {_bbox(new)}", flush=True)

    def _np(v):
        try:
            return np.asarray(v.detach().cpu().numpy() if hasattr(v, "detach") else v, dtype=float)
        except Exception:
            return None

    def _bbox(v):
        v = _np(v)
        if v is None or v.size == 0 or v.size % 3:
            return f"{_shape(v)}"
        v = v.reshape(-1, 3)
        return f"n={len(v)} min={np.round(v.min(0), 4).tolist()} max={np.round(v.max(0), 4).tolist()}"

    def _tag(self):
        return getattr(getattr(self, "cfg", None), "body_name", "?")

    def _state(self, where):
        try:
            idx = getattr(self, "attachment_points_idx", None)
            print(f"[N0VTLA] attach {where} {_tag(self)}: init={getattr(self, '_is_initialized', None)} "
                  f"n_points={None if idx is None else len(idx)} rigid_body_id={getattr(self, 'rigid_body_id', None)} "
                  f"offsets={_shape(getattr(self, 'attachment_offsets', None))} "
                  f"init_pos={_bbox(getattr(self, 'attachment_points_init_positions', None))}", flush=True)
            uo = getattr(self, "uipc_object", None)
            if uo is not None:
                print(f"[N0VTLA] attach {where} {_tag(self)} uipc_object attrs: " + ", ".join(
                    f"{kk}={_shape(vv)}" for kk, vv in vars(uo).items() if not kk.startswith("__"))[:1500], flush=True)
                for kk, vv in vars(uo).items():
                    if hasattr(vv, "shape") and len(getattr(vv, "shape", ())) >= 1 and "pos" in kk.lower():
                        print(f"[N0VTLA] attach {where} {_tag(self)} uipc_object.{kk} {_bbox(vv)}", flush=True)
            art = getattr(self, "isaaclab_rigid_object", None)
            if art is not None and hasattr(art, "find_bodies"):
                ids, names = art.find_bodies(self.cfg.body_name)
                pw = _np(art.data.body_pos_w)[0, ids]
                qw = _np(art.data.body_quat_w)[0, ids]
                print(f"[N0VTLA] attach {where} {_tag(self)} body {names} pos_w={np.round(pw, 4).tolist()} "
                      f"quat_w={np.round(qw, 4).tolist()}", flush=True)
        except Exception as e:
            print(f"[N0VTLA] attach {where} log error: {e!r}", flush=True)

    def wrap(name, fn_after):
        if not hasattr(cls, name):
            print(f"[N0VTLA] attach: no {name}", flush=True)
            return
        raw = inspect.getattr_static(cls, name)
        if isinstance(raw, (staticmethod, classmethod)):
            # e.g. compute_attachment_data is a staticmethod: keep its signature, log without self
            kind, fn = type(raw), raw.__func__
            _raw[name] = fn

            def ws(*a, **k):
                if name == "compute_attachment_data" and _att_radius and len(a) >= 4:
                    print(f"[N0VTLA] attach override radius {a[3]} -> {_att_radius}", flush=True)
                    a = (*a[:3], _att_radius, *a[4:])
                r = fn(*a, **k)
                try:
                    fn_after(None, r, a[1:] if kind is classmethod else a, k)
                except Exception as e:
                    print(f"[N0VTLA] attach {name} log error: {e!r}", flush=True)
                return r

            setattr(cls, name, kind(ws))
            print(f"[N0VTLA] attach: {name} is {kind.__name__}", flush=True)
            return
        orig = getattr(cls, name)

        def w(self, *a, **k):
            r = orig(self, *a, **k)
            try:
                fn_after(self, r, a, k)
            except Exception as e:
                print(f"[N0VTLA] attach {name} log error: {e!r}", flush=True)
            return r

        setattr(cls, name, w)

    def after_init(self, r, a, k):
        _att.append(self)
        cf = {f: getattr(self.cfg, f, None) for f in ("attachment_points_radius", "constraint_strength_ratio", "body_name",
                                                      "isaac_rigid_prim_path", "compute_attachment_data")}
        print(f"[N0VTLA] attach init #{len(_att)}: cfg={cf}", flush=True)

    def _usd_bbox(path_re, verts):
        # world bbox of the finger case prims from USD (all purposes: collision meshes are often guide/invisible)
        import re
        import omni.usd
        from pxr import Usd, UsdGeom
        stage = omni.usd.get_context().get_stage()
        rx = re.compile(path_re.replace("env_.*", "env_0"))
        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.proxy,
                                                          UsdGeom.Tokens.guide, UsdGeom.Tokens.render])
        v = _np(verts).reshape(-1, 3)
        for prim in stage.Traverse():
            ps = str(prim.GetPath())
            if not rx.fullmatch(ps):
                continue
            rng = cache.ComputeWorldBound(prim).ComputeAlignedRange()
            lo, hi = np.array(rng.GetMin()), np.array(rng.GetMax())
            d = np.linalg.norm(np.maximum(0, np.maximum(lo - v, v - hi)), axis=1)
            xf = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).ExtractTranslation()
            print(f"[N0VTLA] attach usd {ps}: xform_t={np.round(np.array(xf), 4).tolist()} bbox min={np.round(lo, 4).tolist()} "
                  f"max={np.round(hi, 4).tolist()} | gel->bbox dist min={d.min():.4f} max={d.max():.4f} inside={int((d == 0).sum())}",
                  flush=True)
            kids = [c for c in Usd.PrimRange(prim) if c.GetTypeName() == "Mesh" or c.HasAPI(__import__("pxr").UsdPhysics.CollisionAPI)]
            for c in kids[:8]:
                rr = cache.ComputeWorldBound(c).ComputeAlignedRange()
                print(f"[N0VTLA] attach usd   {c.GetPath()} [{c.GetTypeName()}] min={np.round(np.array(rr.GetMin()), 4).tolist()} "
                      f"max={np.round(np.array(rr.GetMax()), 4).tolist()}", flush=True)
        # gel pad prims as authored in USD
        for prim in stage.Traverse():
            ps = str(prim.GetPath())
            if "env_0" in ps and "gel" in ps.lower() and "case" not in ps.lower() and prim.GetTypeName() in ("Mesh", "TetrahedralMesh", "Xform"):
                rr = cache.ComputeWorldBound(prim).ComputeAlignedRange()
                if not rr.IsEmpty():
                    print(f"[N0VTLA] attach usd gel {ps} [{prim.GetTypeName()}] min={np.round(np.array(rr.GetMin()), 4).tolist()} "
                          f"max={np.round(np.array(rr.GetMax()), 4).tolist()}", flush=True)

    _seen = set()

    def after_compute(self, r, a, k):
        print(f"[N0VTLA] attach compute_attachment_data {_tag(self)}: args=[{', '.join(_shape(x) for x in a)}] "
              f"kw={ {kk: _shape(vv) for kk, vv in k.items()} } -> {_shape(r)}"
              + (f" items=[{', '.join(_shape(x) for x in r)}]" if isinstance(r, (list, tuple)) else ""), flush=True)
        if not _trace_dir or len(a) < 4 or not isinstance(a[0], str) or a[0] in _seen:  # geometry dump: trace runs only
            return
        _seen.add(a[0])
        print(f"[N0VTLA] attach gel verts {a[0].rsplit('/', 1)[-1]}: {_bbox(a[1])}", flush=True)
        try:
            _usd_bbox(a[0], a[1])
        except Exception as e:
            print(f"[N0VTLA] attach usd log error: {e!r}", flush=True)
        fn = _raw.get("compute_attachment_data")
        if fn is not None:  # how far are the pad vertices from the case collision: count found at growing radius
            out = []
            for rad in (0.001, 0.002, 0.005, 0.01, 0.02, 0.05):
                try:
                    rr = fn(a[0], a[1], a[2], rad, *a[4:], **k)
                    out.append(f"{rad * 1000:g}mm:{len(rr[0]) if isinstance(rr, (list, tuple)) else _shape(rr)}")
                except Exception as e:
                    out.append(f"{rad * 1000:g}mm:err {e!r}"[:120])
            print(f"[N0VTLA] attach radius sweep {a[0].rsplit('/', 1)[-1]}: " + " ".join(out), flush=True)

    def after_aim(self, r, a, k):
        c = getattr(self, "_n0_aim", 0) + 1
        self._n0_aim = c
        if c in (1, 2, 10) or c % 100 == 0:
            aim = r if r is not None else self.aim_positions
            lag = f"{_pad_lag(self, aim) * 1000:.2f} mm" if len(aim) else "n/a"
            print(f"[N0VTLA] attach aim {_tag(self)} call {c}: pad lag {lag} {_bbox(aim)}", flush=True)
        if _snap:
            try:
                _maybe_snap(self, r if r is not None else self.aim_positions)
            except Exception as e:
                print(f"[N0VTLA] attach snap error: {e!r}", flush=True)

    wrap("__init__", after_init)
    wrap("_initialize_impl", lambda self, r, a, k: _state(self, "after _initialize_impl"))
    wrap("compute_attachment_data", after_compute)
    wrap("_create_animation", lambda self, r, a, k: print(f"[N0VTLA] attach _create_animation {_tag(self)} -> {_shape(r)}", flush=True))
    wrap("_compute_aim_positions", after_aim)


def _patch_base_task(mod):
    bt = mod.BaseTask
    orig_move, orig_reset = bt.move, bt.reset

    def reset(self, *a, **k):
        _trace["seed"] = k.get("seed", a[0] if a else None)
        _trace["n"] = 0
        _rec_reset(_trace["seed"])
        return orig_reset(self, *a, **k)

    def move(self, *a, **k):
        r = orig_move(self, *a, **k)
        _trace["n"] += 1
        if _rec_every and _trace["n"] <= _rec_moves:
            _rec_save()  # after every recorded move: a crash/timeout later still leaves usable files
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
        _rec_step(self)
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


def _patch_app_launcher(mod):
    # N0VTLA_NO_LIVESTREAM=1: eval_policy.py hardcodes livestream=2. AppLauncher then loads the GUI experience
    # (isaaclab.python.rendering.kit: "headless and not livestream" is required for the headless one), which hangs on
    # Play in omni.usdphysicsui without a display, and pulls omni.kit.livestream.webrtc from the extension registry.
    al = mod.AppLauncher
    orig = al.__init__

    def __init__(self, launcher_args=None, **kwargs):
        if launcher_args is None:
            launcher_args = {}
        if isinstance(launcher_args, dict):
            launcher_args = {**launcher_args, "livestream": 0, "headless": True}
        else:
            launcher_args.livestream, launcher_args.headless = 0, True
        for k in ("livestream", "headless"):
            kwargs.pop(k, None)
        orig(self, launcher_args, **kwargs)
        print(f"[N0VTLA] override AppLauncher: livestream=0 headless=True experience="
              f"{os.path.basename(str(getattr(self, '_sim_experience_file', '?')))}", flush=True)

    al.__init__ = __init__


def _patch_insert_hole(mod):
    # N0VTLA_AIM_SHIFT_MM=<mm>: pre_move (scripted) brings the tube this far off the hole axis, in a per-seed random
    # horizontal direction; the hole itself, the success check and task.rng are untouched. The policy has to correct it.
    import numpy as np
    mm = float(os.environ["N0VTLA_AIM_SHIFT_MM"])
    task = mod.Task
    orig = task.pre_move

    def pre_move(self):
        seed = int(self.cfg.seed)
        ang = np.random.default_rng([max(seed, 0), 777]).uniform(0, 2 * np.pi)
        d = np.array([np.cos(ang), np.sin(ang), 0.0]) * mm / 1000.0
        slot, real = self.slot, self.slot.get_pose
        slot.get_pose = lambda *a, **k: real(*a, **k).add_bias(d, coord="world")
        try:
            r = orig(self)
        finally:
            del slot.get_pose
        for name in ("hole_pose", "target_pose"):
            setattr(self, name, getattr(self, name).add_bias(-d, coord="world"))
        off = np.asarray(self.prism.get_pose().p)[:2] - np.asarray(self.slot.get_pose().p)[:2]
        print(f"[N0VTLA] aim shift seed={seed}: asked {np.round(d[:2] * 1000, 1).tolist()} mm, "
              f"tube-hole xy offset now {np.round(off * 1000, 1).tolist()} mm", flush=True)
        return r

    task.pre_move = pre_move


# module name -> (attribute that must exist, patch function); patched once, at the first audit event
# after the module is loaded (a meta_path finder is bypassed once Kit installs its import machinery).
_patches = {}
if os.environ.get("N0VTLA_NO_LIVESTREAM") == "1":
    _patches["isaaclab.app.app_launcher"] = ("AppLauncher", _patch_app_launcher)
if float(os.environ.get("N0VTLA_AIM_SHIFT_MM") or 0):
    _patches["envs.insert_hole"] = ("Task", _patch_insert_hole)
if _dev or _noccd or _carb or _sq or _render:
    _patches["isaaclab.sim.simulation_context"] = ("SimulationContext", _patch_sim_context)
if _trace_dir:
    _patches["envs._base_task"] = ("BaseTask", _patch_base_task)
    _patches["envs.robot.curobo_planner"] = ("CuroboPlanner", _patch_planner)
    _patches["envs.utils.actor"] = ("ActorManager", _patch_actor_module)
    _patches["tacex_uipc.utils.mesh_gen"] = ("MeshGenerator", _patch_mesh_gen)
# physics fixes must also work without tracing (policy eval): uipc cfg overrides and gel-pad attachments
if _trace_dir or any(k.startswith("N0VTLA_UIPC_") for k in os.environ):
    _patches["tacex_uipc.sim.uipc_sim"] = ("UipcSim", _patch_uipc)
if _trace_dir or os.environ.get("N0VTLA_ATTACH_SNAP") == "1" or os.environ.get("N0VTLA_ATTACH_RADIUS"):
    _patches["tacex_uipc.sim.uipc_attachments"] = ("UipcIsaacAttachments", _patch_attachments)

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

    out.write(f"[N0VTLA] overrides armed: device={_dev or '-'} no_ccd={_noccd} scene_query={_sq} carb={_carb} trace={_trace_dir or '-'}\n")
    sys.addaudithook(_audit)

script = os.path.abspath(sys.argv[1])
sys.argv = sys.argv[1:]
sys.path[0] = os.path.dirname(script)  # as if started as `python <script>`
runpy.run_path(script, run_name="__main__")
