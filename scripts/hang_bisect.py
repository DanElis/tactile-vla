"""Minimal Isaac Lab scene to find what hangs `sim.reset()` -> SimulationContext.play() on the A100.

UniVTAC hangs in play() right after "PhysX ... Using CUDA device ordinal 0" and Replicator attaching
rgb + distance_to_image_plane annotators. This script rebuilds the same ingredients one by one
(no robot, no TacEx/uipc): PhysX on cpu/cuda, CCD on/off (UniVTAC uses enable_ccd=True), a camera
with rgb / rgb+depth. Run via scripts/hang_bisect.sh (each variant under its own timeout).

    python scripts/hang_bisect.py --device cuda:0 --ccd --camera rgbd
Prints "[BISECT] VERDICT OK|..." — if the process is killed by timeout there is no verdict line.
"""
import argparse
import time

from isaaclab.app import AppLauncher

p = argparse.ArgumentParser()
p.add_argument("--device", default="cuda:0", help="sim device: cpu or cuda:0")
p.add_argument("--ccd", action="store_true", help="PhysxCfg(enable_ccd=True) as in UniVTAC")
p.add_argument("--camera", default="none", choices=["none", "rgb", "rgbd"])
p.add_argument("--steps", type=int, default=30)
AppLauncher.add_app_launcher_args(p)
args = p.parse_args()
args.headless = True
args.enable_cameras = args.camera != "none"
t0 = time.time()


def log(msg):
    print(f"[BISECT] t={time.time() - t0:6.1f}s {msg}", flush=True)


log(f"variant: device={args.device} ccd={args.ccd} camera={args.camera}")
app = AppLauncher(args).app
log("app started")

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.sim import PhysxCfg, SimulationCfg, SimulationContext  # noqa: E402

sim = SimulationContext(SimulationCfg(dt=1 / 120, device=args.device, physx=PhysxCfg(enable_ccd=args.ccd)))
log(f"SimulationContext: device={sim.device} render_mode={sim.render_mode}")
sim_utils.GroundPlaneCfg().func("/World/ground", sim_utils.GroundPlaneCfg())
sim_utils.DomeLightCfg(intensity=2000.0).func("/World/light", sim_utils.DomeLightCfg(intensity=2000.0))
cube = sim_utils.CuboidCfg(
    size=(0.1, 0.1, 0.1),
    rigid_props=sim_utils.RigidBodyPropertiesCfg(),
    mass_props=sim_utils.MassPropertiesCfg(mass=0.5),
    collision_props=sim_utils.CollisionPropertiesCfg(),
    visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.8, 0.2, 0.2)),
)
cube.func("/World/cube", cube, translation=(0.0, 0.0, 0.5))

cam = None
if args.camera != "none":
    from isaaclab.sensors import Camera, CameraCfg

    types = ["rgb"] if args.camera == "rgb" else ["rgb", "distance_to_image_plane"]
    cam = Camera(CameraCfg(
        prim_path="/World/cam", update_period=0, height=240, width=320, data_types=types,
        spawn=sim_utils.PinholeCameraCfg(focal_length=24.0, clipping_range=(0.05, 20.0)),
        offset=CameraCfg.OffsetCfg(pos=(1.0, 0.0, 0.6), rot=(0.0, 0.2588, 0.0, 0.9659), convention="world"),
    ))
log("scene built, calling sim.reset() (this is where UniVTAC hangs)")
ts = time.time()
sim.reset()
log(f"sim.reset() done in {time.time() - ts:.1f}s")
for i in range(args.steps):
    sim.step()
    if cam is not None:
        cam.update(sim.get_physics_dt())
log(f"{args.steps} steps done")
if cam is not None:
    for k, v in cam.data.output.items():
        log(f"  {k}: shape={tuple(v.shape)} dtype={v.dtype} mean={v.float().mean().item():.3f}")
log("VERDICT OK")
app.close()
