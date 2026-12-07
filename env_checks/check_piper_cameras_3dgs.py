"""P0 check: PiPER + table + fixed/wrist RGB (+ optional 3DGS background) on the RTX 4060.

World frame: z=0 is the table top; the PiPER base sits at the origin.

Phases (one process):
  1. hold     - zero targets under gravity; max joint drift
  2. command  - known joint targets; tracking error and settle time
  3. gripper  - open / close
  4. bench    - render loop with both RGB annotators; FPS, VRAM, RAM, dropped frames

Usage:
  python check_piper_cameras_3dgs.py --out runs/plain
  python check_piper_cameras_3dgs.py --splat-usd ../data/synthetic_splats/room_1m.usdz --out runs/gs1m
"""

import argparse
import json
import os
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repository root
import subprocess
import time

ap = argparse.ArgumentParser()
ap.add_argument("--robot-usd", default=os.path.join(REPO_ROOT,
    "third_party/piper_isaac_sim/piper_description/urdf/"
    "piper_description_v100_realsense_camera_v2/piper_description_v100_realsense_camera_v2.usd"))
ap.add_argument("--splat-usd", default=None)
ap.add_argument("--res", default="640x480")
ap.add_argument("--physics-hz", type=float, default=120.0)
ap.add_argument("--bench-steps", type=int, default=300)
ap.add_argument("--no-wrist", action="store_true")
ap.add_argument("--out", required=True)
args, _ = ap.parse_known_args()
os.makedirs(args.out, exist_ok=True)
W, H = (int(v) for v in args.res.split("x"))

from isaacsim import SimulationApp

t0 = time.time()
app = SimulationApp({"headless": True, "width": W, "height": H})
startup_s = time.time() - t0

import numpy as np
import omni.kit.app
import psutil
from PIL import Image
from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdPhysics, UsdShade

em = omni.kit.app.get_app().get_extension_manager()
em.set_extension_enabled_immediate("omni.usd.schema.usd_particle_field", True)

import isaacsim.core.experimental.utils.app as app_utils
import isaacsim.core.experimental.utils.stage as stage_utils
import omni.replicator.core as rep
from isaacsim.core.experimental.prims import Articulation
from isaacsim.core.simulation_manager import SimulationManager

proc = psutil.Process()
peak = {"rss_gb": 0.0, "vram_mb": 0, "sys_used_gb": 0.0, "swap_used_gb": 0.0}


def sample():
    vm, sw = psutil.virtual_memory(), psutil.swap_memory()
    s = {
        "rss_gb": proc.memory_info().rss / 1e9,
        "vram_mb": int(subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]).split()[0]),
        "sys_used_gb": (vm.total - vm.available) / 1e9,
        "swap_used_gb": sw.used / 1e9,
    }
    for k, v in s.items():
        peak[k] = max(peak[k], v)
    return {k: round(v, 2) for k, v in s.items()}


def color_mat(stage, path, rgb):
    mat = UsdShade.Material.Define(stage, path)
    sh = UsdShade.Shader.Define(stage, path + "/Shader")
    sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.6)
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    return mat


def box(stage, path, center, size, rgb=None, collide=True, rigid=False, mass=None):
    c = UsdGeom.Cube.Define(stage, path)
    c.CreateSizeAttr(1.0)
    c.AddTranslateOp().Set(Gf.Vec3d(*center))
    c.AddScaleOp().Set(Gf.Vec3f(*size))
    if rgb is not None:
        UsdShade.MaterialBindingAPI.Apply(c.GetPrim()).Bind(color_mat(stage, path + "_mat", rgb))
    if collide:
        UsdPhysics.CollisionAPI.Apply(c.GetPrim())
    if rigid:
        UsdPhysics.RigidBodyAPI.Apply(c.GetPrim())
        if mass:
            UsdPhysics.MassAPI.Apply(c.GetPrim()).CreateMassAttr(mass)
    return c


def camera(stage, path, focal_mm):
    cam = UsdGeom.Camera.Define(stage, path)
    cam.CreateFocalLengthAttr(focal_mm)
    cam.CreateHorizontalApertureAttr(20.955)
    cam.CreateVerticalApertureAttr(20.955 * H / W)
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.01, 50.0))
    return cam


def look_at(cam, eye, target):
    view = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*target), Gf.Vec3d(0, 0, 1))
    cam.AddTransformOp().Set(view.GetInverse())


# ---------------------------------------------------------------- scene
stage_utils.create_new_stage()
stage = stage_utils.get_current_stage()
UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
UsdGeom.SetStageMetersPerUnit(stage, 1.0)
UsdLux.DomeLight.Define(stage, "/World/Dome").CreateIntensityAttr(400)
sun = UsdLux.DistantLight.Define(stage, "/World/Sun")
sun.CreateIntensityAttr(1200)
sun.AddRotateXYZOp().Set(Gf.Vec3f(40, 0, 30))

TABLE_H = 0.75
box(stage, "/World/Ground", (0, 0, -TABLE_H - 0.05), (6, 6, 0.1), rgb=(0.4, 0.4, 0.4))
box(stage, "/World/Table", (0.25, 0, -TABLE_H / 2), (0.9, 1.2, TABLE_H), rgb=(0.55, 0.45, 0.35))
box(stage, "/World/Cube", (0.28, 0.08, 0.02), (0.04, 0.04, 0.04), rgb=(0.85, 0.1, 0.1), rigid=True, mass=0.05)
box(stage, "/World/Tray", (0.28, -0.18, 0.005), (0.14, 0.10, 0.01), rgb=(0.9, 0.75, 0.1))

if args.splat_usd:
    bg = UsdGeom.Xform.Define(stage, "/World/Background")
    bg.AddTranslateOp().Set(Gf.Vec3d(0.25, 0, -TABLE_H))
    stage.DefinePrim("/World/Background/splats").GetReferences().AddReference(os.path.abspath(args.splat_usd))
    UsdGeom.Imageable(stage.GetPrimAtPath("/World/Ground")).MakeInvisible()

robot = stage.DefinePrim("/World/piper", "Xform")
robot.GetReferences().AddReference(args.robot_usd)

cam_fixed = camera(stage, "/World/cam_fixed", 18.15)  # ~60 deg HFOV
look_at(cam_fixed, (0.95, 0.0, 0.55), (0.22, 0.0, 0.05))
cam_paths = ["/World/cam_fixed"]
if not args.no_wrist:
    # camera_link (RealSense convention): +X forward, +Z up -> USD camera looks down -Z, +Y up
    wrist = camera(stage, "/World/piper/camera_link/wrist_cam", 15.24)  # ~69 deg HFOV (D435 color)
    rot = Gf.Matrix4d(0, -1, 0, 0,
                      0, 0, 1, 0,
                      -1, 0, 0, 0,
                      0, 0, 0, 1)
    wrist.AddTransformOp().Set(rot)
    cam_paths.append("/World/piper/camera_link/wrist_cam")

app.update()
SimulationManager.setup_simulation(dt=1.0 / args.physics_hz, device="cuda:0")

annots = []
for p in cam_paths:
    rp = rep.create.render_product(p, (W, H))
    an = rep.AnnotatorRegistry.get_annotator("rgb")
    an.attach([rp])
    annots.append(an)

result = {"startup_s": round(startup_s, 1), "res": args.res, "physics_hz": args.physics_hz,
          "splat_usd": args.splat_usd, "cameras": cam_paths}
app_utils.play()
for _ in range(10):
    app.update()

arm = Articulation("/World/piper")
names = list(arm.dof_names)
lo, hi = (x.numpy()[0] for x in arm.get_dof_limits())
result["dof_names"] = names
result["dof_limits"] = {n: [round(float(a), 4), round(float(b), 4)] for n, a, b in zip(names, lo, hi)}
q = lambda: arm.get_dof_positions().numpy()[0].copy()
# The imported gripper drive is ~0.19 N/m with zero damping (undamped oscillation); override it.
kp, kd = (x.numpy()[0].copy() for x in arm.get_dof_gains())
result["imported_gains"] = {n: [round(float(a), 3), round(float(b), 3)] for n, a, b in zip(names, kp, kd)}
for n in ("joint7", "joint8"):
    kp[names.index(n)], kd[names.index(n)] = 2000.0, 100.0
arm.set_dof_gains(kp.reshape(1, -1), kd.reshape(1, -1))


def grab(tag):
    for i, an in enumerate(annots):
        d = an.get_data()
        if d is not None and getattr(d, "size", 0):
            Image.fromarray(np.asarray(d)[..., :3]).save(f"{args.out}/{tag}_{cam_paths[i].split('/')[-1]}.png")


# ---------------------------------------------------------------- 1. hold
q0 = q()
arm.set_dof_position_targets(q0.reshape(1, -1))
drift = np.zeros_like(q0)
for _ in range(int(2 * args.physics_hz)):
    app.update()
    drift = np.maximum(drift, np.abs(q() - q0))
result["hold_max_drift"] = {n: round(float(d), 5) for n, d in zip(names, drift)}
grab("hold")

# ---------------------------------------------------------------- 2. command
target = q0.copy()
cmd = {"joint1": 0.3, "joint2": 1.0, "joint3": -0.9, "joint4": 0.2, "joint5": 0.5, "joint6": -0.4}
for n, v in cmd.items():
    target[names.index(n)] = v
arm.set_dof_position_targets(target.reshape(1, -1))
settle = {n: None for n in cmd}
for k in range(int(3 * args.physics_hz)):
    app.update()
    e = np.abs(q() - target)
    for n in cmd:
        i = names.index(n)
        if settle[n] is None and e[i] < np.deg2rad(1.0):
            settle[n] = round((k + 1) / args.physics_hz, 3)
err = np.abs(q() - target)
result["command_final_err_deg"] = {n: round(float(np.rad2deg(err[names.index(n)])), 3) for n in cmd}
result["command_settle_s(<1deg)"] = settle
grab("command")

# ---------------------------------------------------------------- 3. gripper
g = [names.index(n) for n in ("joint7", "joint8") if n in names]
for label, val in (("open", 0.035), ("close", 0.0)):
    t = q()
    t[g[0]], t[g[1]] = val, -val
    target = t
    arm.set_dof_position_targets(target.reshape(1, -1))
    for _ in range(int(1.0 * args.physics_hz)):
        app.update()
    result[f"gripper_{label}"] = [round(float(x), 4) for x in q()[g]]
grab("gripper")

# ---------------------------------------------------------------- 4. render bench
mem_before = sample()
dropped, samples = 0, []
t = time.time()
for k in range(args.bench_steps):
    app.update()
    for an in annots:
        d = an.get_data()
        if d is None or getattr(d, "size", 0) != W * H * 4:
            dropped += 1
    if k % 50 == 0:
        samples.append(sample())
dt = time.time() - t
result["bench"] = {
    "steps": args.bench_steps,
    "fps": round(args.bench_steps / dt, 1),
    "realtime_factor": round(args.bench_steps / args.physics_hz / dt, 3),
    "dropped_frames": dropped,
    "mem_before": mem_before,
    "mem_end": sample(),
}
result["peak"] = {k: round(v, 2) for k, v in peak.items()}
app_utils.stop()
print("P0_RESULT", json.dumps(result), flush=True)
with open(f"{args.out}/result.json", "w") as f:
    json.dump(result, f, indent=2)
app.close()
