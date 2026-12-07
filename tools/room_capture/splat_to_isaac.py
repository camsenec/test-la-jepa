"""Put a trained 3DGS PLY (ARKit / COLMAP world, Y-up, metres) into an Isaac Sim Z-up scene and check it.

    ~/dev/isaacsim/env_isaacsim/bin/python tools/room_capture/splat_to_isaac.py <run>/export_last.ply data/stray/<id>_pc \
        [--out <run>/usd] [--check]

Writes <out>/splat.usdc (usd_convert_gsplat, content left in the ARKit frame) and <out>/room.usda: a Z-up stage
whose /World/room Xform carries T_arkit_to_sim from <pc>/derived/report.json (floor at z=0, same frame as
polycam_fuse.py's mesh_zup.ply and table_tops). Reference room.usda (or /World/room) into an Isaac Lab scene.

--check starts Isaac Sim headless and
  1. renders the splat from a few held-out capture poses (every 8th image, as 3DGRUT's test split) and
     reports PSNR against the half-res photo and against 3DGRUT's own render of the same view,
  2. drops a 5 cm cube on the detected table top and renders an overview, to eyeball the alignment,
  3. times a render loop and reports RAM / VRAM.
Images go to <out>/check/ (they show the capture: keep them local).

Notes (docs/03_room_capture_3dgs.md): reference the splat with an untyped `def` (a typed `def Xform` overrides the
ParticleField type and nothing renders); the check cameras carry the principal point as aperture offsets
(without it Isaac is 0.5-0.9 px off); keep sortingModeHint zDepth for 3DGUT models (--sort only for experiments).
"""

import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("ply")
ap.add_argument("pc_root")
ap.add_argument("--out", default=None)
ap.add_argument("--gs_root", default=None, help="3DGRUT dataset (default: <pc_root without _pc>_gs)")
ap.add_argument("--check", action="store_true")
ap.add_argument("--views", default="4,12,24", help="test-split indices to render")
ap.add_argument("--res", default="960x720")
ap.add_argument("--steps", type=int, default=200)
ap.add_argument("--warmup", type=int, default=60, help="app updates before grabbing the check views")
ap.add_argument("--set", action="append", default=[], metavar="KEY=VAL",
                help="carb render setting applied before the first update, e.g. /rtx/rtpt/gaussian/maxGaussiansToAccumulate=-1")
ap.add_argument("--sort", default=None, choices=["zDepth", "cameraDistance", "rayHitDistance"],
                help="override the splat's sortingModeHint in room.usda")
ap.add_argument("--tag", default="", help="suffix for the check output dir")
ap.add_argument("--half", action="store_true", help="half-precision splat arrays (about half the file size)")
ap.add_argument("--debug_identity", action="store_true", help="leave the splat in the ARKit frame (diagnostics)")
args, _ = ap.parse_known_args()

PLY = os.path.abspath(args.ply)
PC = os.path.abspath(args.pc_root.rstrip("/"))
GSR = os.path.abspath(args.gs_root or PC.removesuffix("_pc") + "_gs")
OUT = os.path.abspath(args.out or os.path.join(os.path.dirname(PLY), "usd"))
os.makedirs(OUT, exist_ok=True)
rep_json = json.load(open(f"{PC}/derived/report.json"))
T = np.eye(4) if args.debug_identity else np.array(rep_json["T_arkit_to_sim"])

# ---------------------------------------------------------------- convert
import glob

prebundle = glob.glob(os.path.join(sys.prefix, "lib/python3.*/site-packages/isaacsim/extscache/"
                                               "omni.kit.converter.gsplat-*/pip_prebundle"))[0]
cmd = [sys.executable, "-m", "usd_convert_gsplat", "-i", PLY, "-o", f"{OUT}/splat.usdc", "-n", "splat",
       "--up-axis", "Z"] + (["--half-precision"] if args.half else [])
subprocess.run(cmd, check=True, env={**os.environ, "PYTHONPATH": prebundle}, stdout=subprocess.DEVNULL)
sort_line = f'\n            uniform token sortingModeHint = "{args.sort}"' if args.sort else ""
rows = ", ".join("(" + ", ".join(f"{v:.9g}" for v in T.T[i]) + ")" for i in range(4))  # USD: row vectors
open(f"{OUT}/room.usda", "w").write(f"""#usda 1.0
(
    defaultPrim = "World"
    metersPerUnit = 1
    upAxis = "Z"
)

def Xform "World"
{{
    def Xform "room" (
        doc = "3DGS from {os.path.basename(PLY)}; ARKit world -> sim (floor z=0) via report.json T_arkit_to_sim"
    )
    {{
        matrix4d xformOp:transform = ( {rows} )
        uniform token[] xformOpOrder = ["xformOp:transform"]

        def "splat" (
            prepend references = @./splat.usdc@
        )
        {{{sort_line}
        }}
    }}
}}
""")
print(f"wrote {OUT}/splat.usdc ({os.path.getsize(f'{OUT}/splat.usdc') / 1e6:.0f} MB) and {OUT}/room.usda")
if not args.check:
    sys.exit(0)

# ---------------------------------------------------------------- check in Isaac Sim
W, H = (int(v) for v in args.res.split("x"))
CHK = f"{OUT}/check{'_' + args.tag if args.tag else ''}"
os.makedirs(CHK, exist_ok=True)

from isaacsim import SimulationApp

app = SimulationApp({"headless": True, "width": W, "height": H,
                     "extra_args": ["--enable", "omni.rtx.spg", "--/renderer/multiGpu/enabled=false"]})

import omni.kit.app
import omni.usd
import psutil
from PIL import Image
from pxr import Gf, Sdf, UsdGeom, UsdLux

em = omni.kit.app.get_app().get_extension_manager()
for ext in ("omni.usd.schema.usd_particle_field", "isaacsim.replicator.nurec_utils"):
    em.set_extension_enabled_immediate(ext, True)

import isaacsim.core.experimental.utils.app as app_utils
import isaacsim.core.experimental.utils.stage as stage_utils
import omni.replicator.core as rep
from isaacsim.replicator.nurec_utils.render import ensure_identity_exposure
from isaacsim.replicator.nurec_utils.rendering_setup import setup_for_rendering

ok, stage = stage_utils.open_stage(f"{OUT}/room.usda")
assert ok
print("setup_for_rendering:", setup_for_rendering(stage))
import carb

SHOW = ["/rtx/rendermode", "/rtx/raytracing/gaussian/maxIntersections", "/rtx/raytracing/gaussian/selfShadowDistance",
        "/rtx/rtpt/gaussian/maxGaussiansToAccumulate", "/rtx/rtpt/gaussian/accumulatedDepth/enabled",
        "/rtx/rtpt/gaussian/accumulatedAlbedo/enabled", "/rtx/rtpt/gaussian/skipTonemapping/enabled"]
print("render settings (before --set):", {k: carb.settings.get_settings().get(k) for k in SHOW})
for kv in args.set:
    k, v = kv.split("=", 1)
    v = {"true": True, "false": False}.get(v.lower(), v)
    if isinstance(v, str):
        try:
            v = int(v)
        except ValueError:
            try:
                v = float(v)
            except ValueError:
                pass
    carb.settings.get_settings().set(k, v)
    print("set", k, repr(v))

# capture poses (COLMAP W2C, OpenCV axes) of the 3DGRUT test split
lines = [ln for ln in open(f"{GSR}/sparse/0/images.txt") if not ln.startswith("#")]
recs = [lines[k].split() for k in range(0, len(lines), 2)]
cam = open(f"{GSR}/sparse/0/cameras.txt").read().split()
CW, CH, fx, fy, cx, cy = int(cam[2]), int(cam[3]), *map(float, cam[4:8])
test = recs[::8]


def c2w_cv(r):
    from scipy.spatial.transform import Rotation
    qw, qx, qy, qz, tx, ty, tz = map(float, r[1:8])
    M = np.eye(4)
    M[:3, :3] = Rotation.from_quat([qx, qy, qz, qw]).as_matrix()
    M[:3, 3] = [tx, ty, tz]
    return np.linalg.inv(M)


CV2GL = np.diag([1.0, -1, -1, 1])
HA = 20.955


def make_cam(path, c2w_usd):
    c = UsdGeom.Camera.Define(stage, path)
    c.CreateFocalLengthAttr(fx * HA / CW)
    c.CreateHorizontalApertureAttr(HA)
    c.CreateVerticalApertureAttr(HA * CH / CW * fx / fy)
    # principal point: u0 = W/2 - offH * W/HA, v0 = H/2 + offV * H/VA (COLMAP pixel-centre convention, +0.5)
    c.CreateHorizontalApertureOffsetAttr((CW / 2 - cx) * HA / CW)
    c.CreateVerticalApertureOffsetAttr((cy - CH / 2) * HA / CW * fx / fy)
    c.CreateClippingRangeAttr(Gf.Vec2f(0.01, 100.0))
    c.AddTransformOp().Set(Gf.Matrix4d(c2w_usd.T.tolist()))
    ensure_identity_exposure(stage, path)
    return path


proc = psutil.Process()


def mem():
    vm, sw = psutil.virtual_memory(), psutil.swap_memory()
    vram = int(subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used",
                                        "--format=csv,noheader,nounits"]).split()[0])
    return {"rss_gb": round(proc.memory_info().rss / 1e9, 2), "sys_used_gb": round((vm.total - vm.available) / 1e9, 2),
            "swap_gb": round(sw.used / 1e9, 2), "vram_mb": vram}


def psnr(a, b):
    return float(10 * np.log10(255.0 ** 2 / np.mean((a.astype(float) - b.astype(float)) ** 2)))


views = [int(v) for v in args.views.split(",")]
cams = [make_cam(f"/World/check_cam_{i}", T @ c2w_cv(test[i]) @ CV2GL) for i in views]
annots = []
for p in cams:
    an = rep.AnnotatorRegistry.get_annotator("rgb")
    an.attach([rep.create.render_product(p, (W, H))])
    annots.append(an)
app_utils.play()
for _ in range(args.warmup):
    app.update()
run_dir = os.path.dirname(PLY)
result = {"settings": args.set, "warmup": args.warmup, "views": []}
for i, an in zip(views, annots):
    img = np.asarray(an.get_data())[..., :3]
    name = test[i][9]
    gt = np.asarray(Image.open(f"{GSR}/images_{CW // W}/{name}").convert("RGB"))
    ref_p = f"{run_dir}/ours_30000/renders/{i:05d}.png"
    ref = Image.open(ref_p).convert("RGB") if os.path.exists(ref_p) else None
    ref = np.asarray(ref.resize((W, H), Image.BOX) if ref is not None and ref.size != (W, H) else ref) \
        if ref is not None else None  # a full-res model's renders are compared at the check resolution
    Image.fromarray(np.hstack([gt, img] + ([ref] if ref is not None else []))).save(f"{CHK}/view_{i:02d}.jpg")
    result["views"].append({"test_idx": i, "image": name, "psnr_vs_photo": round(psnr(img, gt), 2),
                            "psnr_vs_3dgrut": round(psnr(img, ref), 2) if ref is not None else None,
                            "mean_rgb_isaac": img.reshape(-1, 3).mean(0).round(1).tolist(),
                            "mean_rgb_3dgrut": ref.reshape(-1, 3).mean(0).round(1).tolist() if ref is not None
                            else None})

t = time.time()
for _ in range(args.steps):
    app.update()
    for an in annots:
        an.get_data()
result["bench"] = {"cameras": len(annots), "res": args.res, "fps": round(args.steps / (time.time() - t), 1),
                   "mem": mem()}

# overview with a 5 cm cube on the detected table top
tt = rep_json["table_tops"][0] if rep_json.get("table_tops") else None
if tt and not args.debug_identity:
    target = np.array([*tt["center_xy"], tt["z"]])
    cube = UsdGeom.Cube.Define(stage, "/World/marker")
    cube.CreateSizeAttr(0.05)
    cube.AddTranslateOp().Set(Gf.Vec3d(*(target + [0, 0, 0.025])))
    cube.CreateDisplayColorAttr([Gf.Vec3f(1, 0, 0)])
    UsdLux.DomeLight.Define(stage, "/World/dome").CreateIntensityAttr(1000)
    centers = np.array([(T @ c2w_cv(r))[:3, 3] for r in recs])
    far = centers[np.argmax(np.linalg.norm(centers[:, :2] - target[:2], axis=1))]
    eye = target + 0.8 * (far - target) + [0, 0, 0.4]
    view = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*target), Gf.Vec3d(0, 0, 1))
    p = make_cam("/World/overview_cam", np.array(view.GetInverse()).T)
    an = rep.AnnotatorRegistry.get_annotator("rgb")
    an.attach([rep.create.render_product(p, (W, H))])
    for _ in range(30):
        app.update()
    Image.fromarray(np.asarray(an.get_data())[..., :3]).save(f"{CHK}/overview_table_cube.jpg")
    result["overview"] = {"eye": eye.round(3).tolist(), "target": target.round(3).tolist()}

print("SPLAT_CHECK", json.dumps(result), flush=True)
json.dump(result, open(f"{CHK}/result.json", "w"), indent=2)
app_utils.stop()
app.close()
