"""P0: load an official NuRec sample and render it in real time from training-view poses.

Two cameras sit at two recorded training poses with the capture intrinsics, rendering
portrait 480x640 (same pixel count as 640x480). Saves frames after a short warm-up,
then measures FPS / VRAM / RAM over a render loop.

Usage:
  python check_nurec_sample.py --scene bluefield_iphone --out runs/nurec_bluefield
  python check_nurec_sample.py --scene zh_lounge --out runs/nurec_lounge
"""

import argparse
import json
import os
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repository root
import subprocess
import time

ap = argparse.ArgumentParser()
ap.add_argument("--root", default=os.path.join(REPO_ROOT, "data/nurec"))
ap.add_argument("--scene", required=True)
ap.add_argument("--frames", default="0,200")
ap.add_argument("--res", default="480x640", help="WxH")
ap.add_argument("--warmup", type=int, default=60)
ap.add_argument("--steps", type=int, default=300)
ap.add_argument("--out", required=True)
args, _ = ap.parse_known_args()
os.makedirs(args.out, exist_ok=True)
W, H = (int(v) for v in args.res.split("x"))
meta = json.load(open(f"{args.root}/{args.scene}/demo/training_view.json"))
stage_path = os.path.join(args.root, meta["asset"])

from isaacsim import SimulationApp

t0 = time.time()
app = SimulationApp({"headless": True, "width": W, "height": H,
                     "extra_args": ["--enable", "omni.rtx.spg", "--/renderer/multiGpu/enabled=false"]})
startup_s = time.time() - t0

import numpy as np
import omni.kit.app
import psutil
from PIL import Image
from pxr import Gf, Sdf, UsdGeom

em = omni.kit.app.get_app().get_extension_manager()
for ext in ("omni.usd.schema.usd_particle_field", "isaacsim.replicator.nurec_utils"):
    em.set_extension_enabled_immediate(ext, True)

import isaacsim.core.experimental.utils.app as app_utils
import isaacsim.core.experimental.utils.stage as stage_utils
import omni.replicator.core as rep
from isaacsim.replicator.nurec_utils.render import ensure_identity_exposure
from isaacsim.replicator.nurec_utils.rendering_setup import classify_stage, setup_for_rendering

proc = psutil.Process()
peak = {"rss_gb": 0.0, "vram_mb": 0, "sys_used_gb": 0.0, "swap_used_gb": 0.0}


def sample():
    vm, sw = psutil.virtual_memory(), psutil.swap_memory()
    s = {"rss_gb": proc.memory_info().rss / 1e9,
         "vram_mb": int(subprocess.check_output(
             ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]).split()[0]),
         "sys_used_gb": (vm.total - vm.available) / 1e9, "swap_used_gb": sw.used / 1e9}
    for k, v in s.items():
        peak[k] = max(peak[k], v)
    return {k: round(v, 2) for k, v in s.items()}


t = time.time()
ok, stage = stage_utils.open_stage(stage_path)
open_s = time.time() - t
kinds = classify_stage(stage)
success, is_nurec, spg, problems = setup_for_rendering(stage)
result = {"scene": args.scene, "stage": stage_path, "startup_s": round(startup_s, 1), "open_s": round(open_s, 1),
          "kinds": kinds._asdict(), "setup_ok": success, "problems": problems, "res": args.res}

intr = meta["intrinsics"]
ha = 20.955
focal = intr["fx"] * ha / intr["width"]
va = ha * intr["height"] / intr["width"]
cams = []
for fid in (int(x) for x in args.frames.split(",")):
    fr = meta["frames"][fid]
    m = np.array(fr["camera_to_world_usd"])  # column-vector convention, USD camera axes
    path = f"/World/p0_cam_{fid}"
    cam = UsdGeom.Camera.Define(stage, path)
    cam.CreateFocalLengthAttr(focal)
    cam.CreateHorizontalApertureAttr(ha)
    cam.CreateVerticalApertureAttr(va)
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.01, 1000.0))
    cam.AddTransformOp().Set(Gf.Matrix4d(m.T.tolist()))
    ensure_identity_exposure(stage, path)  # same pass-through exposure as the official tool
    cams.append((path, fr["source_image"]))
result["cameras"] = cams

annots = []
for path, _ in cams:
    rp = rep.create.render_product(path, (W, H))
    an = rep.AnnotatorRegistry.get_annotator("rgb")
    an.attach([rp])
    annots.append(an)

app_utils.play()
t = time.time()
for _ in range(args.warmup):
    app.update()
result["warmup_s"] = round(time.time() - t, 1)
for (path, src), an in zip(cams, annots):
    d = an.get_data()
    if d is not None and getattr(d, "size", 0):
        Image.fromarray(np.asarray(d)[..., :3]).save(f"{args.out}/{path.split('/')[-1]}_{src}.png")

mem_before = sample()
dropped, t = 0, time.time()
for k in range(args.steps):
    app.update()
    for an in annots:
        d = an.get_data()
        if d is None or getattr(d, "size", 0) != W * H * 4:
            dropped += 1
    if k % 50 == 0:
        sample()
dt = time.time() - t
result["bench"] = {"steps": args.steps, "fps": round(args.steps / dt, 1), "dropped_frames": dropped,
                   "mem_before": mem_before, "mem_end": sample()}
result["peak"] = {k: round(v, 2) for k, v in peak.items()}
print("P0_NUREC", json.dumps(result), flush=True)
json.dump(result, open(f"{args.out}/result.json", "w"), indent=2)
app_utils.stop()
app.close()
