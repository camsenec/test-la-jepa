"""Render concept images for docs/learning_guide.html (headless).

Scene: the official bluefield_iphone 3DGS room (table top at z~0 after ChArUco alignment),
PiPER on the table end, a red cube and a yellow tray as meshes, an invisible table collision box.

Outputs (docs/img/): gs_room.jpg, gs_dots.jpg, gs_offview.jpg, layer_visual.jpg,
layer_geometry.jpg, layer_composite.jpg, composite_wrist.jpg, composite_wide.jpg
"""

import os
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repository root

from isaacsim import SimulationApp

app = SimulationApp({"headless": True, "width": 1280, "height": 720,
                     "extra_args": ["--enable", "omni.rtx.spg", "--/renderer/multiGpu/enabled=false"]})

import numpy as np
import omni.kit.app
from PIL import Image
from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdPhysics, UsdShade, Vt

em = omni.kit.app.get_app().get_extension_manager()
for ext in ("omni.usd.schema.usd_particle_field", "isaacsim.replicator.nurec_utils"):
    em.set_extension_enabled_immediate(ext, True)

import isaacsim.core.experimental.utils.app as app_utils
import isaacsim.core.experimental.utils.stage as stage_utils
import omni.replicator.core as rep
from isaacsim.core.simulation_manager import SimulationManager
from isaacsim.replicator.nurec_utils.render import ensure_identity_exposure

ROOT = REPO_ROOT
OUT = f"{ROOT}/docs/img"
os.makedirs(OUT, exist_ok=True)
ROOM = f"{ROOT}/data/nurec/bluefield_iphone/usd/bluefield_iphone_lumina_dense.usdz"
ROBOT = (f"{ROOT}/third_party/piper_isaac_sim/piper_description/urdf/"
         "piper_description_v100_realsense_camera_v2/piper_description_v100_realsense_camera_v2.usd")
ROOM_SHIFT = (-0.03, -0.15, 0.0)  # robot stays at the world origin; move the room so the table is under it
W, H = 1280, 720

stage_utils.create_new_stage()
stage = stage_utils.get_current_stage()
UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
UsdGeom.SetStageMetersPerUnit(stage, 1.0)
UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")
UsdLux.DomeLight.Define(stage, "/World/Dome").CreateIntensityAttr(0.55)  # identity exposure: radiance ~ 1
sun = UsdLux.DistantLight.Define(stage, "/World/Sun")
sun.CreateIntensityAttr(1.6)
sun.AddRotateXYZOp().Set(Gf.Vec3f(25, 10, 40))

room = UsdGeom.Xform.Define(stage, "/World/Room")
room.AddTranslateOp().Set(Gf.Vec3d(*ROOM_SHIFT))
stage.DefinePrim("/World/Room/scan").GetReferences().AddReference(ROOM)


def material(path, rgb, opacity=1.0):
    mat = UsdShade.Material.Define(stage, path)
    sh = UsdShade.Shader.Define(stage, path + "/Shader")
    sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.55)
    sh.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(opacity)
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    return mat


def box(path, lo, hi, rgb, opacity=1.0, collide=False):
    c = UsdGeom.Cube.Define(stage, path)
    c.CreateSizeAttr(1.0)
    lo, hi = np.array(lo), np.array(hi)
    c.AddTranslateOp().Set(Gf.Vec3d(*((lo + hi) / 2)))
    c.AddScaleOp().Set(Gf.Vec3f(*(hi - lo)))
    UsdShade.MaterialBindingAPI.Apply(c.GetPrim()).Bind(material(path + "_mat", rgb, opacity))
    if collide:
        UsdPhysics.CollisionAPI.Apply(c.GetPrim())
    return c


sx, sy, _ = ROOM_SHIFT
UsdGeom.Xform.Define(stage, "/World/Proxy")
UsdGeom.Xform.Define(stage, "/World/Objects")
# Geometry layer: table top and floor proxies (from the splat point distribution)
table = box("/World/Proxy/Table", (-0.10 + sx, -0.20 + sy, -0.04), (1.20 + sx, 0.50 + sy, 0.0), (0.2, 0.55, 0.95), 0.55, True)
floor = box("/World/Proxy/Floor", (-2.0, -2.5, -0.78), (2.2, 2.4, -0.74), (0.2, 0.75, 0.45), 0.45, True)
# Dynamic layer
cube = box("/World/Objects/Cube", (0.28, -0.02, 0.0), (0.32, 0.02, 0.04), (0.85, 0.08, 0.08))
tray = box("/World/Objects/Tray", (0.26, -0.27, 0.0), (0.40, -0.17, 0.01), (0.95, 0.78, 0.1))
robot = stage.DefinePrim("/World/piper", "Xform")
robot.GetReferences().AddReference(ROBOT)

# reaching pose (deg), drives authored in USD; settles under physics
targets = {"joint1": 0.0, "joint2": 85.0, "joint3": -60.0, "joint4": 0.0, "joint5": 62.0, "joint6": 0.0}
app.update()
for j, v in targets.items():
    p = stage.GetPrimAtPath(f"/World/piper/joints/{j}")
    p.GetAttribute("drive:angular:physics:targetPosition").Set(v)

cam = UsdGeom.Camera.Define(stage, "/World/DocCam")
cam.CreateFocalLengthAttr(14.0)
cam.CreateHorizontalApertureAttr(20.955)
cam.CreateVerticalApertureAttr(20.955 * H / W)
cam.CreateClippingRangeAttr(Gf.Vec2f(0.01, 1000.0))
cam_xf = cam.AddTransformOp()
ensure_identity_exposure(stage, "/World/DocCam")

# wrist camera on the robot (RealSense +X forward -> USD -Z forward)
wcam = UsdGeom.Camera.Define(stage, "/World/piper/camera_link/wrist_cam")
wcam.CreateFocalLengthAttr(20.955 / 2 / np.tan(np.radians(69) / 2))
wcam.CreateHorizontalApertureAttr(20.955)
wcam.CreateVerticalApertureAttr(20.955 * H / W)
wcam.CreateClippingRangeAttr(Gf.Vec2f(0.01, 1000.0))
wcam.AddTransformOp().Set(Gf.Matrix4d(0, -1, 0, 0, 0, 0, 1, 0, -1, 0, 0, 0, 0, 0, 0, 1))
ensure_identity_exposure(stage, "/World/piper/camera_link/wrist_cam")

app.update()
SimulationManager.setup_simulation(dt=1 / 60, device="cuda:0")
rp = rep.create.render_product("/World/DocCam", (W, H))
an = rep.AnnotatorRegistry.get_annotator("rgb")
an.attach([rp])
rpw = rep.create.render_product("/World/piper/camera_link/wrist_cam", (W, H))
anw = rep.AnnotatorRegistry.get_annotator("rgb")
anw.attach([rpw])
app_utils.play()
for _ in range(150):  # let the arm settle into the reaching pose
    app.update()


def look(eye, target):
    view = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*target), Gf.Vec3d(0, 0, 1))
    cam_xf.Set(view.GetInverse())


def vis(path, on):
    img = UsdGeom.Imageable(stage.GetPrimAtPath(path))
    img.MakeVisible() if on else img.MakeInvisible()


def shot(name, annot=an, warm=40):
    for _ in range(warm):
        app.update()
    d = np.asarray(annot.get_data())[..., :3]
    Image.fromarray(d).save(f"{OUT}/{name}.jpg", quality=86)
    print("saved", name, flush=True)


V_MAIN = ((0.80, 1.00, 0.45), (0.18, -0.02, 0.05))
V_WIDE = ((1.42, 0.54, 0.65), (0.10, 0.0, 0.0))

# 1) room only, a captured-like viewpoint
for p in ("/World/piper", "/World/Objects", "/World/Proxy"):
    vis(p, False)
look(*V_WIDE)
shot("gs_room")
# 2) off-trajectory viewpoint (outside the captured path) -> artifacts
look((0.55, 0.05, -0.62), (2.0, 1.2, -0.35))  # under the table, never captured
shot("gs_offview")
look((-0.6, -1.2, 1.85), (0.6, 0.6, -0.6))  # up near the ceiling corner
shot("gs_offview2")
# 3) layers from the main viewpoint (the room is never re-shown after hiding: particle fields
#    do not come back reliably after a visibility toggle)
look(*V_MAIN)
shot("layer_visual")
vis("/World/piper", True)
vis("/World/Objects", True)
shot("layer_composite")
look(*V_WIDE)
shot("composite_wide")
shot("composite_wrist", annot=anw)

# 4) "it is made of blobs": shrink every Gaussian so the individual splats show
vis("/World/piper", False)
vis("/World/Objects", False)
g = stage.GetPrimAtPath("/World/Room/scan/gaussians/Gaussians/gaussians")
attr = g.GetAttribute("scalesh")
orig = attr.Get()
sc = np.array(orig, dtype=np.float32) * 0.18
attr.Set(Vt.Vec3hArray.FromNumpy(sc.astype(np.float16)))
look((0.95, 0.55, 0.35), (0.25, 0.10, -0.05))
shot("gs_dots", warm=60)
attr.Set(orig)
look((0.95, 0.55, 0.35), (0.25, 0.10, -0.05))
shot("gs_dots_ref", warm=60)

# 5) geometry layer only
vis("/World/Room", False)
vis("/World/Proxy", True)
vis("/World/piper", True)
vis("/World/Objects", True)
look(*V_MAIN)
shot("layer_geometry")
app_utils.stop()
app.close()
