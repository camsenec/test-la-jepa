"""Capture Isaac Sim GUI screenshots (full app window) for docs/learning_guide.html.

Needs a display:  DISPLAY=:1 XAUTHORITY=/run/user/1000/gdm/Xauthority python tools/figures/make_gui_screens.py
Outputs docs/img/ui_start.jpg, isaacsim_gui_piper.jpg, ui_gs.jpg, ui_composite.jpg
"""

import os
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repository root
import sys

from isaacsim import SimulationApp

KIT = os.path.join(os.path.dirname(__import__("isaacsim").__file__), "apps", "isaacsim.exp.full.kit")
app = SimulationApp(
    {"headless": False, "window_width": 1920, "window_height": 1080, "width": 1280, "height": 720,
     "extra_args": ["--enable", "omni.rtx.spg", "--/renderer/multiGpu/enabled=false"]},
    experience=KIT,
)

import numpy as np
import omni.kit.app
import omni.kit.renderer.capture
import omni.timeline
import omni.usd
from omni.kit.viewport.utility.camera_state import ViewportCameraState
from PIL import Image
from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdPhysics, UsdShade

em = omni.kit.app.get_app().get_extension_manager()
for ext in ("omni.usd.schema.usd_particle_field", "isaacsim.replicator.nurec_utils"):
    em.set_extension_enabled_immediate(ext, True)
from isaacsim.replicator.nurec_utils.render import ensure_identity_exposure

ROOT = REPO_ROOT
OUT = f"{ROOT}/docs/img"
ROOM = f"{ROOT}/data/nurec/bluefield_iphone/usd/bluefield_iphone_lumina_dense.usdz"
ROBOT = (f"{ROOT}/third_party/piper_isaac_sim/piper_description/urdf/"
         "piper_description_v100_realsense_camera_v2/piper_description_v100_realsense_camera_v2.usd")
ctx = omni.usd.get_context()
cap = omni.kit.renderer.capture.acquire_renderer_capture_interface()


def wait(n):
    for _ in range(n):
        app.update()


def grab(name):
    wait(30)
    png = f"{OUT}/{name}.png"
    cap.capture_next_frame_swapchain(png)
    wait(8)
    cap.wait_async_capture()
    wait(4)
    Image.open(png).convert("RGB").save(f"{OUT}/{name}.jpg", quality=85)
    os.remove(png)
    print("saved", name, flush=True)


def view(eye, target):
    st = ViewportCameraState()
    st.set_position_world(Gf.Vec3d(*eye), True)
    st.set_target_world(Gf.Vec3d(*target), True)


def select(*paths):
    ctx.get_selection().set_selected_prim_paths(list(paths), True)


def open_stage(path):
    ctx.open_stage(path)
    wait(240)


SHOTS = sys.argv[1:] or ["piper", "gs", "composite"]
wait(400)

# 2) PiPER USD opened like a double-click in the Content browser; a joint selected
if "piper" in SHOTS:
    open_stage(ROBOT)
    wait(200)
    from omni.kit.viewport.utility import frame_viewport_prims, get_active_viewport

    frame_viewport_prims(get_active_viewport(), ["/piper_camera"])
    wait(60)
    select("/piper_camera/joints/joint7")
    grab("isaacsim_gui_piper")
    if SHOTS == ["piper"]:
        app.close()
        sys.exit(0)

# 3) the 3DGS USDZ opened; the particle-field prim selected
open_stage(ROOM)
ensure_identity_exposure(ctx.get_stage(), "/OmniverseKit_Persp")
view((-0.6, -1.2, 1.85), (0.6, 0.6, -0.6))
select("/World/gaussians/Gaussians/gaussians")
wait(200)
grab("ui_gs")

# 4) composite stage: room + PiPER + objects added as references
ctx.new_stage()
wait(60)
stage = ctx.get_stage()
UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
UsdGeom.SetStageMetersPerUnit(stage, 1.0)
UsdGeom.Xform.Define(stage, "/World")
UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")
UsdLux.DomeLight.Define(stage, "/World/Dome").CreateIntensityAttr(0.55)
sun = UsdLux.DistantLight.Define(stage, "/World/Sun")
sun.CreateIntensityAttr(1.6)
sun.AddRotateXYZOp().Set(Gf.Vec3f(25, 10, 40))
room = UsdGeom.Xform.Define(stage, "/World/Room")
room.AddTranslateOp().Set(Gf.Vec3d(-0.03, -0.15, 0.0))
stage.DefinePrim("/World/Room/scan").GetReferences().AddReference(ROOM)


def mat(path, rgb):
    m = UsdShade.Material.Define(stage, path)
    sh = UsdShade.Shader.Define(stage, path + "/Shader")
    sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
    m.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    return m


def box(path, lo, hi, rgb, visible=True, collide=False):
    c = UsdGeom.Cube.Define(stage, path)
    c.CreateSizeAttr(1.0)
    lo, hi = np.array(lo), np.array(hi)
    c.AddTranslateOp().Set(Gf.Vec3d(*((lo + hi) / 2)))
    c.AddScaleOp().Set(Gf.Vec3f(*(hi - lo)))
    UsdShade.MaterialBindingAPI.Apply(c.GetPrim()).Bind(mat(path + "_mat", rgb))
    if collide:
        UsdPhysics.CollisionAPI.Apply(c.GetPrim())
    if not visible:
        UsdGeom.Imageable(c).MakeInvisible()


UsdGeom.Xform.Define(stage, "/World/Collision")
UsdGeom.Xform.Define(stage, "/World/Objects")
box("/World/Collision/TableTop", (-0.13, -0.35, -0.04), (1.17, 0.35, 0.0), (0.2, 0.55, 0.95), visible=False, collide=True)
box("/World/Objects/Cube", (0.28, -0.02, 0.0), (0.32, 0.02, 0.04), (0.85, 0.08, 0.08))
box("/World/Objects/Tray", (0.26, -0.27, 0.0), (0.40, -0.17, 0.01), (0.95, 0.78, 0.1))
stage.DefinePrim("/World/piper", "Xform").GetReferences().AddReference(ROBOT)
wait(120)
for j, v in {"joint2": 85.0, "joint3": -60.0, "joint5": 62.0}.items():
    stage.GetPrimAtPath(f"/World/piper/joints/{j}").GetAttribute("drive:angular:physics:targetPosition").Set(v)
ensure_identity_exposure(stage, "/OmniverseKit_Persp")
view((1.42, 0.54, 0.65), (0.10, 0.0, 0.0))
select("/World/piper")
tl = omni.timeline.get_timeline_interface()
tl.play()
wait(300)
tl.pause()
grab("ui_composite")
tl.stop()
app.close()
