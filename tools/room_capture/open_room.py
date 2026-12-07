"""Open a room.usda from tools/room_capture/splat_to_isaac.py in the Isaac Sim GUI, with the splat rendering set up.

    DISPLAY=:1 ~/dev/isaacsim/env_isaacsim/bin/python tools/room_capture/open_room.py <run>/usd/room.usda [--cube]

- DISPLAY=:1 puts the window on the laptop's own desktop (needed when launched from an SSH / VS Code terminal).
- The stock app does not load the splat schema (omni.usd.schema.usd_particle_field), so File > Open of room.usda in a
  plain `isaacsim` session renders nothing. This script enables it (and omni.rtx.spg / nurec_utils) first.
- The viewport starts at the overview pose of the last `splat_to_isaac.py --check` run (above the room, looking at
  the table top), when one exists next to room.usda.
- --cube adds the 5 cm red cube on the detected table top (session layer only; room.usda is not modified).
- Close the window (or Ctrl+C) to quit. Startup takes about a minute; RAM about 7 GB.
"""

import argparse
import glob
import json
import os

ap = argparse.ArgumentParser()
ap.add_argument("usda")
ap.add_argument("--cube", action="store_true", help="show a 5 cm cube on the detected table top")
ap.add_argument("--width", type=int, default=1600)
ap.add_argument("--height", type=int, default=900)
args, _ = ap.parse_known_args()
USDA = os.path.abspath(args.usda)
if not os.path.isfile(USDA):
    raise SystemExit(f"not found: {USDA}")

overview = None
for f in sorted(glob.glob(os.path.join(os.path.dirname(USDA), "check*", "result.json"))):
    overview = json.load(open(f)).get("overview") or overview
    if overview:
        break

from isaacsim import SimulationApp

app = SimulationApp({"headless": False, "width": args.width, "height": args.height,
                     "window_width": args.width + 400, "window_height": args.height + 300,
                     "extra_args": ["--enable", "omni.rtx.spg", "--/renderer/multiGpu/enabled=false"]})

import omni.kit.app

em = omni.kit.app.get_app().get_extension_manager()
for ext in ("omni.usd.schema.usd_particle_field", "isaacsim.replicator.nurec_utils"):
    em.set_extension_enabled_immediate(ext, True)

import isaacsim.core.experimental.utils.stage as stage_utils
from isaacsim.core.rendering_manager import ViewportManager
from isaacsim.replicator.nurec_utils.rendering_setup import setup_for_rendering
from pxr import Gf, UsdGeom

ok, stage = stage_utils.open_stage(USDA)
assert ok, USDA
print("setup_for_rendering:", setup_for_rendering(stage), flush=True)

if args.cube and overview:
    stage.SetEditTarget(stage.GetSessionLayer())
    cube = UsdGeom.Cube.Define(stage, "/World/table_cube")
    cube.CreateSizeAttr(0.05)
    cube.CreateDisplayColorAttr([(1.0, 0.1, 0.05)])
    cube.AddTranslateOp().Set(Gf.Vec3d(*overview["target"]) + Gf.Vec3d(0, 0, 0.025))

for _ in range(10):
    app.update()
if overview:
    ViewportManager.set_camera_view("/OmniverseKit_Persp", eye=overview["eye"], target=overview["target"])
    print("viewport at overview eye", overview["eye"], "target", overview["target"], flush=True)
print("ready: close the window or Ctrl+C to quit", flush=True)

try:
    while app.is_running():
        app.update()
except KeyboardInterrupt:
    pass
app.close()
