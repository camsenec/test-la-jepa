"""Debug: why joint7/joint8 do not track position targets."""
import os
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repository root

from isaacsim import SimulationApp

app = SimulationApp({"headless": True})
import numpy as np
from pxr import Gf, UsdGeom, UsdLux, UsdPhysics

import isaacsim.core.experimental.utils.app as app_utils
import isaacsim.core.experimental.utils.stage as stage_utils
from isaacsim.core.experimental.prims import Articulation
from isaacsim.core.simulation_manager import SimulationManager

ROBOT = os.path.join(REPO_ROOT,
    "third_party/piper_isaac_sim/piper_description/urdf/"
    "piper_description_v100_realsense_camera_v2/piper_description_v100_realsense_camera_v2.usd")
stage_utils.create_new_stage()
stage = stage_utils.get_current_stage()
UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
UsdGeom.SetStageMetersPerUnit(stage, 1.0)
stage.DefinePrim("/World/piper", "Xform").GetReferences().AddReference(ROBOT)
app.update()
SimulationManager.setup_simulation(dt=1 / 120, device="cuda:0")
app_utils.play()
for _ in range(5):
    app.update()
arm = Articulation("/World/piper")
names = list(arm.dof_names)
kp, kd = (x.numpy()[0] for x in arm.get_dof_gains())
print("GAINS", dict(zip(names, kp.round(2))), dict(zip(names, kd.round(2))))
print("MAXEFF", arm.get_dof_max_efforts().numpy()[0].round(2))
print("MAXVEL", arm.get_dof_max_velocities().numpy()[0].round(3))
print("DRIVE_TYPES", arm.get_dof_drive_types() if hasattr(arm, "get_dof_drive_types") else "n/a")
j7, j8 = names.index("joint7"), names.index("joint8")


def run(label, tgt7, tgt8, n=120):
    t = arm.get_dof_positions().numpy()[0].copy()
    t[j7], t[j8] = tgt7, tgt8
    arm.set_dof_position_targets(t.reshape(1, -1))
    traj = []
    for k in range(n):
        app.update()
        if k % 20 == 0 or k == n - 1:
            q = arm.get_dof_positions().numpy()[0]
            traj.append((round(float(q[j7]), 4), round(float(q[j8]), 4)))
    tg = arm.get_dof_position_targets().numpy()[0]
    print(label, "targets", round(float(tg[j7]), 4), round(float(tg[j8]), 4), "traj", traj)


import sys
if "--fix" in sys.argv:
    kp2, kd2 = kp.copy(), kd.copy()
    kp2[[j7, j8]] = 2000.0
    kd2[[j7, j8]] = 100.0
    arm.set_dof_gains(kp2.reshape(1, -1), kd2.reshape(1, -1))
    kp, kd = (x.numpy()[0] for x in arm.get_dof_gains())
    print("GAINS_FIXED", kp.round(2), kd.round(2))
run("open7only", 0.03, 0.0)
run("open8only", 0.03, -0.03)
run("close", 0.0, 0.0)
# zero gravity check
run("open_again", 0.02, -0.02)
app_utils.stop()
app.close()
