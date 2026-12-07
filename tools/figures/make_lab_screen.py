"""Screenshot of the Isaac Lab P1 env running with the Kit visualizer (--viz kit).

DISPLAY=:1 XAUTHORITY=/run/user/1000/gdm/Xauthority python tools/figures/make_lab_screen.py --viz kit
"""

import argparse
import os
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repository root
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser()
parser.add_argument("--shot_steps", default="45,62")
add_launcher_args(parser)
args_cli, _ = parser.parse_known_args()

from piper_pickplace.env_cfg import PickPlaceEnvCfg  # noqa: E402

cfg = PickPlaceEnvCfg()
cfg.scene.num_envs = 1
cfg.seed = 3
cfg.viewer.eye = (0.85, 0.75, 0.55)
cfg.viewer.lookat = (0.22, -0.02, 0.05)

with launch_simulation(cfg, args_cli):
    import omni.kit.renderer.capture
    from PIL import Image

    from isaaclab.envs import ManagerBasedRLEnv
    from piper_pickplace.expert import PickPlaceExpert

    out = os.path.join(REPO_ROOT, "docs/img")
    cap = omni.kit.renderer.capture.acquire_renderer_capture_interface()
    env = ManagerBasedRLEnv(cfg=cfg)
    expert = PickPlaceExpert(env)
    obs, _ = env.reset()
    expert.reset()
    shots = [int(x) for x in args_cli.shot_steps.split(",")]
    for k in range(max(shots) + 1):
        obs, *_ = env.step(expert.act(obs["privileged"]))
        if k in shots:
            png = f"{out}/isaaclab_gui_step{k}.png"
            cap.capture_next_frame_swapchain(png)
            for _ in range(3):
                env.sim.render()
            cap.wait_async_capture()
            Image.open(png).convert("RGB").save(png[:-4] + ".jpg", quality=85)
            os.remove(png)
            print("saved", png, flush=True)
    env.close()
