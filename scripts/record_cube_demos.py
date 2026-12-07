"""P3: record scripted-expert episodes as raw episodes (images + state + action + ground truth).

Each episode starts from an explicit placement (cube and tray offsets drawn from the P1 ranges with ``--seed``),
so the same layouts can be recorded on the plain table and on the captured room (``--placements``). The raw
episodes are converted to a LeRobotDataset by tools/lerobot_dataset.py in its own venv (.venv-lerobot).

  # plain table, 10 episodes
  python scripts/record_cube_demos.py --episodes 10 --out runs/p3/plain_s0 --headless
  # same layouts in the room
  python scripts/record_cube_demos.py --placements runs/p3/plain_s0/placements.json --out runs/p3/room_s0 --headless \
      --room runs/3dgrut/<run>/usd/room.usda --room_report data/stray/<id>_pc/derived/report.json --room_end 1

Frame t holds the observation before step t (both images, state) and the action the expert sent at step t, so
len(images) == len(state) == len(action). The first frame is rendered after the reset (num_rerenders_on_reset),
not left over from the previous episode. Raw layout:

  <out>/meta.json            fps, task, joint order and units, cameras, background, git commit
  <out>/placements.json      the layouts (offsets from the default poses and absolute env-frame poses)
  <out>/episodes.jsonl       one line per episode: success, reason, frames, timing
  <out>/ep_000000/data.npz   timestamp (N), state (N,7), action (N,7), expert_state (N), and the privileged
                             tcp / cube / tray poses (N,7: xyz + quat xyzw, env frame; evaluation only)
  <out>/ep_000000/{fixed,wrist}/000000.png
"""

import argparse
import json
import math
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser()
parser.add_argument("--episodes", type=int, default=10, help="number of placements to record (ignored with --placements)")
parser.add_argument("--seed", type=int, default=0, help="placement seed (numpy, independent of the simulator)")
parser.add_argument("--placements", default=None, help="placements.json of an earlier recording (same layouts)")
parser.add_argument("--first", type=int, default=0, help="start at this placement index")
parser.add_argument("--out", required=True)
parser.add_argument("--room", default=None, help="room.usda from tools/room_capture/splat_to_isaac.py")
parser.add_argument("--room_report", default=None)
parser.add_argument("--room_end", type=int, default=1, choices=[-1, 1])
parser.add_argument("--png_level", type=int, default=1, help="PNG compression level (lossless)")
parser.add_argument("--domain", default="random", choices=["random", "none"],
                    help="lighting/camera randomization per episode (piper_pickplace/domain_randomization.py); ignored with --placements")
parser.add_argument("--max_joint_speed", type=float, default=1.5,
                    help="expert joint-target rate limit [rad/s]; <= 0 disables it")
add_launcher_args(parser)
args_cli, _ = parser.parse_known_args()
os.makedirs(args_cli.out, exist_ok=True)

import numpy as np  # noqa: E402

from piper_pickplace import env_cfg as cfg_mod  # noqa: E402
from piper_pickplace import piper  # noqa: E402
from piper_pickplace.domain_randomization import DOMAIN_RANGES, sample_placements  # noqa: E402


if args_cli.placements:
    placements = json.load(open(args_cli.placements))["placements"]
else:
    placements = sample_placements(args_cli.episodes, args_cli.seed, args_cli.domain == "random")
json.dump({"seed": None if args_cli.placements else args_cli.seed, "source": args_cli.placements,
           "ranges": {"cube": cfg_mod.CUBE_POSE_RANGE, "tray": cfg_mod.TRAY_POSE_RANGE, "domain": DOMAIN_RANGES},
           "placements": placements}, open(f"{args_cli.out}/placements.json", "w"), indent=1)

env_cfg = cfg_mod.PickPlaceEnvCfg()
env_cfg.scene.num_envs = 1
env_cfg.seed = 0
env_cfg.use_fixed_placements()
room_layout = None
if args_cli.room:
    from piper_pickplace.room import ROOM_KIT_ARGS, apply_room

    room_layout = apply_room(env_cfg, os.path.abspath(args_cli.room), args_cli.room_report, end=args_cli.room_end)
    args_cli.kit_args = ((getattr(args_cli, "kit_args", None) or "") + " " + ROOM_KIT_ARGS).strip()


def git_commit() -> str:
    try:
        root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
        h = subprocess.run(["git", "-C", root, "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", root, "status", "--porcelain", "--untracked-files=no"],
                               capture_output=True, text=True).stdout.strip()
        return h + ("-dirty" if dirty else "")
    except Exception:
        return "unknown"


with launch_simulation(env_cfg, args_cli):
    from concurrent.futures import ThreadPoolExecutor

    import psutil
    import torch
    from PIL import Image

    from isaaclab.envs import ManagerBasedRLEnv

    from piper_pickplace import mdp
    from piper_pickplace.domain_randomization import apply_domain
    from piper_pickplace.expert import PickPlaceExpert, S

    env = ManagerBasedRLEnv(cfg=env_cfg)
    room_render = None
    if args_cli.room:
        from piper_pickplace.room import setup_room_rendering

        room_render = setup_room_rendering(env)
    expert = PickPlaceExpert(env, max_joint_speed=args_cli.max_joint_speed if args_cli.max_joint_speed > 0 else None)
    fps = round(1.0 / env.step_dt)
    cams = {"fixed": "rgb_fixed", "wrist": "rgb_wrist"}

    def cam_info(name):
        c = env.scene[f"cam_{name}"]
        K = c.data.intrinsic_matrices.torch[0].cpu().numpy() if hasattr(c.data.intrinsic_matrices, "torch") \
            else c.data.intrinsic_matrices[0].cpu().numpy()
        return {"width": c.cfg.width, "height": c.cfg.height, "K": np.round(K, 4).tolist(),
                "mount": "world (env frame)" if name == "fixed" else "Robot/camera_link",
                "offset_pos": list(c.cfg.offset.pos), "offset_rot_xyzw": [round(v, 6) for v in c.cfg.offset.rot],
                "convention": c.cfg.offset.convention}

    meta = {
        "format": "piper_pickplace-raw-episodes/1",
        "fps": fps, "physics_dt": env.physics_dt, "decimation": env.cfg.decimation,
        "task": env.cfg.task, "robot_type": "piper",
        "state": {"names": piper.ARM_JOINTS + ["gripper_width"], "units": ["rad"] * 6 + ["m"],
                  "desc": "measured joint angles joint1..joint6 and finger opening joint7 - joint8"},
        "action": {"names": piper.ARM_JOINTS + ["gripper_width"], "units": ["rad"] * 6 + ["m"],
                   "desc": "absolute joint position targets and gripper opening target (PDF Step 8)",
                   "joint_limits": piper.JOINT_LIMITS, "gripper_width_max": piper.GRIPPER_WIDTH_MAX},
        "privileged": {"tcp/cube/tray": "xyz [m] + quat xyzw in the env frame (table top z=0, PiPER base at origin)"},
        "cameras": {k: cam_info(k) for k in cams},
        "background": "room" if args_cli.room else "plain",
        "room": room_layout, "room_render": room_render,
        "frame_semantics": "frame t = observation before step t + action sent at step t",
        "expert": expert.p,
        "domain": {"ranges": DOMAIN_RANGES, "note": "per-episode values in placements.json; cameras.offset_* are nominal"},
        "git": git_commit(), "date": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    json.dump(meta, open(f"{args_cli.out}/meta.json", "w"), indent=1)

    pool = ThreadPoolExecutor(max_workers=4)
    pending = []

    def save_png(arr, path):
        Image.fromarray(arr).save(path, compress_level=args_cli.png_level)

    log = open(f"{args_cli.out}/episodes.jsonl", "a")
    t_start, total_steps, n_ok = time.time(), 0, 0
    prev_last = None
    todo = placements[args_cli.first:]
    for pl in todo:
        i = pl["index"]
        env.r2s2r_placement = {k: torch.tensor([pl[k]["offset"]], dtype=torch.float32) for k in ("cube", "tray")}
        applied = apply_domain(env, pl.get("domain"))
        obs, _ = env.reset()
        expert.reset()
        ep_dir = f"{args_cli.out}/ep_{i:06d}"
        for k in cams:
            os.makedirs(f"{ep_dir}/{k}", exist_ok=True)
        # the reset must have moved the objects where the placement says
        cube0, tray0 = obs["privileged"]["cube"][0].cpu().numpy(), obs["privileged"]["tray"][0].cpu().numpy()
        place_err = max(float(np.abs(cube0[:2] - pl["cube"]["pose"][:2]).max()),
                        float(np.abs(tray0[:2] - pl["tray"]["pose"][:2]).max()))
        first_fixed = obs["policy"]["rgb_fixed"][0].cpu().numpy()
        first_is_stale = prev_last is not None and np.array_equal(first_fixed, prev_last)
        buf = {k: [] for k in ("state", "action", "tcp", "cube", "tray", "expert_state")}
        max_cube_z, steps, reason, t_ep = 0.0, 0, None, time.time()
        while reason is None:
            act = expert.act(obs["privileged"])
            for k, c in cams.items():
                img = obs["policy"][c][0].cpu().numpy()
                pending.append(pool.submit(save_png, img, f"{ep_dir}/{k}/{steps:06d}.png"))
            buf["state"].append(obs["policy"]["state"][0].cpu().numpy())
            buf["action"].append(act[0].cpu().numpy())
            for k in ("tcp", "cube", "tray"):
                buf[k].append(obs["privileged"][k][0].cpu().numpy())
            buf["expert_state"].append(int(expert.state[0]))
            obs, _, term, trunc, _ = env.step(act)
            steps += 1
            max_cube_z = max(max_cube_z, float(obs["privileged"]["cube"][0, 2]))
            st = int(expert.state[0])
            if bool(term[0] | trunc[0]):
                reason = "env_reset(timeout/drop)"
            elif st == S.FAILED:
                reason = f"timeout_in_{S.NAMES[int(expert.fail_state[0])]}"
            elif st == S.DONE and expert.t_state[0] > 0.5:
                ok = bool(mdp.cube_in_tray(env)[0])
                reason = "ok" if ok else ("grasp_failed" if max_cube_z < 0.06 else "missed_tray")
        prev_last = obs["policy"]["rgb_fixed"][0].cpu().numpy()
        arr = {k: np.stack(v).astype(np.float32 if k != "expert_state" else np.int16) for k, v in buf.items()}
        arr["timestamp"] = (np.arange(steps) / fps).astype(np.float32)
        np.savez(f"{ep_dir}/data.npz", **arr)
        for f in pending:
            f.result()
        pending.clear()
        total_steps += steps
        n_ok += reason == "ok"
        rec = {"index": i, "dir": os.path.basename(ep_dir), "success": reason == "ok", "reason": reason,
               "frames": steps, "time_s": round(steps / fps, 3), "wall_s": round(time.time() - t_ep, 1),
               "placement_err_m": round(place_err, 6), "first_frame_stale": bool(first_is_stale),
               "background": meta["background"], "domain_applied": applied}
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(f"[ep {i}] {reason} frames={steps} wall={rec['wall_s']}s place_err={place_err:.1e}", flush=True)
    wall = time.time() - t_start
    summary = {"episodes": len(todo), "success": n_ok, "frames": total_steps, "wall_s": round(wall, 1),
               "wall_per_episode_s": round(wall / max(1, len(todo)), 1),
               "control_steps_per_s": round(total_steps / wall, 2),
               "rss_gb": round(psutil.Process().memory_info().rss / 1e9, 2), "background": meta["background"]}
    print("P3_RECORD", json.dumps(summary), flush=True)
    json.dump(summary, open(f"{args_cli.out}/summary.json", "w"), indent=1)
    pool.shutdown()
    env.close()
