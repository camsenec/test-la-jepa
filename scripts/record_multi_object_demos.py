"""Record expert episodes in the varied scene (piper_pickplace/objects.py): objects, layouts, colours, instructions, recovery.

Same raw format as scripts/record_cube_demos.py (converted by tools/lerobot_dataset.py), plus per-episode fields:
  episodes.jsonl: task (instruction), target, distractors, perturb, events [(frame, name)], start_frame, retries
  data.npz:       target (N,7) pose of the target, objects (N,K,7) poses of all objects in the scene (target first)

Perturbed episodes (layout["perturb"]) contain a deliberate first-approach error; start_frame marks the first frame
of the recovery (the frame after the expert notices the miss), and only frames from there on go into training.
If the deliberate error still ends in a good grasp, the episode is cut short ("perturbed_no_miss") and skipped.

  python scripts/record_multi_object_demos.py --episodes 600 --seed 0 --out runs/varied/plain --headless
  python scripts/record_multi_object_demos.py --layouts runs/varied/plain/layouts.json --out runs/varied/room --headless \
      --room runs/3dgrut/<run>/usd/room.usda --room_report data/stray/<id>_pc/derived/report.json --room_end 1
  # expert check without cameras (fast): success rate over many layouts
  python scripts/record_multi_object_demos.py --episodes 200 --seed 0 --out runs/varied/check --headless --no_cameras
"""

import argparse
import json
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser()
parser.add_argument("--episodes", type=int, default=10)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--layouts", default=None, help="layouts.json of an earlier recording (same episodes)")
parser.add_argument("--first", type=int, default=0)
parser.add_argument("--out", required=True)
parser.add_argument("--room", default=None)
parser.add_argument("--room_report", default=None)
parser.add_argument("--room_end", type=int, default=1, choices=[-1, 1])
parser.add_argument("--png_level", type=int, default=1)
parser.add_argument("--no_perturb", action="store_true", help="no recovery perturbations (clean demos only)")
parser.add_argument("--no_cameras", action="store_true", help="state only, nothing written but the logs")
parser.add_argument("--max_joint_speed", type=float, default=1.5)
add_launcher_args(parser)
args_cli, _ = parser.parse_known_args()
os.makedirs(args_cli.out, exist_ok=True)

import numpy as np  # noqa: E402

from piper_pickplace import env_cfg as cfg_mod  # noqa: E402
from piper_pickplace import objects as O  # noqa: E402
from piper_pickplace import piper  # noqa: E402
from piper_pickplace.domain_randomization import DOMAIN_RANGES  # noqa: E402

if args_cli.layouts:
    layouts = json.load(open(args_cli.layouts))["layouts"]
else:
    layouts = O.sample_layouts(args_cli.episodes, args_cli.seed, domain=True, perturb=not args_cli.no_perturb)
json.dump({"seed": None if args_cli.layouts else args_cli.seed, "source": args_cli.layouts,
           "ranges": O.LAYOUT_RANGES, "objects": O.OBJECTS, "colors": O.COLORS, "tray_colors": O.TRAY_COLORS,
           "templates": O.TEMPLATES, "domain_ranges": DOMAIN_RANGES, "layouts": layouts},
          open(f"{args_cli.out}/layouts.json", "w"), indent=1)

env_cfg = cfg_mod.VariedPickPlaceEnvCfg()
env_cfg.scene.num_envs = 1
env_cfg.seed = 0
if args_cli.no_cameras:
    env_cfg.disable_cameras()
room_layout = None
if args_cli.room:
    from piper_pickplace.room import ROOM_KIT_ARGS, apply_room

    room_layout = apply_room(env_cfg, os.path.abspath(args_cli.room), args_cli.room_report, end=args_cli.room_end,
                             y_shift=O.ROOM_Y_SHIFT)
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
    if args_cli.room and not args_cli.no_cameras:
        from piper_pickplace.room import setup_room_rendering

        room_render = setup_room_rendering(env)
    expert = PickPlaceExpert(env, max_joint_speed=args_cli.max_joint_speed if args_cli.max_joint_speed > 0 else None)
    fps = round(1.0 / env.step_dt)
    cams = {} if args_cli.no_cameras else {"fixed": "rgb_fixed", "wrist": "rgb_wrist"}

    def cam_info(name):
        c = env.scene[f"cam_{name}"]
        K = c.data.intrinsic_matrices.torch[0].cpu().numpy() if hasattr(c.data.intrinsic_matrices, "torch") \
            else c.data.intrinsic_matrices[0].cpu().numpy()
        return {"width": c.cfg.width, "height": c.cfg.height, "K": np.round(K, 4).tolist(),
                "mount": "world (env frame)" if name == "fixed" else "Robot/camera_link",
                "offset_pos": list(c.cfg.offset.pos), "offset_rot_xyzw": [round(v, 6) for v in c.cfg.offset.rot],
                "convention": c.cfg.offset.convention}

    meta = {
        "format": "piper_pickplace-raw-episodes/1", "scene": "varied",
        "fps": fps, "physics_dt": env.physics_dt, "decimation": env.cfg.decimation,
        "task": "per episode (episodes.jsonl: task)", "robot_type": "piper",
        "state": {"names": piper.ARM_JOINTS + ["gripper_width"], "units": ["rad"] * 6 + ["m"],
                  "desc": "measured joint angles joint1..joint6 and finger opening joint7 - joint8"},
        "action": {"names": piper.ARM_JOINTS + ["gripper_width"], "units": ["rad"] * 6 + ["m"],
                   "desc": "absolute joint position targets and gripper opening target (PDF Step 8)",
                   "joint_limits": piper.JOINT_LIMITS, "gripper_width_max": piper.GRIPPER_WIDTH_MAX},
        "privileged": {"tcp/target/tray/objects": "xyz [m] + quat xyzw in the env frame"},
        "cameras": {k: cam_info(k) for k in cams},
        "background": "room" if args_cli.room else "plain",
        "room": room_layout, "room_render": room_render,
        "frame_semantics": "frame t = observation before step t + action sent at step t",
        "expert": expert.p, "expert_states": S.NAMES,
        "git": git_commit(), "date": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    json.dump(meta, open(f"{args_cli.out}/meta.json", "w"), indent=1)

    pool = ThreadPoolExecutor(max_workers=4)
    pending = []

    def save_png(arr, path):
        Image.fromarray(arr).save(path, compress_level=args_cli.png_level)

    log = open(f"{args_cli.out}/episodes.jsonl", "a")
    t_start, total_steps, counts = time.time(), 0, {}
    for lay in layouts[args_cli.first:]:
        i = lay["index"]
        O.apply_layout(env, lay, plain=not args_cli.room)
        applied = apply_domain(env, lay.get("domain")) if cams else None
        obs, _ = env.reset()
        expert.set_objects([O.object_spec(lay["target"])])
        expert.reset(perturb=[lay.get("perturb")])
        names = [lay["target"]] + [o["name"] for o in lay["objects"] if o["role"] != "target"]
        assets = [env.scene["obj_" + n] for n in names]
        ep_dir = f"{args_cli.out}/ep_{i:06d}"
        for k in cams:
            os.makedirs(f"{ep_dir}/{k}", exist_ok=True)
        tgt0 = obs["privileged"]["target"][0].cpu().numpy()
        place_err = float(np.abs(tgt0[:2] - np.array([lay["objects"][0]["x"], lay["objects"][0]["y"]])).max())
        buf = {k: [] for k in ("state", "action", "tcp", "target", "tray", "objects", "expert_state")}
        rest_z = float(tgt0[2])
        max_z, steps, reason, t_ep, in_tray = rest_z, 0, None, time.time(), 0
        perturbed = lay.get("perturb") is not None
        while reason is None:
            act = expert.act(obs["privileged"])
            for k, c in cams.items():
                img = obs["policy"][c][0].cpu().numpy()
                pending.append(pool.submit(save_png, img, f"{ep_dir}/{k}/{steps:06d}.png"))
            buf["state"].append(obs["policy"]["state"][0].cpu().numpy())
            buf["action"].append(act[0].cpu().numpy())
            for k in ("tcp", "target", "tray"):
                buf[k].append(obs["privileged"][k][0].cpu().numpy())
            buf["objects"].append(np.stack([torch.cat([a.data.root_pos_w.torch[0] - env.scene.env_origins[0],
                                                       a.data.root_quat_w.torch[0]]).cpu().numpy() for a in assets]))
            buf["expert_state"].append(int(expert.state[0]))
            obs, _, term, trunc, _ = env.step(act)
            steps += 1
            max_z = max(max_z, float(obs["privileged"]["target"][0, 2]))
            st = int(expert.state[0])
            if bool(term[0] | trunc[0]):
                reason = "env_reset(timeout/drop)"
            elif perturbed and int(expert.attempt[0]) == 0 and bool(expert.first_held[0]):
                reason = "perturbed_no_miss"
            elif st == S.FAILED:
                reason = f"timeout_in_{S.NAMES[int(expert.fail_state[0])]}"
            elif st == S.DONE:
                # settled in the tray for 0.3 s within 1.5 s after the retreat (a tall object may rock briefly)
                in_tray = in_tray + 1 if bool(mdp.target_in_tray(env)[0]) else 0
                if in_tray * env.step_dt >= 0.3:
                    reason = "ok"
                elif expert.t_state[0] > 1.5:
                    reason = "grasp_failed" if max_z < rest_z + 0.04 else "missed_tray"
        arr = {k: np.stack(v).astype(np.float32 if k != "expert_state" else np.int16) for k, v in buf.items()}
        arr["timestamp"] = (np.arange(steps) / fps).astype(np.float32)
        events = expert.events[0]
        rec_steps = [s for s, e in events if e == "recover"]
        start = (rec_steps[0] + 1) if (perturbed and rec_steps) else 0
        if cams:
            np.savez(f"{ep_dir}/data.npz", **arr)
        for f in pending:
            f.result()
        pending.clear()
        total_steps += steps
        counts[reason] = counts.get(reason, 0) + 1
        rec = {"index": i, "dir": os.path.basename(ep_dir), "success": reason == "ok", "reason": reason,
               "frames": steps, "time_s": round(steps / fps, 3), "wall_s": round(time.time() - t_ep, 1),
               "task": lay["instruction"], "target": lay["target"], "target_color": lay["objects"][0]["color"],
               "distractors": [o["name"] for o in lay["objects"][1:]], "tray_side": "left" if lay["tray"]["y"] > 0 else "right",
               "perturb": lay.get("perturb"), "events": events, "start_frame": start,
               "retries": int(expert.retries[0]), "placement_err_m": round(place_err, 6),
               "final_target": [round(float(x), 4) for x in obs["privileged"]["target"][0].cpu()],
               "final_tray": [round(float(x), 4) for x in obs["privileged"]["tray"][0].cpu()],
               "background": meta["background"], "domain_applied": applied}
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(f"[ep {i}] {reason} frames={steps} start={start} retries={rec['retries']} {lay['target']} "
              f"d={len(rec['distractors'])} pert={(lay.get('perturb') or {}).get('kind')} wall={rec['wall_s']}s "
              f"events={events}", flush=True)
    wall = time.time() - t_start
    n = len(layouts) - args_cli.first
    summary = {"episodes": n, "reasons": counts, "frames": total_steps, "wall_s": round(wall, 1),
               "wall_per_episode_s": round(wall / max(1, n), 1),
               "control_steps_per_s": round(total_steps / wall, 2),
               "rss_gb": round(psutil.Process().memory_info().rss / 1e9, 2), "background": meta["background"]}
    print("RECORD_VARIED", json.dumps(summary), flush=True)
    json.dump(summary, open(f"{args_cli.out}/summary.json", "w"), indent=1)
    pool.shutdown()
    env.close()
