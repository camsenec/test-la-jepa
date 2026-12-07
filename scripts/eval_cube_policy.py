"""Closed-loop evaluation of a learned policy in Isaac (P4 check / P5).

The policy runs in its own venv as a server (tools/serve_lerobot_policy.py); this script sends both camera images, the
state and the task each control step and applies the returned 7-D action. Layouts and lighting/camera samples come
from piper_pickplace.domain_randomization.sample_placements with a seed the training data did not use, so every trial is unseen.

  python scripts/eval_cube_policy.py --port 8765 --episodes 50 --seed 1000 --out runs/p4/eval_plain --headless
  python scripts/eval_cube_policy.py --port 8765 --episodes 50 --seed 1000 --out runs/p4/eval_room --headless \
      --room runs/3dgrut/<run>/usd/room.usda --room_report data/stray/<id>_pc/derived/report.json --room_end 1

Success: the cube rests in the tray (mdp.cube_in_tray) for ``--hold_s`` seconds before the episode time limit
(env_cfg episode_length_s = 20 s). Also logged: whether the cube was ever lifted (grasp) and inference latency.
"""

import argparse
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser()
parser.add_argument("--host", default="127.0.0.1")
parser.add_argument("--port", type=int, default=8765)
parser.add_argument("--episodes", type=int, default=20)
parser.add_argument("--seed", type=int, default=1000, help="layout/domain seed (training used 0)")
parser.add_argument("--domain", default="random", choices=["random", "none"])
parser.add_argument("--placements", default=None, help="placements.json to evaluate instead of sampling")
parser.add_argument("--hold_s", type=float, default=0.5)
parser.add_argument("--video", type=int, default=3, help="save mp4s of the first N episodes")
parser.add_argument("--out", required=True)
parser.add_argument("--room", default=None)
parser.add_argument("--room_report", default=None)
parser.add_argument("--room_end", type=int, default=1, choices=[-1, 1])
add_launcher_args(parser)
args_cli, _ = parser.parse_known_args()
os.makedirs(args_cli.out, exist_ok=True)

from piper_pickplace import env_cfg as cfg_mod  # noqa: E402
from piper_pickplace.domain_randomization import sample_placements  # noqa: E402

if args_cli.placements:
    placements = json.load(open(args_cli.placements))["placements"][: args_cli.episodes]
else:
    placements = sample_placements(args_cli.episodes, args_cli.seed, args_cli.domain == "random")
json.dump({"seed": args_cli.seed, "source": args_cli.placements, "placements": placements},
          open(f"{args_cli.out}/placements.json", "w"), indent=1)

env_cfg = cfg_mod.PickPlaceEnvCfg()
env_cfg.scene.num_envs = 1
env_cfg.seed = 0
env_cfg.use_fixed_placements()
if args_cli.room:
    from piper_pickplace.room import ROOM_KIT_ARGS, apply_room

    apply_room(env_cfg, os.path.abspath(args_cli.room), args_cli.room_report, end=args_cli.room_end)
    args_cli.kit_args = ((getattr(args_cli, "kit_args", None) or "") + " " + ROOM_KIT_ARGS).strip()


def wilson(k, n, z=1.96):
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 3), round(c + h, 3)]


with launch_simulation(env_cfg, args_cli):
    import imageio
    import numpy as np
    import torch

    from isaaclab.envs import ManagerBasedRLEnv

    from piper_pickplace import mdp
    from piper_pickplace.domain_randomization import apply_domain
    from piper_pickplace.policy_client import PolicyClient

    env = ManagerBasedRLEnv(cfg=env_cfg)
    if args_cli.room:
        from piper_pickplace.room import setup_room_rendering

        setup_room_rendering(env)
    client = PolicyClient(args_cli.host, args_cli.port)
    server_info = client.info()
    print("policy server:", server_info, flush=True)
    hold_steps = max(1, round(args_cli.hold_s / env.step_dt))
    background = "room" if args_cli.room else "plain"
    results, t0 = [], time.time()
    log = open(f"{args_cli.out}/episodes.jsonl", "w")
    for n_ep, pl in enumerate(placements):
        env.r2s2r_placement = {k: torch.tensor([pl[k]["offset"]], dtype=torch.float32) for k in ("cube", "tray")}
        apply_domain(env, pl.get("domain"))
        obs, _ = env.reset()
        client.reset()
        frames = [] if n_ep < args_cli.video else None
        in_tray, steps, max_z, lat, reason, t_ep = 0, 0, 0.0, [], None, time.time()
        while reason is None:
            fixed = obs["policy"]["rgb_fixed"][0].cpu().numpy()
            wrist = obs["policy"]["rgb_wrist"][0].cpu().numpy()
            state = obs["policy"]["state"][0].cpu().numpy()
            if frames is not None:
                frames.append(np.concatenate([fixed, wrist], axis=1)[::2, ::2])
            act, ms = client.act(fixed, wrist, state, env_cfg.task)
            lat.append(ms)
            obs, _, term, trunc, _ = env.step(torch.tensor(act[None], device=env.device))
            steps += 1
            max_z = max(max_z, float(obs["privileged"]["cube"][0, 2]))
            in_tray = in_tray + 1 if bool(mdp.cube_in_tray(env)[0]) else 0
            if in_tray >= hold_steps:
                reason = "ok"
            elif bool(term[0]):
                reason = "cube_dropped"
            elif bool(trunc[0]):
                reason = "timeout"
        r = {"index": pl["index"], "success": reason == "ok", "reason": reason, "steps": steps,
             "time_s": round(steps * env.step_dt, 2), "lifted": max_z > 0.06, "max_cube_z": round(max_z, 4),
             "final_cube": [round(float(x), 4) for x in obs["privileged"]["cube"][0, :3]],
             "server_ms_mean": round(float(np.mean(lat)), 1), "server_ms_max": round(float(np.max(lat)), 1),
             "wall_s": round(time.time() - t_ep, 1)}
        results.append(r)
        log.write(json.dumps(r) + "\n")
        log.flush()
        if frames:
            imageio.mimsave(f"{args_cli.out}/ep_{pl['index']:03d}_{reason}.mp4", frames, fps=round(1 / env.step_dt))
        k = sum(x["success"] for x in results)
        print(f"[ep {pl['index']}] {reason} steps={steps} lifted={r['lifted']} ms={r['server_ms_mean']} "
              f"-> {k}/{len(results)}", flush=True)
    k = sum(r["success"] for r in results)
    summary = {"background": background, "episodes": len(results), "success": k,
               "success_rate": round(k / max(1, len(results)), 3), "wilson95": wilson(k, len(results)),
               "lifted": sum(r["lifted"] for r in results),
               "reasons": {x: sum(r["reason"] == x for r in results) for x in sorted({r["reason"] for r in results})},
               "mean_time_success_s": round(float(np.mean([r["time_s"] for r in results if r["success"]] or [0])), 2),
               "server": server_info, "seed": args_cli.seed, "wall_s": round(time.time() - t0, 1)}
    print("EVAL", json.dumps(summary), flush=True)
    json.dump({"summary": summary, "episodes": results}, open(f"{args_cli.out}/result.json", "w"), indent=1)
    client.close()
    env.close()
