"""Run the scripted expert on randomized pick-and-place episodes and report the success rate (gate G2).

Each round resets all envs, runs one episode per env, and scores it after the expert retreats.

  # G2 with cameras (sequential, records video of the first episodes)
  python scripts/p1_expert.py --episodes 20 --video 3 --out runs/p1_g2
  # fast state-only statistics
  python scripts/p1_expert.py --episodes 100 --num_envs 25 --no-cameras --out runs/p1_stats
"""

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser()
parser.add_argument("--episodes", type=int, default=20)
parser.add_argument("--num_envs", type=int, default=1)
parser.add_argument("--no-cameras", action="store_true")
parser.add_argument("--video", type=int, default=0, help="record env-0 video for the first N rounds")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--out", required=True)
add_launcher_args(parser)
args_cli, _ = parser.parse_known_args()
os.makedirs(args_cli.out, exist_ok=True)

from r2s2r.env_cfg import PickPlaceEnvCfg  # noqa: E402

env_cfg = PickPlaceEnvCfg()
env_cfg.scene.num_envs = args_cli.num_envs
env_cfg.seed = args_cli.seed
if args_cli.no_cameras:
    env_cfg.disable_cameras()

with launch_simulation(env_cfg, args_cli):
    import numpy as np
    import psutil
    import torch

    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.managers import SceneEntityCfg

    from r2s2r import mdp
    from r2s2r.expert import PickPlaceExpert, S

    env = ManagerBasedRLEnv(cfg=env_cfg)
    expert = PickPlaceExpert(env)
    n = env.num_envs
    rounds = (args_cli.episodes + n - 1) // n
    results = []
    t_start = time.time()
    total_steps = 0
    for r in range(rounds):
        obs, _ = env.reset()
        expert.reset()
        rec = args_cli.video > r and not args_cli.no_cameras
        frames = []
        finished = torch.zeros(n, dtype=torch.bool, device=env.device)
        max_cube_z = torch.zeros(n, device=env.device)
        ep = [None] * n
        steps = 0
        while not finished.all():
            act = expert.act(obs["privileged"])
            obs, _, term, trunc, _ = env.step(act)
            steps += 1
            if rec:
                frames.append(np.concatenate([obs["policy"]["rgb_fixed"][0].cpu().numpy(),
                                              obs["policy"]["rgb_wrist"][0].cpu().numpy()], axis=1))
            cube = obs["privileged"]["cube"]
            max_cube_z = torch.maximum(max_cube_z, cube[:, 2])
            success_now = mdp.cube_in_tray(env)
            st = expert.state
            for i in range(n):
                if finished[i]:
                    continue
                reason = None
                if bool(term[i] | trunc[i]):
                    reason = "env_reset(timeout/drop)"
                elif int(st[i]) == S.FAILED:
                    reason = f"timeout_in_{S.NAMES[int(expert.fail_state[i])]}"
                elif int(st[i]) == S.DONE and expert.t_state[i] > 0.5:
                    reason = "ok" if bool(success_now[i]) else ("grasp_failed" if max_cube_z[i] < 0.06 else "missed_tray")
                if reason is not None:
                    finished[i] = True
                    ep[i] = {
                        "round": r, "env": i, "success": reason == "ok", "reason": reason,
                        "time_s": round(steps * env.step_dt, 2),
                        "cube_final": [round(float(x), 4) for x in cube[i, :3]],
                        "tray": [round(float(x), 4) for x in obs["privileged"]["tray"][i, :3]],
                    }
                    if reason != "ok":
                        ep[i]["goal_err"] = round(float(expert.goal_err[i]), 4)
                        ep[i]["q"] = [round(float(x), 3) for x in obs["policy"]["state"][i]]
                        ep[i]["tcp"] = [round(float(x), 4) for x in obs["privileged"]["tcp"][i, :3]]
        total_steps += steps
        results += [e for e in ep if e is not None]
        print(f"[round {r}] " + " ".join(f"{e['reason']}" for e in ep), flush=True)
        if rec and frames:
            import imageio

            imageio.mimsave(f"{args_cli.out}/episode_{r:03d}.mp4", frames, fps=int(round(1 / env.step_dt)))
    results = results[: args_cli.episodes]
    wall = time.time() - t_start
    n_ok = sum(e["success"] for e in results)
    reasons = {}
    for e in results:
        reasons[e["reason"]] = reasons.get(e["reason"], 0) + 1
    ok_times = [e["time_s"] for e in results if e["success"]]
    summary = {
        "episodes": len(results), "success": n_ok, "success_rate": round(n_ok / max(1, len(results)), 3),
        "reasons": reasons, "mean_time_s_ok": round(float(np.mean(ok_times)), 2) if ok_times else None,
        "cameras": not args_cli.no_cameras, "num_envs": n, "wall_s": round(wall, 1),
        "control_steps_per_s": round(total_steps / wall, 1),
        "rss_gb": round(psutil.Process().memory_info().rss / 1e9, 2),
    }
    print("P1_RESULT", json.dumps(summary), flush=True)
    json.dump({"summary": summary, "episodes": results}, open(f"{args_cli.out}/result.json", "w"), indent=2)
    env.close()
