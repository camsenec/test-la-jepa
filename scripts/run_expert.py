"""Run the scripted expert on randomized pick-and-place episodes and report the success rate (gate G2).

Each round resets all envs, runs one episode per env, and scores it after the expert retreats.

  # G2 with cameras (sequential, records video of the first episodes)
  python scripts/run_expert.py --episodes 20 --video 3 --out runs/p1_g2
  # fast state-only statistics
  python scripts/run_expert.py --episodes 100 --num_envs 25 --no-cameras --out runs/p1_stats
  # G1: the same cell on the captured table (3DGS background + invisible colliders, piper_pickplace/room.py)
  python scripts/run_expert.py --episodes 20 --video 3 --out runs/g1_room \
      --room runs/3dgrut/<run>/usd/room.usda --room_report data/stray/<id>_pc/derived/report.json

With cameras it also logs peak GPU memory (nvidia-smi, whole GPU) and per-camera frame checks: "blank" (all
zero) and "stale" (identical to the previous control step's image) frames.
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
parser.add_argument("--room", default=None, help="room.usda from tools/room_capture/splat_to_isaac.py (G1 scene)")
parser.add_argument("--room_report", default=None, help="<pc>/derived/report.json with the table-top fit")
parser.add_argument("--room_end", type=int, default=-1, choices=[-1, 1], help="which table end the robot stands at")
add_launcher_args(parser)
args_cli, _ = parser.parse_known_args()
os.makedirs(args_cli.out, exist_ok=True)

from piper_pickplace.env_cfg import PickPlaceEnvCfg  # noqa: E402

env_cfg = PickPlaceEnvCfg()
env_cfg.scene.num_envs = args_cli.num_envs
env_cfg.seed = args_cli.seed
if args_cli.no_cameras:
    env_cfg.disable_cameras()
room_layout = None
if args_cli.room:
    from piper_pickplace.room import ROOM_KIT_ARGS, apply_room

    room_layout = apply_room(env_cfg, os.path.abspath(args_cli.room), args_cli.room_report, end=args_cli.room_end)
    args_cli.kit_args = ((getattr(args_cli, "kit_args", None) or "") + " " + ROOM_KIT_ARGS).strip()
    print("room layout:", json.dumps(room_layout), flush=True)


def _gpu_peak_sampler(stop, out):
    """Peak whole-GPU memory via nvidia-smi (includes the renderer, not only torch)."""
    import subprocess

    while not stop.is_set():
        try:
            v = int(subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                   capture_output=True, text=True, timeout=5).stdout.split()[0])
            out["peak_mib"] = max(out.get("peak_mib", 0), v)
        except Exception:
            pass
        stop.wait(0.5)

with launch_simulation(env_cfg, args_cli):
    import numpy as np
    import psutil
    import torch

    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.managers import SceneEntityCfg

    from piper_pickplace import mdp
    from piper_pickplace.expert import PickPlaceExpert, S

    import threading

    gpu, stop_gpu = {}, threading.Event()
    threading.Thread(target=_gpu_peak_sampler, args=(stop_gpu, gpu), daemon=True).start()
    env = ManagerBasedRLEnv(cfg=env_cfg)
    room_render = None
    if args_cli.room:
        from piper_pickplace.room import setup_room_rendering

        room_render = setup_room_rendering(env)
        print("room rendering:", json.dumps(room_render), flush=True)
    cams = [] if args_cli.no_cameras else ["rgb_fixed", "rgb_wrist"]
    fstats = {c: {"frames": 0, "blank": 0, "stale": 0} for c in cams}
    prev = {}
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
            for c in cams:
                img = obs["policy"][c][0]
                fs = fstats[c]
                fs["frames"] += 1
                fs["blank"] += int(img.max() == 0)
                fs["stale"] += int(c in prev and torch.equal(prev[c], img))
                prev[c] = img.clone()
                if r == 0 and steps == 1:
                    import imageio

                    imageio.imwrite(f"{args_cli.out}/first_{c}.png", img.cpu().numpy())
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
        "gpu_peak_mib": gpu.get("peak_mib"), "frames": fstats, "room": room_layout,
    }
    stop_gpu.set()
    print("P1_RESULT", json.dumps(summary), flush=True)
    json.dump({"summary": summary, "room_render": room_render, "episodes": results}, open(f"{args_cli.out}/result.json", "w"), indent=2)
    env.close()
