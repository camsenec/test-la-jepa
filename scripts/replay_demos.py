"""P3 / gate G3 (b, c): replay the actions stored in the LeRobotDataset and check image/state sync.

Input is the export of tools/lerobot_dataset.py (actions and states as LeRobotDataset returns them, plus each episode's
placement and raw recording). Run once per background (episodes of the other background are skipped):

  python scripts/replay_demos.py --export runs/p3/lerobot_s0_replay --out runs/p3/g3_plain --headless
  python scripts/replay_demos.py --export runs/p3/lerobot_s0_replay --out runs/p3/g3_room --headless \
      --room runs/3dgrut/<run>/usd/room.usda --room_report data/stray/<id>_pc/derived/report.json --room_end 1

(b) Replay: same placement, then the stored actions open loop (no expert). The task must succeed, and the state and
    cube trajectories are compared with the recording.
(c) Sync: for a few frames t, put the robot at the stored state[t] and the cube/tray at their recorded poses, render,
    and compare with the stored images t-1, t, t+1. Image t must match best, i.e. image t shows the state at t.
    Only frames where the arm moves are used, and a camera whose best and second-best offsets are within 1 dB
    (it sees nearly the same picture at t-1, t, t+1, e.g. the wrist camera holding the cube) is reported as
    "indistinct" rather than judged.
"""

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser()
parser.add_argument("--export", required=True, help="output of tools/lerobot_dataset.py export")
parser.add_argument("--out", required=True)
parser.add_argument("--episodes", type=int, nargs="*", default=None, help="LeRobot episode indices (default: all)")
parser.add_argument("--sync_episodes", type=int, default=2, help="run the sync check on the first N replayed episodes")
parser.add_argument("--room", default=None)
parser.add_argument("--room_report", default=None)
parser.add_argument("--room_end", type=int, default=1, choices=[-1, 1])
add_launcher_args(parser)
args_cli, _ = parser.parse_known_args()
os.makedirs(args_cli.out, exist_ok=True)

from piper_pickplace import env_cfg as cfg_mod  # noqa: E402

exp = json.load(open(f"{args_cli.export}/episodes.json"))
background = "room" if args_cli.room else "plain"
episodes = [e for e in exp["episodes"] if e["background"] == background
            and (args_cli.episodes is None or e["episode_index"] in args_cli.episodes)]

env_cfg = cfg_mod.PickPlaceEnvCfg()
env_cfg.scene.num_envs = 1
env_cfg.seed = 0
env_cfg.use_fixed_placements()
if args_cli.room:
    from piper_pickplace.room import ROOM_KIT_ARGS, apply_room

    apply_room(env_cfg, os.path.abspath(args_cli.room), args_cli.room_report, end=args_cli.room_end)
    args_cli.kit_args = ((getattr(args_cli, "kit_args", None) or "") + " " + ROOM_KIT_ARGS).strip()

with launch_simulation(env_cfg, args_cli):
    import numpy as np
    import torch
    from PIL import Image

    from isaaclab.envs import ManagerBasedRLEnv

    from piper_pickplace import mdp
    from piper_pickplace.domain_randomization import apply_domain

    env = ManagerBasedRLEnv(cfg=env_cfg)
    if args_cli.room:
        from piper_pickplace.room import setup_room_rendering

        setup_room_rendering(env)
    robot, cube, tray = env.scene["robot"], env.scene["cube"], env.scene["tray"]
    names = robot.joint_names
    origin = env.scene.env_origins[0]
    ids0 = torch.tensor([0], device=env.device)

    def psnr(a, b):
        mse = np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2)
        return float(10 * np.log10(255.0**2 / max(mse, 1e-6)))

    def render_state(state7, cube7, tray7):
        """Put the robot at a stored state and the objects at recorded poses, render both cameras."""
        q = torch.zeros(1, len(names), device=env.device)
        for j, n in enumerate(["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"]):
            q[0, names.index(n)] = float(state7[j])
        q[0, names.index("joint7")] = float(state7[6]) / 2
        q[0, names.index("joint8")] = -float(state7[6]) / 2
        robot.write_joint_state_to_sim_index(position=q, velocity=torch.zeros_like(q), env_ids=ids0)
        for obj, p in ((cube, cube7), (tray, tray7)):
            pose = torch.tensor(p, dtype=torch.float32, device=env.device)[None].clone()
            pose[:, :3] += origin
            obj.write_root_pose_to_sim_index(root_pose=pose, env_ids=ids0)
            obj.write_root_velocity_to_sim_index(root_velocity=torch.zeros(1, 6, device=env.device), env_ids=ids0)
        env.scene.write_data_to_sim()
        env.sim.forward()
        for _ in range(3):
            env.sim.render()
        out = {}
        for k in ("fixed", "wrist"):
            c = env.scene[f"cam_{k}"]
            c.update(0.0, force_recompute=True)
            rgb = c.data.output["rgb"]
            rgb = rgb.torch if hasattr(rgb, "torch") else rgb
            out[k] = rgb[0, ..., :3].cpu().numpy()
        return out

    results, t0 = [], time.time()
    for n_done, e in enumerate(episodes):
        d = np.load(f"{args_cli.export}/episode_{e['episode_index']:06d}.npz")
        raw = os.path.normpath(os.path.join(exp["root"], e["raw"]))
        gt = np.load(f"{raw}/data.npz")
        actions, states = d["action"], d["state"]
        pl = e["placement"]
        env.r2s2r_placement = {k: torch.tensor([pl[k]["offset"]], dtype=torch.float32) for k in ("cube", "tray")}
        apply_domain(env, pl.get("domain"))  # same lighting / camera poses as the recording
        obs, _ = env.reset()
        st_err, cube_err = [], []
        for t in range(len(actions)):
            st_err.append(np.abs(obs["policy"]["state"][0].cpu().numpy() - states[t]))
            cube_err.append(float(np.linalg.norm(obs["privileged"]["cube"][0, :3].cpu().numpy() - gt["cube"][t, :3])))
            obs, _, term, trunc, _ = env.step(torch.tensor(actions[t][None], device=env.device))
        ok = bool(mdp.cube_in_tray(env)[0])
        st_err = np.stack(st_err)
        r = {"episode_index": e["episode_index"], "raw": e["raw"], "frames": len(actions), "replay_success": ok,
             "max_state_err_rad": round(float(st_err[:, :6].max()), 5),
             "max_gripper_err_m": round(float(st_err[:, 6].max()), 5),
             "max_cube_pos_err_m": round(float(np.max(cube_err)), 5),
             "final_cube": [round(float(x), 4) for x in obs["privileged"]["cube"][0, :3]]}
        if n_done < args_cli.sync_episodes:
            N = len(states)
            sync = []
            # judge only frames where the arm moves between t-1 and t+1 (a still arm makes all three images equal)
            motion = np.abs(states[2:, :6] - states[:-2, :6]).max(axis=1)
            moving = np.nonzero(motion > 0.02)[0] + 1
            picks = moving[np.linspace(0, len(moving) - 1, 5).round().astype(int)] if len(moving) else []
            for t in sorted({int(x) for x in picks}):
                img = render_state(states[t], gt["cube"][t], gt["tray"][t])
                row = {"t": t}
                for k in ("fixed", "wrist"):
                    ref = {o: np.asarray(Image.open(f"{raw}/{k}/{t + o:06d}.png").convert("RGB")) for o in (-1, 0, 1)}
                    ps = {o: round(psnr(img[k], ref[o]), 2) for o in ref}
                    row[k] = ps
                    order = sorted(ps, key=ps.get, reverse=True)
                    # a camera that sees (almost) the same picture at t-1, t, t+1 cannot tell the offset
                    row[f"{k}_best"] = order[0] if ps[order[0]] - ps[order[1]] >= 1.0 else "indistinct"
                    if t == sorted({int(x) for x in picks})[len(picks) // 2]:
                        Image.fromarray(np.concatenate([ref[0], img[k]], axis=1)).save(
                            f"{args_cli.out}/sync_ep{e['episode_index']:03d}_t{t:03d}_{k}.png")
                sync.append(row)
            r["sync"] = sync
            decided = [s[f"{k}_best"] for s in sync for k in ("fixed", "wrist") if s[f"{k}_best"] != "indistinct"]
            r["sync_decided"] = len(decided)
            r["sync_indistinct"] = 2 * len(sync) - len(decided)
            r["sync_ok"] = len(decided) > 0 and all(b == 0 for b in decided)
        results.append(r)
        print(f"[ep {e['episode_index']}] replay_success={ok} max_state_err={r['max_state_err_rad']} rad "
              f"max_cube_err={r['max_cube_pos_err_m']} m" + (f" sync_ok={r['sync_ok']}" if "sync" in r else ""), flush=True)
    summary = {"background": background, "episodes": len(results),
               "replay_success": sum(r["replay_success"] for r in results),
               "max_state_err_rad": max([r["max_state_err_rad"] for r in results] or [None]),
               "max_cube_pos_err_m": max([r["max_cube_pos_err_m"] for r in results] or [None]),
               "sync_checked": sum("sync" in r for r in results),
               "sync_frames_decided": sum(r.get("sync_decided", 0) for r in results),
               "sync_frames_indistinct": sum(r.get("sync_indistinct", 0) for r in results),
               "sync_ok": all(r.get("sync_ok", True) for r in results), "wall_s": round(time.time() - t0, 1)}
    print("G3B", json.dumps(summary), flush=True)
    json.dump({"summary": summary, "episodes": results}, open(f"{args_cli.out}/result.json", "w"), indent=1)
    env.close()
