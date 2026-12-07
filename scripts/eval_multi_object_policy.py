"""Closed-loop evaluation of a learned policy in the varied scene (piper_pickplace/objects.py).

Like scripts/eval_cube_policy.py (policy served by tools/serve_lerobot_policy.py over 127.0.0.1), but every episode has its own
objects, colours, tray side and instruction. Layouts come from a seed the training data did not use and carry no
recovery perturbation. Logged per episode, besides success:
  lifted         the target rose 4 cm above its resting height
  wrong_object   a distractor was lifted 3 cm or moved 3 cm (the policy went for the wrong object)
  closes         how many times the gripper command closed (2+ = the policy tried again)
  time_s         time to success; success within 20 s (the old limit) is reported too

  python scripts/eval_multi_object_policy.py --episodes 100 --seed 2000 --out runs/varied_eval/plain --headless
  python scripts/eval_multi_object_policy.py --episodes 50 --seed 2000 --out runs/varied_eval/room --headless $R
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
parser.add_argument("--episodes", type=int, default=50)
parser.add_argument("--seed", type=int, default=2000, help="layout/domain seed (training used 0)")
parser.add_argument("--layouts", default=None, help="layouts.json to evaluate instead of sampling")
parser.add_argument("--time_limit", type=float, default=30.0, help="episode length [s]")
parser.add_argument("--hold_s", type=float, default=0.5)
parser.add_argument("--video", type=int, default=5, help="save mp4s of the first N episodes")
parser.add_argument("--out", required=True)
parser.add_argument("--room", default=None)
parser.add_argument("--room_report", default=None)
parser.add_argument("--room_end", type=int, default=1, choices=[-1, 1])
add_launcher_args(parser)
args_cli, _ = parser.parse_known_args()
os.makedirs(args_cli.out, exist_ok=True)

from piper_pickplace import env_cfg as cfg_mod  # noqa: E402
from piper_pickplace import objects as O  # noqa: E402

if args_cli.layouts:
    layouts = json.load(open(args_cli.layouts))["layouts"][: args_cli.episodes]
else:
    layouts = O.sample_layouts(args_cli.episodes, args_cli.seed, domain=True, perturb=False)
json.dump({"seed": args_cli.seed, "source": args_cli.layouts, "layouts": layouts},
          open(f"{args_cli.out}/layouts.json", "w"), indent=1)

env_cfg = cfg_mod.VariedPickPlaceEnvCfg()
env_cfg.scene.num_envs = 1
env_cfg.seed = 0
env_cfg.episode_length_s = args_cli.time_limit
if args_cli.room:
    from piper_pickplace.room import ROOM_KIT_ARGS, apply_room

    apply_room(env_cfg, os.path.abspath(args_cli.room), args_cli.room_report, end=args_cli.room_end,
               y_shift=O.ROOM_Y_SHIFT)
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
    for n_ep, lay in enumerate(layouts):
        O.apply_layout(env, lay, plain=not args_cli.room)
        apply_domain(env, lay.get("domain"))
        obs, _ = env.reset()
        client.reset()
        names = [o["name"] for o in lay["objects"]]
        assets = [env.scene["obj_" + n] for n in names]
        origin = env.scene.env_origins[0]
        start = [(a.data.root_pos_w.torch[0] - origin).cpu().numpy() for a in assets]
        frames = [] if n_ep < args_cli.video else None
        in_tray, steps, lat, reason, t_ep = 0, 0, [], None, time.time()
        max_rise = np.zeros(len(assets))
        max_move = np.zeros(len(assets))
        closes, was_open = 0, True
        while reason is None:
            fixed = obs["policy"]["rgb_fixed"][0].cpu().numpy()
            wrist = obs["policy"]["rgb_wrist"][0].cpu().numpy()
            state = obs["policy"]["state"][0].cpu().numpy()
            if frames is not None:
                frames.append(np.concatenate([fixed, wrist], axis=1)[::2, ::2])
            act, ms = client.act(fixed, wrist, state, lay["instruction"])
            lat.append(ms)
            if was_open and act[6] < 0.02:
                closes += 1
                was_open = False
            elif act[6] > 0.05:
                was_open = True
            obs, _, term, trunc, _ = env.step(torch.tensor(act[None], device=env.device))
            steps += 1
            for k, a in enumerate(assets):
                p = (a.data.root_pos_w.torch[0] - origin).cpu().numpy()
                max_rise[k] = max(max_rise[k], p[2] - start[k][2])
                max_move[k] = max(max_move[k], float(np.linalg.norm(p[:2] - start[k][:2])))
            in_tray = in_tray + 1 if bool(mdp.target_in_tray(env)[0]) else 0
            if in_tray >= hold_steps:
                reason = "ok"
            elif bool(term[0]):
                reason = "dropped"
            elif bool(trunc[0]):
                reason = "timeout"
        wrong = bool(((max_rise[1:] > 0.03) | (max_move[1:] > 0.03)).any()) if len(assets) > 1 else False
        t_s = round(steps * env.step_dt, 2)
        r = {"index": lay["index"], "success": reason == "ok", "success_20s": reason == "ok" and t_s <= 20.0,
             "reason": reason, "steps": steps, "time_s": t_s, "lifted": bool(max_rise[0] > 0.04),
             "wrong_object": wrong, "closes": closes, "target": lay["target"], "color": lay["objects"][0]["color"],
             "n_distractors": len(assets) - 1, "tray_side": "left" if lay["tray"]["y"] > 0 else "right",
             "instruction": lay["instruction"], "max_rise": [round(float(x), 3) for x in max_rise],
             "server_ms_mean": round(float(np.mean(lat)), 1), "wall_s": round(time.time() - t_ep, 1)}
        results.append(r)
        log.write(json.dumps(r) + "\n")
        log.flush()
        if frames:
            imageio.mimsave(f"{args_cli.out}/ep_{lay['index']:03d}_{reason}.mp4", frames, fps=round(1 / env.step_dt))
        k = sum(x["success"] for x in results)
        print(f"[ep {lay['index']}] {reason} t={t_s} lifted={r['lifted']} wrong={wrong} closes={closes} "
              f"{lay['target']}/{r['color']} d={r['n_distractors']} -> {k}/{len(results)}", flush=True)

    def rate(rs):
        k = sum(x["success"] for x in rs)
        return {"n": len(rs), "success": k, "rate": round(k / max(1, len(rs)), 3), "wilson95": wilson(k, len(rs))}

    k = sum(r["success"] for r in results)
    summary = {"background": background, "episodes": len(results), "success": k,
               "success_rate": round(k / max(1, len(results)), 3), "wilson95": wilson(k, len(results)),
               "success_20s": sum(r["success_20s"] for r in results), "lifted": sum(r["lifted"] for r in results),
               "wrong_object": sum(r["wrong_object"] for r in results),
               "retried": sum(r["closes"] >= 2 for r in results),
               "retried_and_succeeded": sum(r["closes"] >= 2 and r["success"] for r in results),
               "reasons": {x: sum(r["reason"] == x for r in results) for x in sorted({r["reason"] for r in results})},
               "by_target": {t: rate([r for r in results if r["target"] == t]) for t in sorted({r["target"] for r in results})},
               "by_distractors": {str(d): rate([r for r in results if r["n_distractors"] == d]) for d in (0, 1, 2)},
               "by_tray_side": {s: rate([r for r in results if r["tray_side"] == s]) for s in ("left", "right")},
               "mean_time_success_s": round(float(np.mean([r["time_s"] for r in results if r["success"]] or [0])), 2),
               "time_limit_s": args_cli.time_limit, "server": server_info, "seed": args_cli.seed,
               "wall_s": round(time.time() - t0, 1)}
    print("EVAL_VARIED", json.dumps(summary), flush=True)
    json.dump({"summary": summary, "episodes": results}, open(f"{args_cli.out}/result.json", "w"), indent=1)
    client.close()
    env.close()
