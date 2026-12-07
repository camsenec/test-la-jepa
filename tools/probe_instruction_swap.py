"""Does a trained policy use the instruction to choose the object? (offline, on recorded frames)

For dataset episodes with distractors, the first frame (arm at home, all objects visible) is fed twice: with the
episode's own instruction and with the instruction rewritten to name a distractor. Same noise for both. The base
joint (joint1) at the end of the predicted chunk shows where the arm is heading; it is compared with the joint1 the
expert used to reach the target and the joint1 a distractor would need (bearing difference added to the expert's).
A policy that reads the instruction heads for the target with the real instruction and for the distractor with the
rewritten one.

  .venv-smolvla/bin/python tools/probe_instruction_swap.py --ckpt runs/varied/smolvla_b16_25k/checkpoints/last/pretrained_model \
      --root runs/varied/lerobot_v30 --out runs/varied/langprobe/smolvla.json --device cpu
"""

import argparse
import json
import math
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from piper_pickplace import objects as O  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--root", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--n", type=int, default=40)
ap.add_argument("--min_sep", type=float, default=0.35, help="min |bearing(target) - bearing(distractor)| [rad]")
ap.add_argument("--device", default="cpu")
ap.add_argument("--threads", type=int, default=4)
a = ap.parse_args()
torch.set_num_threads(a.threads)

from lerobot.configs.policies import PreTrainedConfig  # noqa: E402
from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: E402
from lerobot.policies.factory import get_policy_class, make_pre_post_processors  # noqa: E402

cfg = PreTrainedConfig.from_pretrained(a.ckpt)
cfg.pretrained_path, cfg.device = a.ckpt, a.device
policy = get_policy_class(cfg.type).from_pretrained(a.ckpt, config=cfg).to(a.device).eval()
pre, post = make_pre_post_processors(cfg, pretrained_path=a.ckpt,
                                     preprocessor_overrides={"device_processor": {"device": a.device}})
ds = LeRobotDataset("r2s2r/piper_pickplace", root=a.root)
side = [json.loads(x) for x in open(f"{a.root}/meta/r2s2r_episodes.jsonl")]
NOUN = {o["name"]: o["noun"] for o in O.OBJECTS}
raw_cache = {}


def raw_info(raw_rel):
    raw = os.path.normpath(os.path.join(a.root, raw_rel))
    d, ep = os.path.dirname(raw), os.path.basename(raw)
    if d not in raw_cache:
        lays = {l["index"]: l for l in json.load(open(f"{d}/layouts.json"))["layouts"]}
        eps = {e["dir"]: e for e in map(json.loads, open(f"{d}/episodes.jsonl"))}
        raw_cache[d] = (lays, eps)
    lays, eps = raw_cache[d]
    e = eps[ep]
    return raw, e, lays[e["index"]]


def bearing(o):
    return math.atan2(o["y"], o["x"])


cands = []
for i, s in enumerate(side):
    if s.get("start_frame", 0) or "head_copy_of" in s:  # recovery segments start mid-task; head copies repeat
        continue
    raw, e, lay = raw_info(s["raw"])
    if len(lay["objects"]) < 2:
        continue
    t = lay["objects"][0]
    ds_ = sorted(lay["objects"][1:], key=lambda o: -abs(bearing(o) - bearing(t)))
    d = ds_[0]
    if abs(bearing(d) - bearing(t)) < a.min_sep:
        continue
    cands.append((i, raw, e, lay, d))
rng = np.random.default_rng(0)
cands = [cands[k] for k in sorted(rng.choice(len(cands), size=min(a.n, len(cands)), replace=False))]
ep_from = ds.meta.episodes["dataset_from_index"]

rows = []
for i, raw, e, lay, d in cands:
    t = lay["objects"][0]
    item = ds[int(ep_from[i])]
    data = np.load(f"{raw}/data.npz")
    es = data["expert_state"]
    j1_target = float(data["action"][int(np.flatnonzero(es == 1)[0]), 0])  # expert joint1 when descending
    j1_dist = j1_target + (bearing(d) - bearing(t))  # joint1 = bearing (expert data: slope 1.000, corr 1.000)
    j1_expert_end = float(data["action"][40:50, 0].mean())  # what the policy was trained to predict here
    tpl = lay["template"]
    swapped = tpl.format(obj=f"{d['color']} {NOUN[d['name']]}", tray=lay["tray"]["color"])
    out = {}
    for tag, task in (("own", lay["instruction"]), ("swapped", swapped)):
        batch = {k: v[None] for k, v in item.items() if k.startswith("observation.images.")}
        batch.update({"observation.state": item["observation.state"][None], "task": [task]})
        torch.manual_seed(0)
        with torch.inference_mode():
            policy.reset()
            chunk = policy.predict_action_chunk(pre(batch))
            chunk = post(chunk)
        j1 = float(chunk[0, -10:, 0].mean())
        out[tag] = {"task": task, "j1_end": j1,
                    "toward": "target" if abs(j1 - j1_target) < abs(j1 - j1_dist) else "distractor"}
    rows.append({"episode": i, "raw": os.path.relpath(raw, a.root), "j1_target": j1_target, "j1_distractor": j1_dist,
                 "j1_expert_end": j1_expert_end,
                 "j1_change": out["swapped"]["j1_end"] - out["own"]["j1_end"], **out})
    print(i, f"target {j1_target:+.2f} distractor {j1_dist:+.2f} expert {j1_expert_end:+.2f} | own {out['own']['j1_end']:+.2f} "
          f"({out['own']['toward']}) swapped {out['swapped']['j1_end']:+.2f} ({out['swapped']['toward']})", flush=True)

n = len(rows)
summ = {"episodes": n,
        "own_toward_target": sum(r["own"]["toward"] == "target" for r in rows),
        "swapped_toward_distractor": sum(r["swapped"]["toward"] == "distractor" for r in rows),
        "mean_abs_own_minus_expert": float(np.mean([abs(r["own"]["j1_end"] - r["j1_expert_end"]) for r in rows])),
        "mean_abs_j1_change": float(np.mean([abs(r["j1_change"]) for r in rows])),
        "mean_abs_target_distractor_gap": float(np.mean([abs(r["j1_distractor"] - r["j1_target"]) for r in rows]))}
print("SUMMARY", json.dumps(summ), flush=True)
os.makedirs(os.path.dirname(a.out), exist_ok=True)
json.dump({"ckpt": os.path.abspath(a.ckpt), "summary": summ, "rows": rows}, open(a.out, "w"), indent=1)
