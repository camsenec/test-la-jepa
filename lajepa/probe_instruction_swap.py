"""Instruction-swap probe for a La-JEPA-style checkpoint (same episodes and criterion as tools/probe_instruction_swap.py).

For dataset episodes with distractors, frame 0 (precomputed V-JEPA features) is fed with the episode's instruction
and with the instruction rewritten to name a distractor, with the same noise. The base joint at the end of the
predicted chunk (last 10 of 32 actions, ~1.5-2 s ahead) is compared with the expert's joint1 for the target and the
joint1 a distractor would need.

  .venv-lajepa/bin/python -m lajepa.probe_instruction_swap --ckpt runs/varied/lajepa/s_b64_20k/checkpoints/last_ema.pt \
      --root runs/varied/lerobot_v30 --out runs/varied/langprobe/lajepa.json
"""

from __future__ import annotations

import argparse
import json
import math
import os

import numpy as np
import torch

from . import encoders as E
from .model import LaJEPA, LaJEPAConfig
from .train import Norm

import sys

sys.path.insert(0, E.REPO)
from piper_pickplace import objects as O  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--root", required=True, help="LeRobot dataset the features were computed from")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--min_sep", type=float, default=0.35)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    dev = a.device
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    cfg = LaJEPAConfig(**{k: tuple(v) if isinstance(v, list) else v for k, v in ck["cfg"].items()})
    model = LaJEPA(cfg)
    model.load_state_dict(ck["ema"])
    model = model.to(dev).eval()
    feats = E.resolve_feats(ck["feats"])
    norm = Norm(os.path.join(feats, "stats.npz"))
    tok, tm = E.load_text_encoder(dev)
    NOUN = {o["name"]: o["noun"] for o in O.OBJECTS}
    side = [json.loads(x) for x in open(f"{a.root}/meta/r2s2r_episodes.jsonl")]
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

    # identical selection to tools/probe_instruction_swap.py (same candidate order and rng)
    cands = []
    for i, s in enumerate(side):
        if s.get("start_frame", 0) or "head_copy_of" in s:
            continue
        raw, e, lay = raw_info(s["raw"])
        if len(lay["objects"]) < 2:
            continue
        t = lay["objects"][0]
        d = sorted(lay["objects"][1:], key=lambda o: -abs(bearing(o) - bearing(t)))[0]
        if abs(bearing(d) - bearing(t)) < a.min_sep:
            continue
        cands.append((i, raw, e, lay, d))
    rng = np.random.default_rng(0)
    cands = [cands[k] for k in sorted(rng.choice(len(cands), size=min(a.n, len(cands)), replace=False))]

    H = cfg.horizon
    rows = []
    for i, raw, e, lay, d in cands:
        t = lay["objects"][0]
        data = np.load(f"{raw}/data.npz")
        es = data["expert_state"]
        j1_target = float(data["action"][int(np.flatnonzero(es == 1)[0]), 0])
        j1_dist = j1_target + (bearing(d) - bearing(t))
        j1_expert_end = float(data["action"][H - 10:H, 0].mean())
        obs = np.load(f"{feats}/obs/ep_{i:06d}.npy", mmap_mode="r")[0].astype(np.float32)
        obs = torch.from_numpy(norm.feat(obs, "obs"))[None].to(dev)
        low = np.load(f"{feats}/low/ep_{i:06d}.npz")
        st = torch.from_numpy(norm.low(low["state"][0].astype(np.float32), "state").astype(np.float32))[None].to(dev)
        swapped = lay["template"].format(obj=f"{d['color']} {NOUN[d['name']]}", tray=lay["tray"]["color"])
        out = {}
        for tag, task in (("own", lay["instruction"]), ("swapped", swapped)):
            emb, m = E.encode_texts(tok, tm, [task])
            te, tmask = torch.from_numpy(emb.astype(np.float32)).to(dev), torch.from_numpy(m).to(dev)
            noise = torch.randn(1, H, cfg.act_dim, device=dev, generator=torch.Generator(device=dev).manual_seed(0))
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
                act = model.sample_actions(obs, te, tmask, st, steps=10, noise=noise)
            act = norm.low_inv(act[0].float().cpu().numpy(), "action")
            j1 = float(act[-10:, 0].mean())
            out[tag] = {"task": task, "j1_end": j1,
                        "toward": "target" if abs(j1 - j1_target) < abs(j1 - j1_dist) else "distractor"}
        rows.append({"episode": i, "raw": os.path.relpath(raw, a.root), "j1_target": j1_target,
                     "j1_distractor": j1_dist, "j1_expert_end": j1_expert_end,
                     "j1_change": out["swapped"]["j1_end"] - out["own"]["j1_end"], **out})
        print(i, f"target {j1_target:+.2f} distractor {j1_dist:+.2f} expert {j1_expert_end:+.2f} | own "
              f"{out['own']['j1_end']:+.2f} ({out['own']['toward']}) swapped {out['swapped']['j1_end']:+.2f} "
              f"({out['swapped']['toward']})", flush=True)
    summ = {"episodes": len(rows),
            "own_toward_target": sum(r["own"]["toward"] == "target" for r in rows),
            "swapped_toward_distractor": sum(r["swapped"]["toward"] == "distractor" for r in rows),
            "mean_abs_own_minus_expert": float(np.mean([abs(r["own"]["j1_end"] - r["j1_expert_end"]) for r in rows])),
            "mean_abs_j1_change": float(np.mean([abs(r["j1_change"]) for r in rows])),
            "mean_abs_target_distractor_gap": float(np.mean([abs(r["j1_distractor"] - r["j1_target"]) for r in rows]))}
    print("SUMMARY", json.dumps(summ), flush=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump({"ckpt": os.path.abspath(a.ckpt), "summary": summ, "rows": rows}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
