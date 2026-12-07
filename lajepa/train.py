"""Train the La-JEPA-style policy on precomputed features (lajepa/precompute.py).

Training example at frame t of an episode:
  observation  V-JEPA features of the clip [t-1, t] (both cameras)
  futures      features of the clips ending at t+4, t+8, ..., t+32 (8 steps x 2 frames = the 16 future frames of the
               paper, 32 frames ahead), pooled 4x5; steps past the episode end repeat the last frame and are masked
  actions      action[t : t+32], padded with the last action and masked past the end
  state        state[t];  text  the episode's instruction
Settings follow Table 10 of the paper where they fit an 8 GB GPU (AdamW, LR 5e-4, betas 0.9/0.95, matrix weight decay
0.01, clip 1, BF16, 5% warmup + cosine + final 10% constant at 1% of peak, conditioning dropout 0.1 for text, state
and one camera); the number of updates, batch and EMA decay are scaled down (see docs/07_lajepa_reimplementation.md).

  .venv-lajepa/bin/python -m lajepa.train --feats runs/varied/lajepa/feats --out runs/varied/lajepa/s_b64_30k \
      --steps 30000 --batch 64
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .model import LaJEPA, LaJEPAConfig

FUT_STRIDE = 4


class Norm:
    """Feature z-score per camera/channel; state/action 1st/99th percentiles -> [-1, 1] (clamped to +-5)."""

    def __init__(self, stats_path):
        s = np.load(stats_path)
        self.s = {k: s[k].astype(np.float32) for k in s.files}

    def feat(self, x, kind):  # x (..., C, N, F) with C in axis -3
        return (x - self.s[f"{kind}_mean"][:, None]) / self.s[f"{kind}_std"][:, None]

    def low(self, x, kind):
        lo, hi = self.s[f"{kind}_p01"], self.s[f"{kind}_p99"]
        return np.clip(2 * (x - lo) / np.maximum(hi - lo, 1e-6) - 1, -5, 5)

    def low_inv(self, y, kind):
        lo, hi = self.s[f"{kind}_p01"], self.s[f"{kind}_p99"]
        return (y + 1) / 2 * np.maximum(hi - lo, 1e-6) + lo


class Windows(Dataset):
    def __init__(self, feats_dir, horizon=32, fut_steps=8, episodes=None):
        self.dir = feats_dir
        self.meta = json.load(open(f"{feats_dir}/meta.json"))
        self.norm = Norm(f"{feats_dir}/stats.npz")
        t = np.load(f"{feats_dir}/text.npz")
        self.text = {int(i): (e, m) for i, e, m in zip(t["task_index"], t["emb"], t["mask"])}
        self.eps = [e for e in self.meta["episodes"] if episodes is None or e["episode"] in episodes]
        self.H, self.S = horizon, fut_steps
        self.index = [(k, t) for k, e in enumerate(self.eps) for t in range(e["frames"])]
        self.low = {}
        self._mm = {}

    def __len__(self):
        return len(self.index)

    def _arrays(self, k):
        if k not in self._mm:
            name = f"ep_{self.eps[k]['episode']:06d}"
            self._mm[k] = (np.load(f"{self.dir}/obs/{name}.npy", mmap_mode="r"),
                           np.load(f"{self.dir}/fut/{name}.npy", mmap_mode="r"))
            lo = np.load(f"{self.dir}/low/{name}.npz")
            self.low[k] = (lo["state"], lo["action"])
        return self._mm[k] + self.low[k]

    def __getitem__(self, i):
        k, t = self.index[i]
        obs_mm, fut_mm, state, action = self._arrays(k)
        T = len(state)
        fi = t + FUT_STRIDE * np.arange(1, self.S + 1)
        fut_pad = fi > T - 1
        fut = np.asarray(fut_mm[np.minimum(fi, T - 1)], np.float32).transpose(1, 0, 2, 3)  # (C, S, 20, F)
        obs = np.asarray(obs_mm[t], np.float32)
        ai = t + np.arange(self.H)
        act_pad = ai > T - 1
        act = action[np.minimum(ai, T - 1)]
        emb, mask = self.text[self.eps[k]["task_index"]]
        n = self.norm
        return {
            "obs": torch.from_numpy(n.feat(obs, "obs")),
            "fut": torch.from_numpy(n.feat(fut.reshape(fut.shape[0], -1, fut.shape[-1]), "fut").reshape(fut.shape)),
            "fut_pad": torch.from_numpy(fut_pad),
            "act": torch.from_numpy(n.low(act, "action").astype(np.float32)),
            "act_pad": torch.from_numpy(act_pad),
            "state": torch.from_numpy(n.low(state[t], "state").astype(np.float32)),
            "text": torch.from_numpy(emb.astype(np.float32)),
            "text_mask": torch.from_numpy(mask),
        }


def lr_at(step, total, peak, warm=0.05, tail=0.10, floor=0.01):
    w, decay_end = int(total * warm), int(total * (1 - tail))
    if step < w:
        return peak * (step + 1) / w
    if step >= decay_end:
        return peak * floor
    p = (step - w) / max(1, decay_end - w)
    return peak * (floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * p)))


def flow_loss(model, b, gen=None, drop_p=0.1, train=True):
    """Joint flow matching (paper eq. 1-2): independent tau_f, tau_a ~ U(0,1); MSE on velocities over supervised
    elements (futures of kept cameras inside the episode; actions inside the episode)."""
    obs, fut, act = b["obs"], b["fut"], b["act"]
    B, C = obs.shape[:2]
    dev = obs.device
    tf, ta = torch.rand(B, device=dev), torch.rand(B, device=dev)
    ef, ea = torch.randn_like(fut), torch.randn_like(act)
    fut_n = (1 - tf)[:, None, None, None, None] * ef + tf[:, None, None, None, None] * fut
    act_n = (1 - ta)[:, None, None] * ea + ta[:, None, None] * act
    cam_keep = torch.ones(B, C, dtype=torch.bool, device=dev)
    drop_text = drop_state = None
    if train and drop_p > 0:
        drop_cam = torch.rand(B, device=dev) < drop_p
        which = torch.randint(0, C, (B,), device=dev)
        cam_keep[drop_cam, which[drop_cam]] = False
        drop_text = torch.rand(B, device=dev) < drop_p
        drop_state = torch.rand(B, device=dev) < drop_p
    v_f, v_a = model(obs, fut_n, act_n, tf, ta, b["text"], b["text_mask"], b["state"], cam_keep=cam_keep,
                     drop_text=drop_text, drop_state=drop_state)
    sup_f = (cam_keep[:, :, None] & ~b["fut_pad"][:, None, :]).float()[..., None, None]
    err_f = ((v_f.float() - (fut - ef)) ** 2) * sup_f
    loss_f = err_f.sum() / (sup_f.sum() * fut.shape[3] * fut.shape[4]).clamp_min(1)
    sup_a = (~b["act_pad"]).float()[..., None]
    loss_a = (((v_a.float() - (act - ea)) ** 2) * sup_a).sum() / (sup_a.sum() * act.shape[2]).clamp_min(1)
    return loss_f + loss_a, loss_f.detach(), loss_a.detach()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feats", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--ema", type=float, default=0.9995)
    ap.add_argument("--width", type=int, default=384)
    ap.add_argument("--depth", type=int, default=12)
    ap.add_argument("--heads", type=int, default=6)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--save_every", type=int, default=5000)
    ap.add_argument("--log_every", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--grad_ckpt", type=int, default=1, help="activation checkpointing per layer")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--max_steps_this_run", type=int, default=0, help="stop early (speed test)")
    a = ap.parse_args()
    os.makedirs(f"{a.out}/checkpoints", exist_ok=True)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    ds = Windows(a.feats)
    cfg = LaJEPAConfig(width=a.width, depth=a.depth, heads=a.heads)
    model = LaJEPA(cfg).cuda()
    model.grad_ckpt = a.grad_ckpt
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    decay = [p for n, p in model.named_parameters() if p.ndim >= 2 and "emb" not in n and "act_pos" not in n
             and "null" not in n and "cond_kind" not in n]
    no_decay = [p for n, p in model.named_parameters() if not any(p is q for q in decay)]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.01}, {"params": no_decay, "weight_decay": 0.0}],
                            lr=a.lr, betas=(0.9, 0.95), fused=True)
    step = 0
    if a.resume:
        ck = torch.load(a.resume, map_location="cuda", weights_only=False)
        model.load_state_dict(ck["model"])
        ema.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["opt"])
        step = ck["step"]
    info = {"params": model.num_params(), "windows": len(ds), "episodes": len(ds.eps), "cfg": cfg.to_dict(),
            "args": vars(a)}
    json.dump(info, open(f"{a.out}/run.json", "w"), indent=1)
    print(json.dumps({k: info[k] for k in ("params", "windows", "episodes")}), flush=True)
    gen = torch.Generator().manual_seed(a.seed + step)
    dl = DataLoader(ds, batch_size=a.batch, shuffle=True, num_workers=a.workers, drop_last=True, pin_memory=True,
                    persistent_workers=True, generator=gen)
    log = open(f"{a.out}/train_log.jsonl", "a")
    it = iter(dl)
    t0, tl, acc = time.time(), time.time(), []
    torch.cuda.reset_peak_memory_stats()
    run_steps = 0
    while step < a.steps:
        try:
            b = next(it)
        except StopIteration:
            it = iter(dl)
            b = next(it)
        b = {k: v.cuda(non_blocking=True) for k, v in b.items()}
        for g in opt.param_groups:
            g["lr"] = lr_at(step, a.steps, a.lr)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, lf, la = flow_loss(model, b)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            d = min(a.ema, (1 + step) / (10 + step))
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.lerp_(pm, 1 - d)
        acc.append((float(loss), float(lf), float(la), float(gn)))
        step += 1
        run_steps += 1
        if step % a.log_every == 0:
            m = np.mean(acc, 0)
            rec = {"step": step, "loss": round(m[0], 5), "loss_fut": round(m[1], 5), "loss_act": round(m[2], 5),
                   "grad_norm": round(m[3], 3), "lr": opt.param_groups[0]["lr"],
                   "s_per_step": round((time.time() - tl) / a.log_every, 3),
                   "mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2), "elapsed_s": round(time.time() - t0)}
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(rec, flush=True)
            acc, tl = [], time.time()
        if step % a.save_every == 0 or step == a.steps:
            ck = {"model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(), "step": step,
                  "cfg": cfg.to_dict(), "feats": os.path.abspath(a.feats)}
            torch.save(ck, f"{a.out}/checkpoints/step_{step:06d}.pt")
            torch.save({k: ck[k] for k in ("ema", "cfg", "feats", "step")}, f"{a.out}/checkpoints/last_ema.pt")
        if a.max_steps_this_run and run_steps >= a.max_steps_this_run:
            break
    print("done", step, flush=True)


if __name__ == "__main__":
    main()
