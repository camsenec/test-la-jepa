"""Encode a LeRobot v3.0 dataset (tools/lerobot_dataset.py output) once with the frozen encoders.

Per episode (frame t = the 2-frame clip [t-1, t], the first frame repeated at t=0):
  obs/ep_XXXXXX.npy   (T, 2 cams, 80, 1024) float16   V-JEPA 2.1 features, 2x2 mean-pooled (8x10 tokens)
  fut/ep_XXXXXX.npy   (T, 2 cams, 20, 1024) float16   the same clip pooled 4x4 (4x5 tokens): future targets
  low/ep_XXXXXX.npz   state (T,7), action (T,7), task_index
text.npz: FLAN-T5-large encodings of every task string (TEXT_LEN tokens, zero-padded) + mask.
stats.npz: per camera/channel mean and std of obs and future features (training-set statistics, separately for the
targets as in the paper), and per-channel 1st/99th percentiles of state and action (mapped to [-1, 1] in training).

  .venv-lajepa/bin/python -m lajepa.precompute --root runs/varied/lerobot_v30 --out runs/varied/lajepa/feats
"""

from __future__ import annotations

import argparse
import glob
import io
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image

from . import encoders as E

CAMS = ("observation.images.fixed", "observation.images.wrist")


def iter_episodes(root):
    """Yield (episode_index, {cols}) in order, reading the parquet files of a v3.0 dataset sequentially."""
    files = sorted(glob.glob(f"{root}/data/*/*.parquet"))
    cur, buf = None, None
    cols = list(CAMS) + ["observation.state", "action", "episode_index", "frame_index", "task_index"]
    for f in files:
        pf = pq.ParquetFile(f)
        for rg in range(pf.metadata.num_row_groups):
            d = pf.read_row_group(rg, columns=cols).to_pydict()
            for i, ep in enumerate(d["episode_index"]):
                if ep != cur:
                    if buf is not None:
                        yield cur, buf
                    cur, buf = ep, {k: [] for k in cols}
                for k in cols:
                    buf[k].append(d[k][i])
    if buf is not None:
        yield cur, buf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--limit", type=int, default=0, help="first N episodes only (test)")
    a = ap.parse_args()
    for sub in ("obs", "fut", "low"):
        os.makedirs(f"{a.out}/{sub}", exist_ok=True)
    tasks = pq.read_table(f"{a.root}/meta/tasks.parquet").to_pydict()
    tasks = dict(zip(tasks["task_index"], tasks["task"]))
    info = json.load(open(f"{a.root}/meta/info.json"))

    # text
    if not os.path.exists(f"{a.out}/text.npz"):
        tok, tm = E.load_text_encoder("cuda")
        order = sorted(tasks)
        emb, mask = E.encode_texts(tok, tm, [tasks[i] for i in order])
        np.savez(f"{a.out}/text.npz", emb=emb, mask=mask, task_index=np.array(order), tasks=np.array([tasks[i] for i in order]))
        del tm
        torch.cuda.empty_cache()
        print(f"text: {len(order)} tasks, max {int(mask.sum(1).max())} tokens", flush=True)

    enc = E.load_vjepa("cuda")
    pool = ThreadPoolExecutor(8)
    sums = {k: np.zeros((2, E.FEAT_DIM)) for k in ("obs", "fut")}
    sqs = {k: np.zeros((2, E.FEAT_DIM)) for k in ("obs", "fut")}
    counts = {"obs": 0, "fut": 0}
    states, actions, eps = [], [], []
    t0, n_frames = time.time(), 0
    for ep, d in iter_episodes(a.root):
        if a.limit and ep >= a.limit:
            break
        T = len(d["frame_index"])
        assert d["frame_index"] == list(range(T)), f"episode {ep}: frames out of order"
        name = f"ep_{ep:06d}"
        st = np.asarray(d["observation.state"], np.float32)
        ac = np.asarray(d["action"], np.float32)
        ti = int(d["task_index"][0])
        states.append(st)
        actions.append(ac)
        eps.append({"episode": ep, "frames": T, "task_index": ti, "task": tasks[ti]})
        if os.path.exists(f"{a.out}/fut/{name}.npy"):
            obs = np.load(f"{a.out}/obs/{name}.npy", mmap_mode="r")
            fut = np.load(f"{a.out}/fut/{name}.npy", mmap_mode="r")
        else:
            obs = np.zeros((T, 2, 80, E.FEAT_DIM), np.float16)
            fut = np.zeros((T, 2, 20, E.FEAT_DIM), np.float16)
            for c, cam in enumerate(CAMS):
                frames = list(pool.map(lambda s: E.prep_frame(Image.open(io.BytesIO(s["bytes"]))), d[cam]))
                frames = torch.stack(frames)
                prev = torch.cat([frames[:1], frames[:-1]])
                for i in range(0, T, a.batch):
                    o, f = E.encode_clips(enc, prev[i: i + a.batch], frames[i: i + a.batch])
                    obs[i: i + a.batch, c] = o.cpu().numpy().astype(np.float16)
                    fut[i: i + a.batch, c] = f.cpu().numpy().astype(np.float16)
            np.save(f"{a.out}/obs/{name}.npy", obs)
            np.save(f"{a.out}/fut/{name}.npy", fut)
            np.savez(f"{a.out}/low/{name}.npz", state=st, action=ac, task_index=ti)
        for k, arr in (("obs", obs), ("fut", fut)):
            x = np.asarray(arr, np.float64)
            sums[k] += x.sum(axis=(0, 2))
            sqs[k] += (x ** 2).sum(axis=(0, 2))
            counts[k] += x.shape[0] * x.shape[2]
        n_frames += T
        if ep % 20 == 0:
            el = time.time() - t0
            print(f"ep {ep}: {T} frames, total {n_frames} frames, {n_frames / max(el, 1e-6):.1f} frames/s", flush=True)
    st_all, ac_all = np.concatenate(states), np.concatenate(actions)
    stats = {f"{k}_mean": (sums[k] / counts[k]).astype(np.float32) for k in sums}
    stats.update({f"{k}_std": np.sqrt(np.maximum(sqs[k] / counts[k] - (sums[k] / counts[k]) ** 2, 1e-8)).astype(np.float32)
                  for k in sums})
    for k, arr in (("state", st_all), ("action", ac_all)):
        stats[f"{k}_p01"] = np.percentile(arr, 1, axis=0).astype(np.float32)
        stats[f"{k}_p99"] = np.percentile(arr, 99, axis=0).astype(np.float32)
    np.savez(f"{a.out}/stats.npz", **stats)
    json.dump({"root": os.path.abspath(a.root), "fps": info["fps"], "episodes": eps, "frames": n_frames,
               "img_wh": E.IMG_WH, "grid": E.GRID, "obs_tokens": 80, "fut_tokens": 20, "cams": CAMS,
               "encoder": os.path.basename(E.VJEPA_CKPT), "text_encoder": "flan-t5-large", "text_len": E.TEXT_LEN,
               "clip": "frames [t-1, t] (t=0 repeats frame 0)"}, open(f"{a.out}/meta.json", "w"), indent=1)
    print(f"done: {len(eps)} episodes, {n_frames} frames in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
