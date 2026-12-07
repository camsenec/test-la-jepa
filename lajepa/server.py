"""Serve a trained La-JEPA-style policy to scripts/eval_multi_object_policy.py / eval_cube_policy.py (protocol: piper_pickplace/policy_client.py,
length-prefixed np.savez on 127.0.0.1, same as tools/serve_lerobot_policy.py).

Each "act" request carries both camera images (640x480), the state and the instruction. Every request's frames are
kept, so an inference sees the 2-frame clip [previous step, current step] per camera, exactly like training (the
first step of an episode repeats its frame). Images go through the dataset path (PIL bilinear to 320x240) and then
the encoder path (320x256), V-JEPA 2.1 features are normalised with the training statistics, actions are sampled with
10 Euler steps from the EMA weights, denormalised, and the first ``n_action_steps`` are executed before replanning.

  .venv-lajepa/bin/python -m lajepa.server --ckpt runs/varied/lajepa/<run>/checkpoints/last_ema.pt
"""

from __future__ import annotations

import argparse
import os
import socket
import sys
import time

import numpy as np
import torch
from PIL import Image

from . import encoders as E
from .model import LaJEPA, LaJEPAConfig
from .train import Norm

sys.path.insert(0, E.REPO)
from piper_pickplace.policy_client import recv_msg, send_msg  # noqa: E402

DATASET_WH = (320, 240)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--n_action_steps", type=int, default=10)
    ap.add_argument("--steps", type=int, default=10, help="Euler denoising steps")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    dev = "cuda"
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    cfg = LaJEPAConfig(**{k: tuple(v) if isinstance(v, list) else v for k, v in ck["cfg"].items()})
    model = LaJEPA(cfg)
    model.load_state_dict(ck["ema"])
    model = model.to(dev).eval()
    feats = E.resolve_feats(ck["feats"])
    norm = Norm(os.path.join(feats, "stats.npz"))
    t = np.load(os.path.join(feats, "text.npz"))
    text_cache = {str(s): (torch.from_numpy(e.astype(np.float32))[None].to(dev), torch.from_numpy(m)[None].to(dev))
                  for s, e, m in zip(t["tasks"], t["emb"], t["mask"])}
    enc = E.load_vjepa(dev)
    tok = tm = None
    gen = torch.Generator(device=dev).manual_seed(a.seed)

    def text(task):
        nonlocal tok, tm
        if task not in text_cache:  # instruction never seen in training: encode it now
            if tm is None:
                tok, tm = E.load_text_encoder(dev)
            e, m = E.encode_texts(tok, tm, [task])
            text_cache[task] = (torch.from_numpy(e.astype(np.float32)).to(dev), torch.from_numpy(m).to(dev))
        return text_cache[task]

    def frame(img):
        im = Image.fromarray(img)
        if im.size != DATASET_WH:
            im = im.resize(DATASET_WH, Image.BILINEAR)
        return E.prep_frame(im)

    info = {"type": "lajepa", "ckpt": os.path.abspath(a.ckpt), "step": int(ck.get("step", -1)),
            "chunk_size": cfg.horizon, "n_action_steps": a.n_action_steps, "euler_steps": a.steps,
            "params_m": round(model.num_params() / 1e6, 1)}
    print("loaded", info, f"cuda mem {torch.cuda.memory_allocated() / 2**30:.2f} GiB", flush=True)
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", a.port))
    srv.listen(1)
    print(f"listening on 127.0.0.1:{a.port}", flush=True)
    queue: list[np.ndarray] = []
    prev = None
    while True:
        conn, _ = srv.accept()
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        print("client connected", flush=True)
        try:
            while True:
                m = recv_msg(conn)
                cmd = str(m["cmd"])
                if cmd == "info":
                    send_msg(conn, **info)
                elif cmd == "reset":
                    queue.clear()
                    prev = None
                    send_msg(conn, ok=1)
                elif cmd == "act":
                    t0 = time.perf_counter()
                    cur = torch.stack([frame(m["fixed"]), frame(m["wrist"])])
                    p = cur if prev is None else prev
                    prev = cur
                    if not queue:
                        obs, _ = E.encode_clips(enc, p, cur)  # (2, 80, F)
                        obs = norm.feat(obs.cpu().numpy(), "obs")
                        st = norm.low(m["state"].astype(np.float32), "state").astype(np.float32)
                        te, tmask = text(str(m["task"]))
                        noise = torch.randn(1, cfg.horizon, cfg.act_dim, device=dev, generator=gen)
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            act = model.sample_actions(torch.from_numpy(obs)[None].to(dev), te, tmask,
                                                       torch.from_numpy(st)[None].to(dev), steps=a.steps, noise=noise)
                        act = norm.low_inv(act[0].float().cpu().numpy(), "action")
                        queue.extend(act[: a.n_action_steps])
                    send_msg(conn, action=queue.pop(0).astype(np.float32), ms=(time.perf_counter() - t0) * 1e3)
                elif cmd == "bye":
                    break
        except ConnectionError:
            pass
        finally:
            conn.close()
            print("client disconnected", flush=True)


if __name__ == "__main__":
    main()
