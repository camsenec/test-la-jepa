"""Serve a trained LeRobot policy (e.g. SmolVLA) to scripts/policy_eval.py running in the Isaac venv.

Runs in .venv-smolvla (lerobot 0.7.0). Protocol: r2s2r/policy_client.py (length-prefixed np.savez, no pickle),
on 127.0.0.1 only.

  .venv-smolvla/bin/python tools/policy_server.py --ckpt runs/p4/smolvla_x/checkpoints/last/pretrained_model

Each "act" request carries both camera images at camera resolution (uint8 HxWx3), the state float32[7] and the
task. Images are resized exactly as tools/p3_lerobot.py stored them in the dataset (PIL bilinear to the policy's
input size), scaled to [0, 1] CHW, and passed through the checkpoint's own pre/post-processors (normalization,
tokenizer). ``select_action`` keeps the action-chunk queue: inference runs every ``n_action_steps`` calls.
"""

import argparse
import os
import socket
import sys
import time

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from r2s2r.policy_client import recv_msg, send_msg  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True, help="pretrained_model directory of a lerobot-train checkpoint")
ap.add_argument("--port", type=int, default=8765)
ap.add_argument("--n_action_steps", type=int, default=None, help="override how many chunk actions run open loop")
ap.add_argument("--device", default="cuda")
ap.add_argument("--image_size", type=int, nargs=2, default=None,
                help="W H fed to the policy (default: the training dataset's, from train_config.json)")
a = ap.parse_args()

from lerobot.configs.policies import PreTrainedConfig  # noqa: E402
from lerobot.policies.factory import get_policy_class, make_pre_post_processors  # noqa: E402

cfg = PreTrainedConfig.from_pretrained(a.ckpt)
cfg.pretrained_path = a.ckpt
cfg.device = a.device
if a.n_action_steps:
    cfg.n_action_steps = a.n_action_steps
policy = get_policy_class(cfg.type).from_pretrained(a.ckpt, config=cfg)
policy.to(a.device).eval()
pre, post = make_pre_post_processors(cfg, pretrained_path=a.ckpt,
                                     preprocessor_overrides={"device_processor": {"device": a.device}})
# Requests use the dataset's keys; the checkpoint's preprocessor applies the training rename_map (e.g. fixed ->
# camera1 for smolvla_base). The image size is the dataset's (the policy config may keep the base model's shapes).
img_keys = {"fixed": "observation.images.fixed", "wrist": "observation.images.wrist"}
if a.image_size:
    wh = tuple(a.image_size)
else:
    import json

    train_cfg = json.load(open(os.path.join(a.ckpt, "train_config.json")))
    schema = json.load(open(os.path.join(train_cfg["dataset"]["root"], "meta", "r2s2r_schema.json")))
    wh = tuple(schema["images"]["size_wh"])
size = {k: wh for k in img_keys}  # (W, H)
info = {"type": cfg.type, "ckpt": os.path.abspath(a.ckpt), "chunk_size": getattr(cfg, "chunk_size", None),
        "n_action_steps": getattr(cfg, "n_action_steps", None), "image_wh": list(size["fixed"]),
        "params_m": round(sum(p.numel() for p in policy.parameters()) / 1e6, 1)}
print("loaded", info, f"cuda mem {torch.cuda.memory_allocated() / 2**30:.2f} GiB", flush=True)


def to_tensor(img: np.ndarray, wh) -> torch.Tensor:
    im = Image.fromarray(img)
    if im.size != wh:
        im = im.resize(wh, Image.BILINEAR)
    return torch.from_numpy(np.asarray(im)).permute(2, 0, 1).float().div(255.0)[None]


srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
srv.bind(("127.0.0.1", a.port))
srv.listen(1)
print(f"listening on 127.0.0.1:{a.port}", flush=True)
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
                policy.reset()
                send_msg(conn, ok=1)
            elif cmd == "act":
                t0 = time.perf_counter()
                batch = {img_keys[k]: to_tensor(m[k], size[k]) for k in img_keys}
                batch["observation.state"] = torch.from_numpy(m["state"]).float()[None]
                batch["task"] = [str(m["task"])]
                with torch.inference_mode():
                    act = post(policy.select_action(pre(batch)))
                send_msg(conn, action=act[0].float().cpu().numpy(), ms=(time.perf_counter() - t0) * 1e3)
            elif cmd == "bye":
                break
    except ConnectionError:
        pass
    finally:
        conn.close()
        print("client disconnected", flush=True)
