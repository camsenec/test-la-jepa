"""P3: raw episodes (scripts/record_cube_demos.py) -> LeRobotDataset, plus the dataset checks for gate G3.

Runs with either LeRobot, and writes that version's format:
- .venv-lerobot: lerobot @ 0cf8648 (codebase v2.1) with datasets/hub/pyarrow pinned to openpi's uv.lock, so
  openpi (pi0.5) loads the result as is.
- .venv-smolvla: lerobot 0.7.0 (codebase v3.0) for SmolVLA training with lerobot-train.

  P=.venv-lerobot/bin/python
  $P tools/lerobot_dataset.py convert --raw runs/p3/plain_s0 [runs/p3/room_s0 ...] --root runs/p3/lerobot_s0
  $P tools/lerobot_dataset.py check   --root runs/p3/lerobot_s0       # G3 (a): format, timing, units, chunks, raw match
  $P tools/lerobot_dataset.py export  --root runs/p3/lerobot_s0 --out runs/p3/lerobot_s0_replay
      # actions/state read back through LeRobotDataset -> npz for the Isaac replay (scripts/replay_demos.py, G3 (b))

Dataset contract (PDF Step 8): observation.images.{fixed,wrist} uint8 HxWx3, observation.state float32[7]
(joint1..6 [rad] + gripper width [m]), action float32[7] (absolute joint targets [rad] + gripper width target [m]),
task (string). Ground truth stays out of the frames; meta/r2s2r_episodes.jsonl maps each episode to its raw
recording, background and placement, and meta/r2s2r_schema.json states joint order, units and cameras.
"""

import argparse
import json
import os
import shutil
import sys

import numpy as np
from PIL import Image

REPO_ID = "r2s2r/piper_pickplace"


def lerobot_dataset_cls():
    try:  # lerobot >= 0.4 (codebase v3.0)
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
    except ImportError:  # openpi's pin (codebase v2.1)
        from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
    return LeRobotDataset


def resized(path, size, box=None):
    """The image as stored in the dataset: RGB, cropped to box (u0, v0, u1, v1 in camera pixels) if given, then
    resized with PIL bilinear if the size differs. tools/serve_lerobot_policy.py applies the same operations."""
    im = Image.open(path).convert("RGB")
    if box is not None:
        im = im.crop(tuple(box))
    return np.asarray(im if im.size == tuple(size) else im.resize(tuple(size), Image.BILINEAR))


CROP_KEY = "observation.images.fixed_crop"


_RAW_META = {}


def raw_meta(raw_dir):
    """meta.json of a raw recording directory (cached)."""
    if raw_dir not in _RAW_META:
        _RAW_META[raw_dir] = json.load(open(f"{raw_dir}/meta.json"))
    return _RAW_META[raw_dir]


def raw_episodes(raw_dir):
    """meta, placements/layouts by index, episodes (P3 recordings: placements.json; scripts/record_multi_object_demos.py:
    layouts.json, with a per-episode task and a start_frame that trims the deliberate error of recovery demos)."""
    meta = json.load(open(f"{raw_dir}/meta.json"))
    if os.path.exists(f"{raw_dir}/placements.json"):
        pls = {p["index"]: p for p in json.load(open(f"{raw_dir}/placements.json"))["placements"]}
    else:
        pls = {p["index"]: p for p in json.load(open(f"{raw_dir}/layouts.json"))["layouts"]}
    eps = [json.loads(line) for line in open(f"{raw_dir}/episodes.jsonl")]
    last = {}
    for e in eps:  # a re-recorded index replaces the earlier line
        last[e["index"]] = e
    return meta, pls, [last[k] for k in sorted(last)]


def features(meta, size, crop=None):
    W, H = size
    names = meta["state"]["names"]
    img = {"dtype": "image", "shape": (H, W, 3), "names": ["height", "width", "channel"]}
    f = {
        "observation.images.fixed": dict(img),
        "observation.images.wrist": dict(img),
        "observation.state": {"dtype": "float32", "shape": (7,), "names": names},
        "action": {"dtype": "float32", "shape": (7,), "names": names},
    }
    if crop:
        f[CROP_KEY] = dict(img, shape=(crop["size_wh"][1], crop["size_wh"][0], 3))
    return f


def image_sources(schema):
    """dataset image key -> (raw camera, crop box or None, stored size W H)."""
    src = {k: (k.rsplit(".", 1)[1], None, tuple(schema["images"]["size_wh"]))
           for k in ("observation.images.fixed", "observation.images.wrist")}
    for k, c in schema["images"].get("crops", {}).items():
        src[k] = (c["source"], tuple(c["box"]), tuple(c["size_wh"]))
    return src


def cmd_convert(a):
    LeRobotDataset = lerobot_dataset_cls()

    append = a.append and os.path.exists(a.root)
    if os.path.exists(a.root) and not append:
        if not a.overwrite:
            sys.exit(f"{a.root} exists (use --overwrite or --append)")
        shutil.rmtree(a.root)
    metas = [raw_episodes(d) for d in a.raw]
    m0 = metas[0][0]
    for m, _, _ in metas[1:]:
        for k in ("fps", "state", "action", "task"):
            assert m[k] == m0[k], f"raw recordings differ in {k}"
    size = tuple(a.size) if a.size else (m0["cameras"]["fixed"]["width"], m0["cameras"]["fixed"]["height"])
    crop = None
    if a.crop_fixed:  # an extra image: a workspace crop of the fixed camera (objects ~1.7x larger)
        u0, v0, u1, v1 = a.crop_fixed
        cw = m0["cameras"]["fixed"]["width"]
        ch = m0["cameras"]["fixed"]["height"]
        assert 0 <= u0 < u1 <= cw and 0 <= v0 < v1 <= ch, "crop box outside the fixed camera image"
        crop = {"source": "fixed", "box": [u0, v0, u1, v1],
                "size_wh": list(a.crop_size) if a.crop_size else [u1 - u0, v1 - v0]}
    if append:  # add episodes to an existing dataset (v3.0 only: LeRobotDataset.resume)
        schema = json.load(open(f"{a.root}/meta/r2s2r_schema.json"))
        assert schema["fps"] == m0["fps"] and schema["task"] == m0["task"], "appended recording differs"
        size = tuple(schema["images"]["size_wh"])
        want = crop
        crop = schema["images"].get("crops", {}).get(CROP_KEY)  # appended episodes follow the dataset's crop
        assert want is None or want == crop, "--crop_fixed differs from the dataset's crop"
        ds = LeRobotDataset.resume(REPO_ID, root=a.root, image_writer_threads=8)
        side = [json.loads(x) for x in open(f"{a.root}/meta/r2s2r_episodes.jsonl")]
        assert ds.meta.total_episodes == len(side), "dataset and r2s2r_episodes.jsonl disagree"
    else:
        ds = LeRobotDataset.create(repo_id=REPO_ID, fps=m0["fps"], root=a.root, robot_type=m0["robot_type"],
                                   features=features(m0, size, crop), use_videos=False, image_writer_threads=8)
        side = []
    for raw_dir, (meta, pls, eps) in zip(a.raw, metas):
        for e in eps:
            if not e["success"] and not a.keep_failed:
                print(f"skip {raw_dir}/{e['dir']} ({e['reason']})")
                continue
            d = np.load(f"{raw_dir}/{e['dir']}/data.npz")
            n_raw = len(d["state"])
            s0 = int(e.get("start_frame", 0))  # recovery demos: from the frame after the expert noticed the miss
            n = n_raw - s0
            task = e.get("task", meta["task"])
            # Head copies: episodes that start with a choice between objects (distractors present, not a recovery
            # segment) are followed by --head_copies extra episodes holding only their first --head_frames frames,
            # so the frames where the policy must pick the named object weigh more in training.
            heads = a.head_copies if (s0 == 0 and e.get("distractors")) else 0
            main_index = len(side)
            for copy in range(1 + heads):
                t1 = n_raw if copy == 0 else min(n_raw, a.head_frames)
                for t in range(s0, t1):
                    fr = {"observation.state": d["state"][t].astype(np.float32),
                          "action": d["action"][t].astype(np.float32), "task": task}
                    for cam in ("fixed", "wrist"):
                        fr[f"observation.images.{cam}"] = resized(f"{raw_dir}/{e['dir']}/{cam}/{t:06d}.png", size)
                    if crop:
                        fr[CROP_KEY] = resized(f"{raw_dir}/{e['dir']}/fixed/{t:06d}.png", crop["size_wh"], crop["box"])
                    ds.add_frame(fr)
                ds.save_episode()
                side.append({"episode_index": len(side), "raw": os.path.relpath(f"{raw_dir}/{e['dir']}", a.root),
                             "placement_index": e["index"], "placement": pls[e["index"]],
                             "background": meta["background"], "success": e["success"], "reason": e["reason"],
                             "frames": t1 - s0, "start_frame": s0, "raw_frames": n_raw, "task": task,
                             "git": meta["git"], **({"head_copy_of": main_index} if copy else {})})
                print(f"episode {len(side) - 1}: {raw_dir}/{e['dir']} ({meta['background']}, {t1 - s0} frames"
                      f"{', head copy' if copy else ''})", flush=True)
    if hasattr(ds, "finalize"):  # v3.0: flushes the image writer and closes the parquet writers
        ds.finalize()
    else:
        ds.stop_image_writer()
    with open(f"{a.root}/meta/r2s2r_episodes.jsonl", "w") as f:
        for s in side:
            f.write(json.dumps(s) + "\n")
    schema = {"fps": m0["fps"], "task": m0["task"], "robot_type": m0["robot_type"],
              "observation.state": m0["state"], "action": m0["action"],
              "images": {"keys": ["observation.images.fixed", "observation.images.wrist"] + ([CROP_KEY] if crop else []),
                         "size_wh": list(size), "cameras": m0["cameras"],
                         **({"crops": {CROP_KEY: crop}} if crop else {})},
              "frame_semantics": m0["frame_semantics"],
              "not_in_frames": "ground-truth object/TCP poses, success and collisions (raw data.npz and r2s2r_episodes.jsonl)"}
    json.dump(schema, open(f"{a.root}/meta/r2s2r_schema.json", "w"), indent=1)
    print(f"wrote {len(side)} episodes to {a.root}")


def load(root, **kw):
    return lerobot_dataset_cls()(REPO_ID, root=root, **kw)


def cmd_check(a):
    """G3 (a): the dataset loads with openpi's lerobot, and frames, timing, units and chunks are consistent."""
    import torch

    ds = load(a.root)
    schema = json.load(open(f"{a.root}/meta/r2s2r_schema.json"))
    side = [json.loads(x) for x in open(f"{a.root}/meta/r2s2r_episodes.jsonl")]
    fps = ds.fps
    res = {"episodes": ds.num_episodes, "frames": ds.num_frames, "fps": fps, "codebase": ds.meta.info["codebase_version"],
           "features": {k: v["dtype"] + str(tuple(v["shape"])) for k, v in ds.features.items()}}
    hf = ds.hf_dataset.with_format(None)
    cols = {k: np.asarray(hf[k]) for k in ("episode_index", "frame_index", "timestamp", "index")}
    state = np.stack(hf["observation.state"]).astype(np.float64)
    action = np.stack(hf["action"]).astype(np.float64)
    errors = []
    # 1) timing: per episode frame_index 0..n-1, timestamp = frame_index / fps, global index contiguous
    lags, corr = [], []
    lim = schema["action"]["joint_limits"]
    lo = np.array([lim[j][0] for j in schema["action"]["names"][:6]] + [0.0])
    hi = np.array([lim[j][1] for j in schema["action"]["names"][:6]] + [schema["action"]["gripper_width_max"]])
    if not np.array_equal(cols["index"], np.arange(len(cols["index"]))):
        errors.append("global index not contiguous")
    for ep in range(ds.num_episodes):
        m = cols["episode_index"] == ep
        fi, ts = cols["frame_index"][m], cols["timestamp"][m]
        if not np.array_equal(fi, np.arange(m.sum())):
            errors.append(f"ep {ep}: frame_index not 0..n-1")
        if np.abs(ts - fi / fps).max() > 1e-4:
            errors.append(f"ep {ep}: timestamp != frame_index/fps (max {np.abs(ts - fi / fps).max():.2e})")
        if m.sum() != side[ep]["frames"]:
            errors.append(f"ep {ep}: {m.sum()} frames, raw had {side[ep]['frames']}")
        s, act = state[m], action[m]
        # 2) units / ranges: actions inside the joint limits and gripper range, state near them (rad, m)
        if (act < lo - 1e-5).any() or (act > hi + 1e-5).any():
            errors.append(f"ep {ep}: action outside limits")
        # measured state: a few mm of finger overshoot past the 70 mm opening is physics, not a unit error
        if (s[:, :6] < lo[:6] - 0.05).any() or (s[:, :6] > hi[:6] + 0.05).any() or (s[:, 6] < -1e-3).any() or (s[:, 6] > 0.075).any():
            errors.append(f"ep {ep}: state outside limits")
        # 3) state follows action (catches joint order, sign and unit mismatches): per joint, the lag k with the best
        # correlation of state[t+k] with action[t], skipping the first `skip` frames where the arm reorients at its
        # velocity limit and lags far behind the target. Joints that barely move (std < 0.01) are not judged.
        # With the expert's 1.5 rad/s target rate limit that initial move lasts up to 17 frames (bulk P3 data: median
        # 15); judging its tail made joint4's std ratio exceed 1.4 in 53 of 300 layouts, hence the default of 20.
        # Frames after the expert reports DONE are not judged: the recorder keeps stepping for the success check, and
        # in the varied-scene data the expert's wrist yaw then turns back from the carry yaw at the rate limit. In
        # episodes where joint6 barely moves during the task those last ~4 frames dominated its std (ratio 0.46 in
        # 1146 of 1155 episodes) although the state tracks the command (corr 0.99).
        sk, end = a.skip, len(act)
        raw_dir = os.path.join(a.root, side[ep]["raw"])
        es_names = raw_meta(os.path.dirname(raw_dir)).get("expert_states", [])
        if "done" in es_names:
            es = np.load(f"{raw_dir}/data.npz")["expert_state"][int(side[ep].get("start_frame", 0)):][: len(act)]
            hit = np.flatnonzero(es == es_names.index("done"))
            end = int(hit[0]) if len(hit) else end
        for j in range(7):
            sa, ss = act[sk:end, j], s[sk:end, j]
            if len(sa) < 10 or sa.std() < 0.01 * (1 if j < 6 else 0.1):
                continue
            ck = [(np.corrcoef(ss[k:], sa[: len(sa) - k])[0, 1], k) for k in range(0, 8)]
            c, k = max(ck)
            ratio = ss[k:].std() / sa[: len(sa) - k].std()  # at the best lag, so a late command step is not counted
            lags.append((j, k))
            corr.append((j, c, ratio))
            # The finger opening stops at the object's width and drops when an object slips out while the command
            # stays closed (varied data: one cylinder slipped during the lowering, corr 0.93), so the gripper gets a
            # looser bound; a sign or channel mix-up still gives a far lower or negative correlation.
            if c < (0.95 if j < 6 else 0.9) or (j < 6 and not 0.7 < ratio < 1.4):
                errors.append(f"ep {ep} joint {j + 1}: state vs action corr {c:.3f}, std ratio {ratio:.2f}")
    res["state_follows_action"] = {
        "skip_frames": sk,
        "best_lag_steps": {f"j{j + 1}": sorted({k for jj, k in lags if jj == j}) for j in range(7)},
        "min_corr": {f"j{j + 1}": round(min([c for jj, c, _ in corr if jj == j] or [float("nan")]), 4) for j in range(7)},
    }
    res["action_range"] = {"min": np.round(action.min(0), 3).tolist(), "max": np.round(action.max(0), 3).tolist()}
    # 4) frames through __getitem__ (what a trainer sees) match the raw recording bit for bit
    rng = np.random.default_rng(0)
    probe = sorted(set([0, ds.num_frames - 1] + rng.integers(0, ds.num_frames, 6).tolist()))
    for g in probe:
        it = ds[g]
        ep, t = int(it["episode_index"]), int(it["frame_index"])
        t += int(side[ep].get("start_frame", 0))
        raw = os.path.join(a.root, side[ep]["raw"])
        d = np.load(f"{raw}/data.npz")
        if not np.array_equal(it["observation.state"].numpy(), d["state"][t]) or not np.array_equal(it["action"].numpy(), d["action"][t]):
            errors.append(f"frame {g}: state/action differ from raw")
        for key, (cam, box, wh) in image_sources(schema).items():
            img = it[key]
            if tuple(img.shape) != (3, wh[1], wh[0]) or img.dtype != torch.float32:
                errors.append(f"frame {g}: {key} image {tuple(img.shape)} {img.dtype}")
            got = (img.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
            ref = resized(f"{raw}/{cam}/{t:06d}.png", wh, box)
            if got.shape != ref.shape or not np.array_equal(got, ref):
                errors.append(f"frame {g}: {key} image differs from raw (max {np.abs(got.astype(int) - ref).max()})")
    res["raw_match_frames"] = probe
    # 5) action chunks as a policy loader requests them (delta_timestamps), across an episode end
    H = a.horizon
    dsc = load(a.root, delta_timestamps={"action": [i / fps for i in range(H)]})
    m0 = cols["episode_index"] == 0
    last = int(cols["index"][m0][-1])
    it = dsc[last - 2]
    pad = it["action_is_pad"].numpy()
    want = np.array([False] * 3 + [True] * (H - 3))
    if not np.array_equal(pad, want):
        errors.append(f"chunk padding at episode end: {pad.astype(int).tolist()}")
    if not np.allclose(it["action"][:3].numpy(), action[last - 2: last + 1]):
        errors.append("chunk values differ")
    res["chunk_check"] = {"horizon": H, "pad_at_end": pad.astype(int).tolist()}
    res["errors"] = errors
    res["ok"] = not errors
    print("G3A", json.dumps(res), flush=True)
    json.dump(res, open(f"{a.root}/meta/r2s2r_check.json", "w"), indent=1)


def cmd_export(a):
    """Actions and states as LeRobotDataset returns them, per episode, for the Isaac replay."""
    ds = load(a.root)
    side = [json.loads(x) for x in open(f"{a.root}/meta/r2s2r_episodes.jsonl")]
    os.makedirs(a.out, exist_ok=True)
    hf = ds.hf_dataset.with_format(None)
    epi = np.asarray(hf["episode_index"])
    state = np.stack(hf["observation.state"]).astype(np.float32)
    action = np.stack(hf["action"]).astype(np.float32)
    for s in side:
        m = epi == s["episode_index"]
        np.savez(f"{a.out}/episode_{s['episode_index']:06d}.npz", state=state[m], action=action[m])
    json.dump({"root": os.path.abspath(a.root), "fps": ds.fps, "episodes": side}, open(f"{a.out}/episodes.json", "w"), indent=1)
    print(f"exported {len(side)} episodes to {a.out}")


ap = argparse.ArgumentParser()
sub = ap.add_subparsers(dest="cmd", required=True)
c = sub.add_parser("convert")
c.add_argument("--raw", nargs="+", required=True)
c.add_argument("--root", required=True)
c.add_argument("--size", type=int, nargs=2, default=None, help="W H (default: camera resolution)")
c.add_argument("--keep_failed", action="store_true")
c.add_argument("--overwrite", action="store_true")
c.add_argument("--append", action="store_true", help="append to an existing --root (LeRobot v3.0)")
c.add_argument("--crop_fixed", type=int, nargs=4, default=None, metavar=("U0", "V0", "U1", "V1"),
               help="also store a crop of the fixed camera (camera pixels) as observation.images.fixed_crop")
c.add_argument("--crop_size", type=int, nargs=2, default=None, help="W H of the crop image (default: box size)")
c.add_argument("--head_copies", type=int, default=0,
               help="extra copies of the first --head_frames frames of each episode with distractors")
c.add_argument("--head_frames", type=int, default=45)
c = sub.add_parser("check")
c.add_argument("--root", required=True)
c.add_argument("--horizon", type=int, default=10, help="action chunk length to test")
c.add_argument("--skip", type=int, default=20, help="frames skipped in the state-follows-action check")
c = sub.add_parser("export")
c.add_argument("--root", required=True)
c.add_argument("--out", required=True)
a = ap.parse_args()
{"convert": cmd_convert, "check": cmd_check, "export": cmd_export}[a.cmd](a)
