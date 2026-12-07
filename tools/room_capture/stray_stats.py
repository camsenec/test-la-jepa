"""Capture-quality numbers for one or more Stray Scanner exports, side by side.

    ~/dev/isaacsim/env_isaacsim/bin/python tools/room_capture/stray_stats.py data/stray/<id> [data/stray/<id2> ...]

Run tools/room_capture/stray_to_polycam.py first: it extracts rgb/ (edit-list safe) and caches blur.npy.
Pose consistency = LiDAR depth of frame i (high confidence) reprojected into frame j with the ARKit poses and
compared with frame j's depth (median |dz|). "revisit" pairs are >= 200 frames apart but look at the same place.
"""

import csv
import json
import os
import sys

import cv2
import numpy as np
from scipy.spatial.transform import Rotation


def stats(src):
    with open(f"{src}/odometry.csv") as f:
        rows = list(csv.reader(f, skipinitialspace=True))
    A = np.array([[float(x) for x in r[:13]] for r in rows[1:]])
    N = len(A)
    t, pos, rot = A[:, 0], A[:, 2:5], Rotation.from_quat(A[:, 5:9])
    dt = np.diff(t)
    step = np.linalg.norm(np.diff(pos, axis=0), axis=1)
    dang = np.degrees((rot[:-1].inv() * rot[1:]).magnitude())
    w = np.r_[0, dang / dt]
    blur = np.load(f"{src}/blur.npy")
    gaps = np.round(dt * 60).astype(int)

    def T(i):
        M = np.eye(4)
        M[:3, :3] = rot[i].as_matrix()
        M[:3, 3] = pos[i]
        return M

    cache = {}

    def load(i):
        if i not in cache:
            cache[i] = (cv2.imread(f"{src}/depth/{i:06d}.png", -1).astype(np.float32) / 1000,
                        cv2.imread(f"{src}/confidence/{i:06d}.png", -1))
        return cache[i]

    def err(i, j):
        (di, ci), (dj, cj) = load(i), load(j)
        h, wd = di.shape
        s = wd / 1920.0
        fi, fj = A[i, 9:13] * s, A[j, 9:13] * s
        v, u = np.nonzero((ci == 2) & (di > 0.2))
        z = di[v, u]
        pc = np.stack([(u + 0.5 - fi[2]) / fi[0] * z, (v + 0.5 - fi[3]) / fi[1] * z, z, np.ones_like(z)])
        pj = np.linalg.inv(T(j)) @ T(i) @ pc
        zj = pj[2]
        ok = zj > 0.1
        zs = np.where(ok, zj, 1)
        uj, vj = fj[0] * pj[0] / zs + fj[2], fj[1] * pj[1] / zs + fj[3]
        ok &= (uj >= 0) & (uj < wd) & (vj >= 0) & (vj < h)
        if ok.sum() < 500:
            return None
        ui, vi = uj[ok].astype(int), vj[ok].astype(int)
        good = cj[vi, ui] == 2
        if good.sum() < 100:
            return None
        return float(np.median(np.abs(dj[vi, ui][good] - zj[ok][good])) * 1000)

    stride = max(1, N // 60)
    cons = {}
    for k in (10, 60, 300):
        e = [x for i in range(0, N - k, stride) if (x := err(i, i + k)) is not None]
        cons[f"gap{k}_mm"] = round(float(np.median(e)), 1) if e else None
    fw = np.array([T(i)[:3, 2] for i in range(N)])
    sub = range(0, N, max(1, N // 140))
    pairs = [(i, j) for i in sub for j in sub if j >= i + 200
             and np.linalg.norm(pos[i] - pos[j]) < 0.25 and fw[i] @ fw[j] > 0.9]
    rv = [x for i, j in pairs if (x := err(i, j)) is not None]
    conf = np.zeros(3)
    for i in range(0, N, stride):
        conf += np.bincount(load(i)[1].ravel(), minlength=3)[:3]
    meta = json.load(open(f"{src}_pc/stray_meta.json")) if os.path.exists(f"{src}_pc/stray_meta.json") else {}
    bins = {}
    for lo, hi in ((0, 15), (15, 30), (30, 60), (60, 999)):
        m = (w >= lo) & (w < hi)
        bins[f"{lo}-{hi}"] = (round(float(m.mean()), 2), round(float(np.median(blur[m])), 0) if m.any() else None)
    return {
        "frames": N, "duration_s": round(float(t[-1] - t[0]), 1), "mean_fps": round((N - 1) / float(t[-1] - t[0]), 1),
        "frame_gap_share_1/2/3+": [round(float((gaps == 1).mean()), 2), round(float((gaps == 2).mean()), 2),
                                   round(float((gaps >= 3).mean()), 3)],
        "path_m": round(float(step.sum()), 2), "extent_m": (pos.max(0) - pos.min(0)).round(2).tolist(),
        "speed_mps_median/p95": [round(float(np.median(step / dt)), 3), round(float(np.percentile(step / dt, 95)), 3)],
        "angvel_dps_median/p95": [round(float(np.median(w[1:])), 1), round(float(np.percentile(w[1:], 95)), 1)],
        "total_rotation_deg": round(float(dang.sum())),
        "blur_lapvar_p10/50/90": np.percentile(blur, [10, 50, 90]).round(1).tolist(),
        "blurry_frac(<30)": round(float((blur < 30).mean()), 3),
        "angvel_bin: (share, median lapvar)": bins,
        "fx_range": [round(float(A[:, 9].min()), 1), round(float(A[:, 9].max()), 1)],
        "depth_conf_low/mid/high": (conf / conf.sum()).round(3).tolist(),
        "depth_consistency": {**cons, "revisit_pairs": len(rv),
                              "revisit_median_mm": round(float(np.median(rv)), 1) if rv else None,
                              "revisit_p90_mm": round(float(np.percentile(rv, 90)), 1) if rv else None},
        "keyframes": meta.get("keyframes"), "keyframe_blur_p10/50/90": meta.get("blur_keyframes_pct10_50_90"),
    }


res = {os.path.basename(p.rstrip("/")): stats(p.rstrip("/")) for p in sys.argv[1:]}
keys = list(next(iter(res.values())).keys())
for k in keys:
    print(f"{k:36s}" + "".join(f"  {json.dumps(r[k]):>40s}" for r in res.values()))
