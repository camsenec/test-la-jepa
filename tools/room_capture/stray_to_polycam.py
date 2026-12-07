"""Convert a Stray Scanner export into the Polycam raw-data layout, so polycam_fuse.py and
polycam_photo_mvs.py run on it unchanged.

    ~/dev/isaacsim/env_isaacsim/bin/python tools/room_capture/stray_to_polycam.py data/stray/<id> [--out data/stray/<id>_pc]

Stray Scanner layout (checked on an iPhone 16 Pro export, 2026-11-27):
    rgb.mp4          HEVC 1920x1440, variable frame rate (ARKit timestamps rounded to 1/60 s)
    odometry.csv     timestamp, frame, x, y, z, qx, qy, qz, qw, fx, fy, cx, cy, ...  (one row per frame)
                     pose = camera-to-world, ARKit world (+Y up), OpenCV camera (+X right, +Y down, +Z forward).
                     Verified by cross-frame depth reprojection: 2-4 mm with the OpenCV axes, 25-75 mm with OpenGL.
                     fx..cy are per frame (autofocus changes fx by ~2.5 %); camera_matrix.csv is only the last frame.
    depth/NNNNNN.png uint16 mm, 256x192.  confidence/NNNNNN.png uint8 0/1/2.

Gotcha: the first frame of rgb.mp4 has pts = -1/60 s and an MP4 edit list hides it, so ffmpeg / OpenCV / PyAV
decode only N-1 frames and every image is paired with the NEXT pose (off by one frame = ~0.5 deg, ~10 px here).
Frames are therefore extracted with `-ignore_editlist 1`, and the count is checked against odometry.csv.

Output (Polycam names, but the poses are raw ARKit, NOT bundle-adjusted like Polycam's corrected_cameras):
    keyframes/corrected_images/NNNNNN.jpg   full-res frame
    keyframes/corrected_cameras/NNNNNN.json fx fy cx cy width height t_ij (camera-to-world, OpenGL axes like Polycam)
                                            blur_score (variance of Laplacian at 960x720, higher = sharper), timestamp
    keyframes/depth/NNNNNN.png              copied
    keyframes/confidence/NNNNNN.png         0/1/2 mapped to Polycam's 0/127/255
    stray_meta.json                         source, selection settings, per-frame stats
Keyframes: a new one starts after --trans metres or --rot degrees of motion; within each segment the sharpest frame
is kept, and segments whose best frame is below --min_blur are dropped. --all keeps every frame.
"""

import argparse
import csv
import json
import os
import shutil
import subprocess

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

p = argparse.ArgumentParser()
p.add_argument("stray")
p.add_argument("--out", default=None)
p.add_argument("--trans", type=float, default=0.05, help="metres of motion per keyframe")
p.add_argument("--rot", type=float, default=5.0, help="degrees of rotation per keyframe")
p.add_argument("--min_blur", type=float, default=30.0, help="drop segments whose sharpest frame is below this")
p.add_argument("--all", action="store_true", help="export every frame (no keyframe selection)")
args = p.parse_args()

SRC = os.path.abspath(args.stray.rstrip("/"))
OUT = os.path.abspath(args.out or SRC + "_pc")
KF = f"{OUT}/keyframes"
CV2GL = np.diag([1.0, -1.0, -1.0, 1.0])  # its own inverse

# ---------------------------------------------------------------- odometry
with open(f"{SRC}/odometry.csv") as f:
    rows = list(csv.reader(f, skipinitialspace=True))
hdr = {h.strip(): i for i, h in enumerate(rows[0])}
rows = rows[1:]
N = len(rows)
num = lambda r, k: float(r[hdr[k]])
ts = np.array([num(r, "timestamp") for r in rows])
frame_ids = [int(r[hdr["frame"]]) for r in rows]
assert frame_ids == list(range(N)), "odometry frames are not 0..N-1"
pos = np.array([[num(r, k) for k in ("x", "y", "z")] for r in rows])
rot = Rotation.from_quat([[num(r, k) for k in ("qx", "qy", "qz", "qw")] for r in rows])
if "fx" in hdr:
    intr = np.array([[num(r, k) for k in ("fx", "fy", "cx", "cy")] for r in rows])
else:  # older Stray versions: one matrix for the whole recording
    Km = np.loadtxt(f"{SRC}/camera_matrix.csv", delimiter=",")
    intr = np.tile([Km[0, 0], Km[1, 1], Km[0, 2], Km[1, 2]], (N, 1))

# ---------------------------------------------------------------- frames (edit list ignored!)
RGB = f"{SRC}/rgb"
if not os.path.isdir(RGB) or len(os.listdir(RGB)) != N:
    try:
        import imageio_ffmpeg
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        ffmpeg = shutil.which("ffmpeg")
    shutil.rmtree(RGB, ignore_errors=True)
    os.makedirs(RGB)
    subprocess.run([ffmpeg, "-hide_banner", "-v", "error", "-ignore_editlist", "1", "-i", f"{SRC}/rgb.mp4",
                    "-fps_mode", "passthrough", "-q:v", "2", "-start_number", "0", f"{RGB}/%06d.jpg"], check=True)
n_img = len(os.listdir(RGB))
assert n_img == N, f"{n_img} video frames vs {N} odometry rows: image/pose pairing would be wrong"
H, W = cv2.imread(f"{RGB}/000000.jpg").shape[:2]
print(f"{N} frames {W}x{H}, {ts[-1] - ts[0]:.1f} s", flush=True)

blur_path = f"{SRC}/blur.npy"
if os.path.exists(blur_path) and len(np.load(blur_path)) == N:
    blur = np.load(blur_path)
else:
    blur = np.array([cv2.Laplacian(cv2.resize(cv2.imread(f"{RGB}/{i:06d}.jpg", 0), (960, 720),
                                              interpolation=cv2.INTER_AREA), cv2.CV_64F).var() for i in range(N)])
    np.save(blur_path, blur)

# ---------------------------------------------------------------- keyframe selection
if args.all:
    keep = list(range(N))
else:
    segs, start = [], 0
    for i in range(1, N):
        moved = np.linalg.norm(pos[i] - pos[start]) > args.trans
        turned = np.degrees((rot[start].inv() * rot[i]).magnitude()) > args.rot
        if moved or turned:
            segs.append((start, i))
            start = i
    segs.append((start, N))
    keep = [a + int(np.argmax(blur[a:b])) for a, b in segs]
    keep = [i for i in keep if blur[i] >= args.min_blur]
    print(f"{len(segs)} motion segments -> {len(keep)} keyframes (min_blur {args.min_blur})", flush=True)

# ---------------------------------------------------------------- write
for d in ("corrected_images", "corrected_cameras", "depth", "confidence"):
    shutil.rmtree(f"{KF}/{d}", ignore_errors=True)
    os.makedirs(f"{KF}/{d}")
conf_map = np.array([0, 127, 255], np.uint8)
for i in keep:
    n = f"{i:06d}"
    shutil.copy(f"{RGB}/{n}.jpg", f"{KF}/corrected_images/{n}.jpg")
    shutil.copy(f"{SRC}/depth/{n}.png", f"{KF}/depth/{n}.png")
    c = cv2.imread(f"{SRC}/confidence/{n}.png", cv2.IMREAD_UNCHANGED)
    cv2.imwrite(f"{KF}/confidence/{n}.png", conf_map[np.clip(c, 0, 2)])
    T = np.eye(4)
    T[:3, :3] = rot[i].as_matrix()
    T[:3, 3] = pos[i]
    T = T @ CV2GL  # Polycam stores OpenGL camera axes
    fx, fy, cx, cy = intr[i]
    cam = {"fx": fx, "fy": fy, "cx": cx, "cy": cy, "width": W, "height": H,
           "blur_score": float(blur[i]), "timestamp": float(ts[i]), "source": "stray_raw_arkit"}
    cam.update({f"t_{r}{k}": float(T[r, k]) for r in range(3) for k in range(4)})
    json.dump(cam, open(f"{KF}/corrected_cameras/{n}.json", "w"))

meta = {"source": SRC, "frames": N, "keyframes": len(keep), "size": [W, H], "duration_s": float(ts[-1] - ts[0]),
        "selection": {"all": args.all, "trans_m": args.trans, "rot_deg": args.rot, "min_blur": args.min_blur},
        "fx_range": [float(intr[:, 0].min()), float(intr[:, 0].max())],
        "blur_pct10_50_90": np.percentile(blur, [10, 50, 90]).round(1).tolist(),
        "blur_keyframes_pct10_50_90": np.percentile(blur[keep], [10, 50, 90]).round(1).tolist(),
        "note": "poses are raw ARKit (not bundle-adjusted); folder names follow Polycam for tool compatibility"}
json.dump(meta, open(f"{OUT}/stray_meta.json", "w"), indent=1)
print(json.dumps(meta, indent=1))
