"""Build a 3DGRUT / 3DGS COLMAP dataset from a Polycam-layout capture that already went through
polycam_fuse.py (LiDAR mesh) and polycam_photo_mvs.py --steps features,match,known,tri (sparse_tri).

    ~/dev/isaacsim/env_isaacsim/bin/python tools/room_capture/make_gs_dataset.py data/stray/<id>_pc [--out data/stray/<id>_gs]

Output (<out>/):
    images/      symlinks to keyframes/corrected_images (full resolution)
    images_2/    half-resolution JPEGs (3DGRUT dataset.downsample_factor=2 reads images_2/)
    sparse/0/    cameras.txt, images.txt, points3D.txt  (world = ARKit world, metres, poses fixed = ARKit)

Cameras: one shared PINHOLE (median intrinsics) by default. 3DGRUT precomputes a full ray grid per COLMAP camera
(~22 MB per 960x720 camera, 197 cameras = ~4.4 GB of host RAM), and on the Stray capture a shared intrinsic
gave the same triangulation error as per-frame ones (1.354 vs 1.354 px). --per_image keeps one camera per image.
Points: the SfM points (textured areas) plus the LiDAR TSDF mesh vertices (fills floor/walls), voxel-downsampled.
Depth (unless --no_depth): depths/ and depths_2/<stem>.png, uint16 mm at the images / images_2 resolution
(for dataset.downsample_factor=1 / 2), 0 = no supervision. Only
high-confidence LiDAR pixels, minus depth edges (3x3 range > --edge_rel of the depth) and a 1-px erosion, upsampled
bilinearly only where all neighbours are valid. Pixel (u, v) matches the same-scale image pixel (u, v) (no intrinsics resampling,
the same convention the RGB uses with the shared camera). Used by the depth loss patch (patches/3dgrut_depth_loss.patch).
"""

import argparse
import json
import os
import shutil
import subprocess

import cv2
import numpy as np
import open3d as o3d

p = argparse.ArgumentParser()
p.add_argument("root")
p.add_argument("--out", default=None)
p.add_argument("--per_image", action="store_true")
p.add_argument("--lidar_voxel", type=float, default=0.01, help="voxel size for the LiDAR mesh points (m); 0 = off")
p.add_argument("--image", default="colmap/colmap:latest")
p.add_argument("--no_depth", action="store_true", help="do not write depths/ and depths_2/")
p.add_argument("--edge_rel", type=float, default=0.05, help="drop LiDAR pixels whose 3x3 depth range exceeds this fraction")
args = p.parse_args()

ROOT = os.path.abspath(args.root.rstrip("/"))
OUT = os.path.abspath(args.out or ROOT.removesuffix("_pc") + "_gs")
TXT = f"{ROOT}/colmap/sparse_tri_txt"
if not os.path.exists(f"{TXT}/images.txt"):
    os.makedirs(TXT, exist_ok=True)
    subprocess.run(["docker", "run", "--rm", "-u", f"{os.getuid()}:{os.getgid()}", "-v", f"{ROOT}:/data", args.image,
                    "colmap", "model_converter", "--input_path", "/data/colmap/sparse_tri",
                    "--output_path", "/data/colmap/sparse_tri_txt", "--output_type", "TXT"], check=True,
                   capture_output=True)

# ---------------------------------------------------------------- images
DEPTH = not args.no_depth and os.path.isdir(f"{ROOT}/keyframes/depth")
for d in ("images", "images_2", "sparse/0") + (("depths", "depths_2") if DEPTH else ()):
    shutil.rmtree(f"{OUT}/{d}", ignore_errors=True)
    os.makedirs(f"{OUT}/{d}")
SRC_IMG = f"{ROOT}/keyframes/corrected_images"
names = sorted(os.listdir(SRC_IMG))
depth_cover = []
for n in names:
    os.symlink(os.path.relpath(f"{SRC_IMG}/{n}", f"{OUT}/images"), f"{OUT}/images/{n}")
    im = cv2.imread(f"{SRC_IMG}/{n}")
    h, w = im.shape[:2]
    cv2.imwrite(f"{OUT}/images_2/{n}", cv2.resize(im, (w // 2, h // 2), interpolation=cv2.INTER_AREA),
                [cv2.IMWRITE_JPEG_QUALITY, 95])
    if DEPTH:
        stem = os.path.splitext(n)[0]
        dz = cv2.imread(f"{ROOT}/keyframes/depth/{stem}.png", cv2.IMREAD_UNCHANGED).astype(np.float32) / 1000.0
        conf = cv2.imread(f"{ROOT}/keyframes/confidence/{stem}.png", cv2.IMREAD_UNCHANGED)
        k3 = np.ones((3, 3), np.uint8)
        valid = (conf >= 255) & (dz > 0.05)
        rng = cv2.dilate(dz, k3) - cv2.erode(np.where(valid, dz, 1e3).astype(np.float32), k3)
        valid &= rng < args.edge_rel * dz
        valid = cv2.erode(valid.astype(np.uint8), k3).astype(bool)
        for sub, size in (("depths", (w, h)), ("depths_2", (w // 2, h // 2))):
            dz_up = cv2.resize(np.where(valid, dz, 0).astype(np.float32), size, interpolation=cv2.INTER_LINEAR)
            v_up = cv2.resize(valid.astype(np.float32), size, interpolation=cv2.INTER_LINEAR) > 0.999
            cv2.imwrite(f"{OUT}/{sub}/{stem}.png", np.where(v_up, np.round(dz_up * 1000), 0).astype(np.uint16))
        depth_cover.append(v_up.mean())

# ---------------------------------------------------------------- cameras / images
cams = {}
for line in open(f"{TXT}/cameras.txt"):
    if line.startswith("#") or not line.strip():
        continue
    s = line.split()
    assert s[1] == "PINHOLE", s[1]
    cams[int(s[0])] = (int(s[2]), int(s[3]), *map(float, s[4:8]))
lines = [ln for ln in open(f"{TXT}/images.txt") if not ln.startswith("#")]
with open(f"{OUT}/sparse/0/images.txt", "w") as f:
    for k in range(0, len(lines), 2):
        s = lines[k].split()
        if not args.per_image:
            s[8] = "1"
        f.write(" ".join(s) + "\n" + (lines[k + 1] if k + 1 < len(lines) else "\n"))
with open(f"{OUT}/sparse/0/cameras.txt", "w") as f:
    if args.per_image:
        for cid, (W, H, fx, fy, cx, cy) in sorted(cams.items()):
            f.write(f"{cid} PINHOLE {W} {H} {fx} {fy} {cx} {cy}\n")
    else:
        P = np.array([c[2:] for c in cams.values()])
        W, H = next(iter(cams.values()))[:2]
        fx, fy, cx, cy = np.median(P, axis=0)
        f.write(f"1 PINHOLE {W} {H} {fx} {fy} {cx} {cy}\n")
        print(f"shared camera: fx {fx:.1f} (per-image range {P[:, 0].min():.1f}-{P[:, 0].max():.1f})")

# ---------------------------------------------------------------- points
pts = [ln for ln in open(f"{TXT}/points3D.txt") if not ln.startswith("#") and ln.strip()]
n_sfm = len(pts)
next_id = max(int(ln.split()[0]) for ln in pts) + 1
with open(f"{OUT}/sparse/0/points3D.txt", "w") as f:
    f.writelines(pts)
    n_lidar = 0
    if args.lidar_voxel > 0:
        rep = json.load(open(f"{ROOT}/derived/report.json"))
        mesh = o3d.io.read_triangle_mesh(f"{ROOT}/derived/mesh_zup.ply")
        mesh.transform(np.linalg.inv(np.array(rep["T_arkit_to_sim"])))  # back to the ARKit / COLMAP world
        pc = o3d.geometry.PointCloud(mesh.vertices)
        pc.colors = mesh.vertex_colors
        pc = pc.voxel_down_sample(args.lidar_voxel)
        X, C = np.asarray(pc.points), (np.clip(np.asarray(pc.colors), 0, 1) * 255).round().astype(int)
        for x, c in zip(X, C):
            f.write(f"{next_id} {x[0]} {x[1]} {x[2]} {c[0]} {c[1]} {c[2]} 0\n")
            next_id += 1
        n_lidar = len(X)
print(f"{len(names)} images -> {OUT}; points: {n_sfm} SfM + {n_lidar} LiDAR")
if depth_cover:
    print(f"depths_2: supervised pixel share mean {np.mean(depth_cover):.2f} (min {np.min(depth_cover):.2f})")
