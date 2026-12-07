"""Photo-only reconstruction of a Polycam raw-data export (no LiDAR depth), with COLMAP in Docker.

Uses the corrected Polycam camera poses as known poses, triangulates SIFT matches, then runs PatchMatch MVS
on the photos. Pose refinement by photo-only bundle adjustment ("ba", off by default) is NOT used for MVS:
on the room capture it lowered the reprojection error only from 0.86 to 0.65 px while frames of white
walls/ceiling (few features) drifted by 5-180 cm and the global scale by ~3 %. The MVS depth maps
are TSDF-fused exactly like the LiDAR depth in polycam_fuse.py, so the two meshes differ only in where
the depth came from.

    ~/dev/isaacsim/env_isaacsim/bin/python tools/room_capture/polycam_photo_mvs.py data/polycam/room [--steps all]

Needs: docker with the nvidia runtime, image colmap/colmap. Run polycam_fuse.py first (report.json).
Outputs (<root>/colmap/ and <root>/derived/):
    colmap/{database.db, sparse_known, sparse_tri, dense/}
    derived/mesh_photo_zup.ply   TSDF mesh from MVS depth, sim frame
    derived/mesh_hybrid_zup.ply  ("hybrid" step, optional) MVS depth where valid, high-confidence LiDAR elsewhere.
                                 Most complete, but surfaces get rougher where the two depths disagree (1-6 cm).
    derived/compare_views.jpg    photo | LiDAR mesh | photo (MVS) mesh, same poses
    derived/compare_top.jpg      top-down: LiDAR mesh | photo mesh
"""

import argparse
import json
import os
import sqlite3
import subprocess
import time

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("root")
p.add_argument("--steps", default="all", help="comma list: features,match,known,tri,ba,mvs,fuse,tsdf,hybrid,render")
p.add_argument("--image", default="colmap/colmap:latest")
p.add_argument("--max_image_size", type=int, default=1024)
p.add_argument("--voxel", type=float, default=0.01)
p.add_argument("--pose_model", default="sparse_tri", help="sparse model used for MVS (sparse_tri = Polycam poses)")
args = p.parse_args()

ROOT = os.path.abspath(args.root)
WS = f"{ROOT}/colmap"
DER = f"{ROOT}/derived"
KF = f"{ROOT}/keyframes"
os.makedirs(WS, exist_ok=True)
STEPS = set(args.steps.split(",")) if args.steps != "all" else {
    "features", "match", "known", "tri", "mvs", "fuse", "tsdf", "render"}
GL2CV = np.diag([1.0, -1.0, -1.0, 1.0])


def colmap(*cmd):
    full = ["docker", "run", "--rm", "--gpus", "all", "-u", f"{os.getuid()}:{os.getgid()}",
            "-v", f"{ROOT}:/data", "-w", "/data", args.image, "colmap", *cmd]
    t = time.time()
    print("$ colmap", " ".join(cmd), flush=True)
    r = subprocess.run(full, capture_output=True, text=True)
    tail = (r.stdout + r.stderr).strip().splitlines()[-8:]
    print("\n".join("   " + s for s in tail), f"\n   [{time.time() - t:.0f}s, rc={r.returncode}]", flush=True)
    if r.returncode:
        raise SystemExit(r.returncode)
    return r.stdout + r.stderr


def load_cam(name):
    c = json.load(open(f"{KF}/corrected_cameras/{name}.json"))
    T = np.eye(4)
    for i in range(3):
        for j in range(4):
            T[i, j] = c[f"t_{i}{j}"]
    return T, (c["fx"], c["fy"], c["cx"], c["cy"], int(c["width"]), int(c["height"]))


names = sorted(os.path.splitext(f)[0] for f in os.listdir(f"{KF}/corrected_cameras"))
cams = {n: load_cam(n) for n in names}
fx, fy, cx, cy, W, H = cams[names[0]][1]
# Polycam keyframes share one intrinsic; Stray Scanner (tools/room_capture/stray_to_polycam.py) has per-frame fx that autofocus
# moves by ~2.5 % (~12 px at the image edge), so then every image gets its own COLMAP camera.
PER_IMAGE_K = max(abs(cams[n][1][0] / fx - 1) for n in names) > 1e-3


def Kmat(n):
    kfx, kfy, kcx, kcy = cams[n][1][:4]
    return np.array([[kfx, 0, kcx], [0, kfy, kcy], [0, 0, 1.0]])


if "features" in STEPS:
    if os.path.exists(f"{WS}/database.db"):
        os.remove(f"{WS}/database.db")
    colmap("feature_extractor", "--database_path", "/data/colmap/database.db",
           "--image_path", "/data/keyframes/corrected_images",
           "--ImageReader.camera_model", "PINHOLE", "--ImageReader.single_camera", "0" if PER_IMAGE_K else "1",
           "--ImageReader.camera_params", f"{fx},{fy},{cx},{cy}")
if "match" in STEPS:
    colmap("exhaustive_matcher", "--database_path", "/data/colmap/database.db")

if "known" in STEPS:
    # sparse model with the Polycam poses, ids taken from the database
    db = sqlite3.connect(f"{WS}/database.db")
    rows = db.execute("SELECT image_id, name, camera_id FROM images").fetchall()
    from scipy.spatial.transform import Rotation

    out = f"{WS}/sparse_known"
    os.makedirs(out, exist_ok=True)
    cam_of = {cid: os.path.splitext(name)[0] for _, name, cid in rows}  # any image using that camera
    with open(f"{out}/cameras.txt", "w") as f:
        for cid in sorted(cam_of):
            cfx, cfy, ccx, ccy, cW, cH = cams[cam_of[cid]][1]
            f.write(f"{cid} PINHOLE {cW} {cH} {cfx} {cfy} {ccx} {ccy}\n")
            # keep the database cameras identical to the model
            db.execute("UPDATE cameras SET params=? WHERE camera_id=?",
                       (np.array([cfx, cfy, ccx, ccy], np.float64).tobytes(), cid))
    db.commit()
    db.close()
    with open(f"{out}/images.txt", "w") as f:
        for iid, name, cid in sorted(rows):
            T_cw = np.linalg.inv(cams[os.path.splitext(name)[0]][0] @ GL2CV)
            qx, qy, qz, qw = Rotation.from_matrix(T_cw[:3, :3]).as_quat()
            tx, ty, tz = T_cw[:3, 3]
            f.write(f"{iid} {qw} {qx} {qy} {qz} {tx} {ty} {tz} {cid} {name}\n\n")
    open(f"{out}/points3D.txt", "w").close()
    print(f"known-pose model: {len(rows)} images", flush=True)

if "tri" in STEPS:
    os.makedirs(f"{WS}/sparse_tri", exist_ok=True)
    colmap("point_triangulator", "--database_path", "/data/colmap/database.db",
           "--image_path", "/data/keyframes/corrected_images",
           "--input_path", "/data/colmap/sparse_known", "--output_path", "/data/colmap/sparse_tri")
    colmap("model_analyzer", "--path", "/data/colmap/sparse_tri")

if "ba" in STEPS:
    os.makedirs(f"{WS}/sparse_ba", exist_ok=True)
    colmap("bundle_adjuster", "--input_path", "/data/colmap/sparse_tri", "--output_path", "/data/colmap/sparse_ba",
           "--BundleAdjustment.refine_focal_length", "0", "--BundleAdjustment.refine_principal_point", "0",
           "--BundleAdjustment.refine_extra_params", "0")
    colmap("model_analyzer", "--path", "/data/colmap/sparse_ba")

if "mvs" in STEPS:
    colmap("image_undistorter", "--image_path", "/data/keyframes/corrected_images",
           "--input_path", f"/data/colmap/{args.pose_model}", "--output_path", "/data/colmap/dense", "--output_type", "COLMAP")
    colmap("patch_match_stereo", "--workspace_path", "/data/colmap/dense",
           "--PatchMatchStereo.max_image_size", str(args.max_image_size), "--PatchMatchStereo.geom_consistency", "true")

if "fuse" in STEPS:
    colmap("stereo_fusion", "--workspace_path", "/data/colmap/dense", "--output_path", "/data/colmap/dense/fused.ply")


# ------------------------------------------------------------------ TSDF of the MVS depth maps
def read_colmap_array(path):
    with open(path, "rb") as f:
        hdr = b""
        while hdr.count(b"&") < 3:
            hdr += f.read(1)
        w, h, c = map(int, hdr.decode().split("&")[:3])
        a = np.fromfile(f, np.float32)
    return a.reshape((c, h, w)).transpose(1, 2, 0).squeeze()


def read_images_txt(path):
    """name -> camera-to-world (OpenCV) from a COLMAP text/binary model via the docker converter output."""
    poses = {}
    lines = [s for s in open(path) if not s.startswith("#")]
    for i in range(0, len(lines), 2):
        e = lines[i].split()
        if len(e) < 10:
            continue
        qw, qx, qy, qz, tx, ty, tz = map(float, e[1:8])
        from scipy.spatial.transform import Rotation

        T = np.eye(4)
        T[:3, :3] = Rotation.from_quat([qx, qy, qz, qw]).as_matrix()
        T[:3, 3] = (tx, ty, tz)
        poses[e[9]] = np.linalg.inv(T)
    return poses


if "tsdf" in STEPS:
    import cv2
    import open3d as o3d

    o3c = o3d.core
    os.makedirs(f"{WS}/dense/sparse_txt", exist_ok=True)
    colmap("model_converter", "--input_path", "/data/colmap/dense/sparse", "--output_path",
           "/data/colmap/dense/sparse_txt", "--output_type", "TXT")
    poses = read_images_txt(f"{WS}/dense/sparse_txt/images.txt")
    rep = json.load(open(f"{DER}/report.json"))
    T_sim = np.array(rep["T_arkit_to_sim"])
    dev = o3c.Device("CUDA:0") if o3c.cuda.is_available() else o3c.Device("CPU:0")
    vbg = o3d.t.geometry.VoxelBlockGrid(
        attr_names=("tsdf", "weight", "color"), attr_dtypes=(o3c.float32, o3c.float32, o3c.float32),
        attr_channels=((1), (1), (3)), voxel_size=args.voxel, block_resolution=16, block_count=30000, device=dev)
    n_used = 0
    for name, T_c2w in sorted(poses.items()):
        dp = f"{WS}/dense/stereo/depth_maps/{name}.geometric.bin"
        if not os.path.exists(dp):
            continue
        K = o3c.Tensor(Kmat(os.path.splitext(name)[0]), o3c.float64)
        d = read_colmap_array(dp)
        if d.shape != (H, W):
            d = cv2.resize(d, (W, H), interpolation=cv2.INTER_NEAREST)
        d = np.where((d > 0.05) & (d < 3.5), d, 0).astype(np.float32)
        rgb = np.ascontiguousarray(cv2.cvtColor(cv2.imread(f"{WS}/dense/images/{name}"), cv2.COLOR_BGR2RGB))
        E = o3c.Tensor(np.linalg.inv(T_c2w), o3c.float64)
        di = o3d.t.geometry.Image(o3c.Tensor(d)).to(dev)
        ci = o3d.t.geometry.Image(o3c.Tensor(rgb.astype(np.float32) / 255.0)).to(dev)
        blocks = vbg.compute_unique_block_coordinates(di, K, E, 1.0, 3.5)
        vbg.integrate(blocks, di, ci, K, K, E, 1.0, 3.5)
        n_used += 1
    mesh = vbg.extract_triangle_mesh().to_legacy()
    cl, nt, _ = mesh.cluster_connected_triangles()
    mesh.remove_triangles_by_mask(np.asarray(nt)[np.asarray(cl)] < 300)
    mesh.remove_unreferenced_vertices()
    # COLMAP world == ARKit world (known Polycam poses) -> same sim transform as the LiDAR mesh
    mesh.transform(T_sim)
    o3d.io.write_triangle_mesh(f"{DER}/mesh_photo_zup.ply", mesh)
    print(f"photo TSDF: {n_used} depth maps, {len(mesh.vertices)} vertices", flush=True)

# ------------------------------------------------------------------ hybrid: MVS depth, LiDAR fills its holes
if "hybrid" in STEPS:
    import cv2
    import open3d as o3d

    o3c = o3d.core
    rep = json.load(open(f"{DER}/report.json"))
    dev = o3c.Device("CUDA:0") if o3c.cuda.is_available() else o3c.Device("CPU:0")
    vbg = o3d.t.geometry.VoxelBlockGrid(
        attr_names=("tsdf", "weight", "color"), attr_dtypes=(o3c.float32, o3c.float32, o3c.float32),
        attr_channels=((1), (1), (3)), voxel_size=args.voxel, block_resolution=16, block_count=40000, device=dev)
    fill = []
    for n in names:
        T = cams[n][0]
        K = o3c.Tensor(Kmat(n), o3c.float64)
        dl = cv2.imread(f"{KF}/depth/{n}.png", cv2.IMREAD_UNCHANGED).astype(np.float32) / 1000
        cf = cv2.imread(f"{KF}/confidence/{n}.png", cv2.IMREAD_UNCHANGED)
        dl = cv2.resize(np.where(cf >= 255, dl, 0), (W, H), interpolation=cv2.INTER_NEAREST)
        dp = f"{WS}/dense/stereo/depth_maps/{n}.jpg.geometric.bin"
        dm = read_colmap_array(dp) if os.path.exists(dp) else np.zeros((H, W), np.float32)
        if dm.shape != (H, W):
            dm = cv2.resize(dm, (W, H), interpolation=cv2.INTER_NEAREST)
        ok = (dm > 0.05) & (dm < 3.5)
        fill.append(1 - ok.mean())
        d = np.where(ok, dm, dl).astype(np.float32)
        rgb = cv2.cvtColor(cv2.imread(f"{KF}/corrected_images/{n}.jpg"), cv2.COLOR_BGR2RGB).astype(np.float32) / 255
        E = o3c.Tensor(np.linalg.inv(T @ GL2CV), o3c.float64)
        di = o3d.t.geometry.Image(o3c.Tensor(d)).to(dev)
        ci = o3d.t.geometry.Image(o3c.Tensor(np.ascontiguousarray(rgb))).to(dev)
        blocks = vbg.compute_unique_block_coordinates(di, K, E, 1.0, 3.5)
        vbg.integrate(blocks, di, ci, K, K, E, 1.0, 3.5)
    mesh = vbg.extract_triangle_mesh().to_legacy()
    cl, nt, _ = mesh.cluster_connected_triangles()
    mesh.remove_triangles_by_mask(np.asarray(nt)[np.asarray(cl)] < 300)
    mesh.remove_unreferenced_vertices()
    mesh.transform(np.array(rep["T_arkit_to_sim"]))
    o3d.io.write_triangle_mesh(f"{DER}/mesh_hybrid_zup.ply", mesh)
    print(f"hybrid TSDF: {len(mesh.vertices)} vertices, LiDAR-filled pixels per frame (median) {np.median(fill):.2f}",
          flush=True)

# ------------------------------------------------------------------ comparison renders
if "render" in STEPS:
    import sys

    import cv2
    import open3d as o3d

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from meshviz import culled, label, look_at, make_scene, render, upright

    rep = json.load(open(f"{DER}/report.json"))
    T_sim = np.array(rep["T_arkit_to_sim"])
    meshes = {k: o3d.io.read_triangle_mesh(f"{DER}/{f}") for k, f in
              (("LiDAR", "mesh_zup.ply"), ("photo (MVS)", "mesh_photo_zup.ply"))}
    # photo viewpoints that look at the desk (largest RoomPlan table, else the largest detected top)
    tabs = rep.get("roomplan_tables") or []
    tgt = max(tabs, key=lambda t: t["dims"][0] * t["dims"][2])["center"] if tabs else \
        [*rep["table_tops"][0]["center_xy"], rep["table_tops"][0]["z"]]
    tgt_ark = np.linalg.inv(T_sim) @ np.array([*tgt, 1.0])
    cand = []
    for n in names:
        T = cams[n][0]
        pc = np.linalg.inv(T @ GL2CV) @ tgt_ark
        K = Kmat(n)
        if pc[2] > 0.3 and 0.25 * W < K[0, 0] * pc[0] / pc[2] + K[0, 2] < 0.75 * W and \
                0.25 * H < K[1, 1] * pc[1] / pc[2] + K[1, 2] < 0.75 * H:
            cand.append((json.load(open(f"{KF}/corrected_cameras/{n}.json"))["blur_score"], n))
    picks = []
    for _, n in sorted(cand, reverse=True):
        if all(abs(names.index(n) - names.index(q)) > 15 for q in picks):
            picks.append(n)
        if len(picks) == 3:
            break
    scenes = {k: make_scene(o3d.geometry.TriangleMesh(m).transform(np.linalg.inv(T_sim))) for k, m in meshes.items()}
    rows = []
    for n in picks:
        T = cams[n][0]
        photo = cv2.cvtColor(cv2.imread(f"{KF}/corrected_images/{n}.jpg"), cv2.COLOR_BGR2RGB)
        tiles = [(photo, "photo")]
        for k, sc in scenes.items():
            img, hit = render(sc, Kmat(n), T @ GL2CV, W, H, bg=0)
            tiles.append((img, f"{k} mesh"))
        tiles = [label(cv2.resize(upright(x, T), None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA), t) for x, t in tiles]
        rows.append(np.concatenate(tiles, 1))
    cv2.imwrite(f"{DER}/compare_views.jpg", cv2.cvtColor(np.concatenate(rows, 0), cv2.COLOR_RGB2BGR),
                [cv2.IMWRITE_JPEG_QUALITY, 85])

    # top-down cut-away of both meshes, room long axis horizontal
    V = np.asarray(meshes["LiDAR"].vertices)
    xy = V[:, :2] - V[:, :2].mean(0)
    a = np.linalg.eigh(xy.T @ xy)[1][:, -1]
    ext_a, ext_b = np.ptp(xy @ a), np.ptp(xy @ np.array([-a[1], a[0]]))
    ctr = np.r_[V[:, :2].mean(0), 0]
    TW, HT = 1400, 9.0
    f_top = TW * HT / (1.08 * ext_a)
    TH = int(f_top * 1.1 * ext_b / HT) // 2 * 2
    eye = ctr + np.array([0, 0, HT])
    Tv = look_at(eye, ctr, upv=(-a[1], a[0], 0))
    Kt = np.array([[f_top, 0, TW / 2], [0, f_top, TH / 2], [0, 0, 1.0]])
    tops = []
    for k, m in meshes.items():
        cut = o3d.geometry.TriangleMesh(m)
        cut.remove_vertices_by_mask(np.asarray(cut.vertices)[:, 2] > 1.9)
        img, _ = render(make_scene(culled(cut, eye)), Kt, Tv, TW, TH, shade=True, bg=245)
        tops.append(label(img, f"{k} mesh", (12, 34), 1.0))
    sep = np.full((6, TW, 3), 255, np.uint8)
    cv2.imwrite(f"{DER}/compare_top.jpg", cv2.cvtColor(np.concatenate([tops[0], sep, tops[1]], 0), cv2.COLOR_RGB2BGR),
                [cv2.IMWRITE_JPEG_QUALITY, 85])
    print("wrote compare_views.jpg, compare_top.jpg", flush=True)
