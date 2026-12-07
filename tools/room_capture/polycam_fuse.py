"""Fuse a Polycam raw-data export (LiDAR / Room mode) into a colored mesh, check that shape and RGB
line up, and find horizontal table tops.

    ~/dev/isaacsim/env_isaacsim/bin/python tools/room_capture/polycam_fuse.py data/polycam/room

Outputs (<root>/derived/, gitignored with data/):
    mesh_zup.ply        TSDF mesh in the sim frame (Z up, floor at z=0, metres)
    report.json         ARKit->sim transform, floor height, table tops, RoomPlan tables
    check_reproj.jpg    photo | mesh rendered from the same pose | 50/50 blend
    depth_vs_rgb.jpg    one frame: photo | LiDAR depth | confidence
    overview.jpg        top-down cut-away of the mesh, table tops (green) and RoomPlan boxes (orange)

Conventions (verified by cross-frame depth reprojection, median error a few mm):
    corrected_cameras t_ij = camera-to-world, row major, ARKit world (+Y up, gravity aligned),
    OpenGL camera (+X right, +Y up, looking along -Z). depth: uint16 mm, 1/4 of the image size.
"""

import argparse
import glob
import json
import os
import sys

import cv2
import numpy as np
import open3d as o3d

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from meshviz import culled, label, look_at, make_scene, render, upright  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("root")
p.add_argument("--voxel", type=float, default=0.01)
p.add_argument("--min_conf", type=int, default=255, help="0 low, 127 medium, 255 high")
p.add_argument("--max_depth", type=float, default=3.5)
p.add_argument("--out", default=None)
args = p.parse_args()

KF = f"{args.root}/keyframes"
OUT = args.out or f"{args.root}/derived"
os.makedirs(OUT, exist_ok=True)
GL2CV = np.diag([1.0, -1.0, -1.0, 1.0])
# ARKit (Y up) -> sim (Z up): rotate +90 deg about X. (x, y, z) -> (x, -z, y)
R_UP = np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1.0]])


def load_cam(name):
    c = json.load(open(f"{KF}/corrected_cameras/{name}.json"))
    T = np.eye(4)
    for i in range(3):
        for j in range(4):
            T[i, j] = c[f"t_{i}{j}"]
    K = np.array([[c["fx"], 0, c["cx"]], [0, c["fy"], c["cy"]], [0, 0, 1.0]])
    return T, K, c["width"], c["height"], c.get("blur_score", 0)


names = sorted(os.path.splitext(f)[0] for f in os.listdir(f"{KF}/corrected_cameras"))
cams = {n: load_cam(n) for n in names}
print(f"{len(names)} frames", flush=True)

# ---------------------------------------------------------------- TSDF fusion
FW, FH = 512, 384  # fusion resolution (depth nearest-upsampled x2, colour downsampled)
# NB: the legacy ScalableTSDFVolume returns an empty volume with open3d 0.20 + numpy 2.3 here; use the tensor API.
o3c = o3d.core
dev = o3c.Device("CUDA:0") if o3c.cuda.is_available() else o3c.Device("CPU:0")
vbg = o3d.t.geometry.VoxelBlockGrid(
    attr_names=("tsdf", "weight", "color"), attr_dtypes=(o3c.float32, o3c.float32, o3c.float32),
    attr_channels=((1), (1), (3)), voxel_size=args.voxel, block_resolution=16, block_count=30000, device=dev,
)
for n in names:
    T, K, w, h, _ = cams[n]
    rgb = cv2.cvtColor(cv2.imread(f"{KF}/corrected_images/{n}.jpg"), cv2.COLOR_BGR2RGB)
    d = cv2.imread(f"{KF}/depth/{n}.png", cv2.IMREAD_UNCHANGED)
    cf = cv2.imread(f"{KF}/confidence/{n}.png", cv2.IMREAD_UNCHANGED)
    d = np.where(cf >= args.min_conf, d, 0).astype(np.uint16)
    d = cv2.resize(d, (FW, FH), interpolation=cv2.INTER_NEAREST)
    rgb = np.ascontiguousarray(cv2.resize(rgb, (FW, FH), interpolation=cv2.INTER_AREA))
    s = FW / w
    Kt = o3c.Tensor(np.array([[K[0, 0] * s, 0, K[0, 2] * s], [0, K[1, 1] * s, K[1, 2] * s], [0, 0, 1.0]]), o3c.float64)
    Et = o3c.Tensor(np.linalg.inv(T @ GL2CV), o3c.float64)
    di = o3d.t.geometry.Image(o3c.Tensor(d)).to(dev)
    ci = o3d.t.geometry.Image(o3c.Tensor(rgb)).to(dev)
    blocks = vbg.compute_unique_block_coordinates(di, Kt, Et, 1000.0, args.max_depth)
    vbg.integrate(blocks, di, ci, Kt, Kt, Et, 1000.0, args.max_depth)
mesh = vbg.extract_triangle_mesh().to_legacy()
tri_cluster, n_tri, _ = mesh.cluster_connected_triangles()
tri_cluster, n_tri = np.asarray(tri_cluster), np.asarray(n_tri)
mesh.remove_triangles_by_mask(n_tri[tri_cluster] < 300)
mesh.remove_unreferenced_vertices()
print(f"mesh: {len(mesh.vertices)} vertices, {len(mesh.triangles)} triangles", flush=True)

# ---------------------------------------------------------------- sim frame, floor, table tops
mesh_z = o3d.geometry.TriangleMesh(mesh)
mesh_z.transform(R_UP)
mesh_z.compute_vertex_normals()
V = np.asarray(mesh_z.vertices)
N = np.asarray(mesh_z.vertex_normals)
up = N[:, 2] > 0.95
hist, edges = np.histogram(V[up, 2], bins=np.arange(V[:, 2].min(), V[:, 2].max() + 0.01, 0.01))
floor_z = edges[np.argmax(hist[: len(hist) // 2])] + 0.005  # biggest up-facing peak in the lower half
T_arkit_to_sim = np.eye(4)
T_arkit_to_sim[2, 3] = -floor_z
T_arkit_to_sim = T_arkit_to_sim @ R_UP
mesh_z.translate((0, 0, -floor_z))
V = np.asarray(mesh_z.vertices)
o3d.io.write_triangle_mesh(f"{OUT}/mesh_zup.ply", mesh_z)

tops = []
hz, ez = np.histogram(V[up, 2], bins=np.arange(0.15, 1.6, 0.01))
for k in np.argsort(hz)[::-1][:12]:
    zc = ez[k] + 0.005
    if hz[k] < 300 or any(abs(zc - t["z"]) < 0.04 for t in tops):
        continue
    sel = up & (np.abs(V[:, 2] - zc) < 0.015)
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(V[sel]))
    lab = np.asarray(pc.cluster_dbscan(eps=0.04, min_points=20))
    for c in range(lab.max() + 1):
        xy = V[sel][lab == c][:, :2].astype(np.float32)
        (cx, cy), (sx, sy), ang = cv2.minAreaRect(xy)
        if sx * sy < 0.12:
            continue
        tops.append({"z": round(float(np.median(V[sel][lab == c][:, 2])), 3), "center_xy": [round(cx, 3), round(cy, 3)],
                     "size": [round(sx, 3), round(sy, 3)], "angle_deg": round(ang, 1), "points": int((lab == c).sum()),
                     "corners": cv2.boxPoints(((cx, cy), (sx, sy), ang)).round(3).tolist()})
tops.sort(key=lambda t: -t["size"][0] * t["size"][1])

# RoomPlan boxes (same ARKit world frame as the cameras? checked below against the detected tops)
rp = json.load(open(f"{args.root}/roomplan.json")) if os.path.exists(f"{args.root}/roomplan.json") else {}
rp_boxes = []
for o in rp.get("objects", []):
    M = np.array(o["transform"]).reshape(4, 4).T  # simd column-major
    rp_boxes.append({"category": list(o["category"].keys())[0], "dims": o["dimensions"], "T": (T_arkit_to_sim @ M).tolist()})
for b in rp_boxes:
    if b["category"] == "table":
        T = np.array(b["T"])
        b["top_z"] = round(float(T[2, 3] + b["dims"][1] / 2), 3)

report = {"frames": len(names), "voxel": args.voxel, "floor_z_arkit_up": round(float(floor_z), 3),
          "T_arkit_to_sim": T_arkit_to_sim.round(6).tolist(), "table_tops": tops,
          "roomplan_tables": [{"dims": b["dims"], "center": np.array(b["T"])[:3, 3].round(3).tolist(), "top_z": b["top_z"]}
                              for b in rp_boxes if b["category"] == "table"]}
json.dump(report, open(f"{OUT}/report.json", "w"), indent=1)
print(json.dumps({k: report[k] for k in ("floor_z_arkit_up", "roomplan_tables")}, indent=1))
for t in tops:
    print("top", {k: t[k] for k in ("z", "center_xy", "size", "angle_deg", "points")})

# ---------------------------------------------------------------- renders (tools/room_capture/meshviz.py)
scene_arkit = make_scene(mesh)

# frames that look at the largest table top (most of the view on furniture, not walls)
def frames_at(pt_sim, n=3):
    pt = np.linalg.inv(T_arkit_to_sim) @ np.array([*pt_sim, 1.0])
    score = []
    for nm in names:
        T, K, w, h, blur = cams[nm]
        pc = np.linalg.inv(T @ GL2CV) @ pt
        if pc[2] < 0.3:
            continue
        u, v = K[0, 0] * pc[0] / pc[2] + K[0, 2], K[1, 1] * pc[1] / pc[2] + K[1, 2]
        if 0.2 * w < u < 0.8 * w and 0.2 * h < v < 0.8 * h:
            score.append((blur, nm))
    score.sort(reverse=True)
    picks = []
    for _, nm in score:
        if all(abs(names.index(nm) - names.index(q)) > 15 for q in picks):
            picks.append(nm)
        if len(picks) == n:
            break
    return picks


target = [*tops[0]["center_xy"], tops[0]["z"]] if tops else [0, 0, 0.7]
rows = []
for nm in frames_at(target):
    T, K, w, h, _ = cams[nm]
    photo = cv2.cvtColor(cv2.imread(f"{KF}/corrected_images/{nm}.jpg"), cv2.COLOR_BGR2RGB)
    ren, hit = render(scene_arkit, K, T @ GL2CV, w, h)
    blend = photo.copy()
    blend[hit] = (0.5 * photo[hit] + 0.5 * ren[hit]).astype(np.uint8)
    edges_r = cv2.Canny(cv2.cvtColor(ren, cv2.COLOR_RGB2GRAY), 40, 120) > 0
    blend[edges_r] = (255, 0, 255)
    trip = [upright(x, T) for x in (photo, ren, blend)]
    trip = [cv2.resize(x, (x.shape[1] // 2, x.shape[0] // 2), interpolation=cv2.INTER_AREA) for x in trip]
    trip = [label(x, t) for x, t in zip(trip, ("photo", "LiDAR mesh (same pose)", "blend + mesh edges"))]
    rows.append(np.concatenate(trip, 1))
if rows:
    cv2.imwrite(f"{OUT}/check_reproj.jpg", cv2.cvtColor(np.concatenate(rows, 0), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])

# depth vs rgb for the first picked frame
nm = frames_at(target, 1)[0] if tops else names[len(names) // 2]
T, K, w, h, _ = cams[nm]
photo = cv2.cvtColor(cv2.imread(f"{KF}/corrected_images/{nm}.jpg"), cv2.COLOR_BGR2RGB)
d = cv2.imread(f"{KF}/depth/{nm}.png", cv2.IMREAD_UNCHANGED).astype(np.float32) / 1000
cf = cv2.imread(f"{KF}/confidence/{nm}.png", cv2.IMREAD_UNCHANGED)
dn = cv2.applyColorMap((255 * np.clip(1 - (d - d[d > 0].min()) / (np.percentile(d[d > 0], 99) - d[d > 0].min()), 0, 1)).astype(np.uint8), cv2.COLORMAP_TURBO)
dn = cv2.resize(cv2.cvtColor(dn, cv2.COLOR_BGR2RGB), (w, h), interpolation=cv2.INTER_NEAREST)
cfv = cv2.resize(np.stack([cf] * 3, -1), (w, h), interpolation=cv2.INTER_NEAREST)
trip = [label(cv2.resize(upright(x, T), None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA), t)
        for x, t in ((photo, "photo"), (dn, f"LiDAR depth {d.shape[1]}x{d.shape[0]}"), (cfv, "confidence (white=high)"))]
cv2.imwrite(f"{OUT}/depth_vs_rgb.jpg", cv2.cvtColor(np.concatenate(trip, 1), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])

# overview: cut away the ceiling, tint the table tops, draw RoomPlan boxes
cut = o3d.geometry.TriangleMesh(mesh_z)
Vc = np.asarray(cut.vertices)
cut.remove_vertices_by_mask(Vc[:, 2] > 1.9)
cut.compute_triangle_normals()
C = np.asarray(cut.vertex_colors).copy()
Vc = np.asarray(cut.vertices)
for t in tops:
    poly = np.array(t["corners"], np.float32)
    m = (np.abs(Vc[:, 2] - t["z"]) < 0.02)
    idx = np.where(m)[0]
    ins = np.array([cv2.pointPolygonTest(poly, (float(x), float(y)), False) >= 0 for x, y in Vc[idx, :2]], bool)
    C[idx[ins]] = 0.5 * C[idx[ins]] + 0.5 * np.array([0.1, 0.9, 0.2])
cut.vertex_colors = o3d.utility.Vector3dVector(C)
sc_cut = make_scene(cut)


def culled_scene(m, eye):
    return make_scene(culled(m, eye))


def draw_box(img, proj, T, dims, color, text=None):
    dx, dy, dz = np.array(dims) / 2  # RoomPlan dims: width (x), height (y), depth (z) in its own frame
    corners = np.array([[sx * dx, sy * dy, sz * dz, 1] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
    uv = proj((T @ corners.T).T[:, :3]).astype(int)
    for i in range(8):
        for j in range(i + 1, 8):
            if bin(i ^ j).count("1") == 1:
                cv2.line(img, tuple(uv[i]), tuple(uv[j]), color, 2, cv2.LINE_AA)
    if text:
        c = uv.mean(0).astype(int)
        cv2.putText(img, text, tuple(c), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, text, tuple(c), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)


def view_img(eye, target, f, W, H, upv=(0, 0, 1.0), boxes=True):
    Tv = look_at(np.array(eye, float), np.array(target, float), upv)
    K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1.0]])
    img, hit = render(culled_scene(cut, np.array(eye, float)), K, Tv, W, H, shade=True)
    img[~hit] = 245
    W2C = np.linalg.inv(Tv)

    def proj(P):
        Pc = (W2C @ np.c_[P, np.ones(len(P))].T)[:3]
        return np.stack([K[0, 0] * Pc[0] / Pc[2] + K[0, 2], K[1, 1] * Pc[1] / Pc[2] + K[1, 2]], 1)

    if boxes:
        for b in rp_boxes:
            draw_box(img, proj, np.array(b["T"]), b["dims"], (255, 140, 0), b["category"])
    for t in tops:
        P = np.c_[np.array(t["corners"]), np.full(4, t["z"])]
        cv2.polylines(img, [proj(P).astype(np.int32)], True, (0, 170, 40), 2, cv2.LINE_AA)
    return img


# top-down view with the room's long axis horizontal (PCA of the floor-plan footprint)
xy = Vc[:, :2] - Vc[:, :2].mean(0)
a = np.linalg.eigh(xy.T @ xy)[1][:, -1]
ext_a = np.ptp(xy @ a)
ext_b = np.ptp(xy @ np.array([-a[1], a[0]]))
ctr = np.r_[Vc[:, :2].mean(0), 0]
TW, H_TOP = 1400, 9.0
f_top = TW * H_TOP / (1.08 * ext_a)
TH = int(f_top * 1.1 * ext_b / H_TOP) // 2 * 2
top = view_img(ctr + np.array([0, 0, H_TOP]), ctr, f_top, TW, TH, upv=(-a[1], a[0], 0))
cv2.imwrite(f"{OUT}/overview.jpg", cv2.cvtColor(top, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])
print("wrote", OUT, flush=True)
