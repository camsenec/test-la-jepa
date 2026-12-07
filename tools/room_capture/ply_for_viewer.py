"""Make a SuperSplat-friendly copy of a 3DGS PLY that lives in the ARKit world (Y-up, metres), and undo it again.

    P=~/dev/isaacsim/env_isaacsim/bin/python
    $P tools/room_capture/ply_for_viewer.py <run>/export_last.ply data/stray/<id>_pc            # -> <run>/export_last_view.ply
    $P tools/room_capture/ply_for_viewer.py --undo edited_in_supersplat.ply <run>/export_last_view.json   # -> ..._arkit.ply

Why: SuperSplat orbits around the centre of the bounding box of all splats, and 3DGS floaters reach hundreds of
metres, so the pivot ends up far outside the room. It also rotates every PLY by Rz(180) on load (it assumes
COLMAP-style Y-down data), which turns a Y-up ARKit scene upside down.

Forward: keep splats inside the LiDAR mesh box (+ --margin), then p_view = Rz(180) (p - c), with c = the first
detected table top's centre on the floor (or the box centre). After SuperSplat's own Rz(180) the scene shows upright,
floor on the grid (y = 0), table at the origin. Rz(180) is applied exactly: positions/normals (-x, -y, z),
quaternions qz * q, and SH coefficients sign-flipped by (-1)^|m| (real SH, 3DGS basis order, PLY channel-major).
The json next to the output stores c, so --undo maps a PLY exported from SuperSplat (untouched transform)
back to the ARKit world for the Isaac pipeline (tools/room_capture/splat_to_isaac.py).
"""

import argparse
import json
import os

import numpy as np

# sign of each higher-order SH basis (degrees 1..3, m = -l..l) under a 180-degree rotation about Z: (-1)^|m|
SH_SIGN = np.array([(-1.0) ** abs(m) for l in (1, 2, 3) for m in range(-l, l + 1)], dtype=np.float32)


def read_ply(path):
    with open(path, "rb") as f:
        header = b""
        while not header.endswith(b"end_header\n"):
            line = f.readline()
            if not line:
                raise ValueError(f"{path}: no end_header")
            header += line
        lines = header.decode("ascii").splitlines()
        assert "format binary_little_endian 1.0" in lines, "only binary little-endian PLY"
        n = next(int(ln.split()[2]) for ln in lines if ln.startswith("element vertex"))
        props = []
        for ln in lines:
            s = ln.split()
            if s[:1] == ["property"]:
                assert s[1] in ("float", "float32"), f"non-float property {ln}"
                props.append(s[2])
            elif s[:1] == ["element"] and s[1] != "vertex":
                raise ValueError(f"unexpected element {ln}")
        data = np.fromfile(f, dtype=np.float32, count=n * len(props)).reshape(n, len(props))
    return props, data


def write_ply(path, props, data):
    with open(path, "wb") as f:
        f.write(("ply\nformat binary_little_endian 1.0\n" f"element vertex {len(data)}\n"
                 + "".join(f"property float {p}\n" for p in props) + "end_header\n").encode("ascii"))
        np.ascontiguousarray(data, dtype=np.float32).tofile(f)


def rz180(props, d, inverse=False):
    """Rotate splats by 180 degrees about Z, in place. The rotation is an involution, but qz * qz = -1, so the
    inverse uses qz^-1 = -qz to return the stored quaternions bit-exactly (q and -q are the same rotation)."""
    ix = {p: i for i, p in enumerate(props)}
    for a in ("x", "y", "nx", "ny"):
        if a in ix:
            d[:, ix[a]] *= -1
    if all(f"rot_{k}" in ix for k in range(4)):  # (w, x, y, z); qz = (0, 0, 0, 1): qz * q = (-z, -y, x, w)
        w, x, y, z = (d[:, ix[f"rot_{k}"]].copy() for k in range(4))
        sg = -1 if inverse else 1
        d[:, ix["rot_0"]], d[:, ix["rot_1"]], d[:, ix["rot_2"]], d[:, ix["rot_3"]] = -z * sg, -y * sg, x * sg, w * sg
    rest = sorted((int(p[7:]), i) for p, i in ix.items() if p.startswith("f_rest_"))
    if rest:
        m = len(rest) // 3  # coefficients per channel (channel-major)
        sign = np.tile(SH_SIGN[:m], 3)
        d[:, [i for _, i in rest]] *= sign


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ply")
    ap.add_argument("pc_root_or_meta", help="forward: data/stray/<id>_pc ; --undo: the _view.json")
    ap.add_argument("--undo", action="store_true")
    ap.add_argument("--margin", type=float, default=1.0, help="metres added around the LiDAR mesh box")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    props, d = read_ply(args.ply)
    ix = {p: i for i, p in enumerate(props)}
    stem = os.path.splitext(os.path.abspath(args.ply))[0]

    if args.undo:
        meta = json.load(open(args.pc_root_or_meta))
        c = np.array(meta["center_arkit"], dtype=np.float32)
        rz180(props, d, inverse=True)
        d[:, [ix["x"], ix["y"], ix["z"]]] += c
        out = args.out or stem + "_arkit.ply"
        write_ply(out, props, d)
        print(f"{len(d)} splats -> {out} (ARKit world)")
        return

    import open3d as o3d

    pc = os.path.abspath(args.pc_root_or_meta.rstrip("/"))
    rep = json.load(open(f"{pc}/derived/report.json"))
    T = np.array(rep["T_arkit_to_sim"])
    mesh = o3d.io.read_triangle_mesh(f"{pc}/derived/mesh_zup.ply")
    mesh.transform(np.linalg.inv(T))
    V = np.asarray(mesh.vertices)
    lo, hi = V.min(0) - args.margin, V.max(0) + args.margin
    X = d[:, [ix["x"], ix["y"], ix["z"]]]
    keep = np.all((X > lo) & (X < hi), axis=1)
    floor_y = float(np.linalg.inv(T)[1] @ [0, 0, 0, 1])  # sim z = 0 in ARKit y
    if rep.get("table_tops"):
        sx, sy = rep["table_tops"][0]["center_xy"]
        c = (np.linalg.inv(T) @ [sx, sy, 0, 1])[:3]
    else:
        c = np.array([(lo[0] + hi[0]) / 2, floor_y, (lo[2] + hi[2]) / 2])
    d = d[keep].copy()
    d[:, [ix["x"], ix["y"], ix["z"]]] -= c.astype(np.float32)
    rz180(props, d)
    out = args.out or stem + "_view.ply"
    write_ply(out, props, d)
    meta = {"source": os.path.abspath(args.ply), "center_arkit": c.round(6).tolist(), "floor_y_arkit": floor_y,
            "box_arkit": [lo.round(3).tolist(), hi.round(3).tolist()], "kept": int(keep.sum()), "total": len(keep),
            "transform": "p_file = Rz(180) (p_arkit - center_arkit); SuperSplat adds Rz(180) on load"}
    json.dump(meta, open(os.path.splitext(out)[0] + ".json", "w"), indent=1)
    print(f"kept {keep.sum()}/{len(keep)} splats ({keep.mean() * 100:.1f}%) in box {lo.round(2)}..{hi.round(2)}")
    print(f"centre (ARKit) {c.round(3)} -> origin; wrote {out} ({os.path.getsize(out) / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
