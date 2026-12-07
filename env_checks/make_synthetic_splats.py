"""Generate a synthetic 3DGS PLY (room shell) to stress-test Gaussian rendering.

Not a reconstruction: splats tile the floor, four walls and ceiling of a box room
with a procedural checker pattern so images are easy to eyeball. Format is the
standard 3DGS PLY (x,y,z,nx,ny,nz,f_dc_*,f_rest_*,opacity,scale_*,rot_*), SH degree 3.

Usage: python make_synthetic_splats.py --n 1000000 --out splats_1m.ply
"""

import argparse

import numpy as np

C0 = 0.28209479177387814  # SH DC basis constant


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--half", type=float, default=1.5, help="room half-width [m]")
    ap.add_argument("--height", type=float, default=2.5)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    h, H = a.half, a.height

    # surfaces: (name, area, sampler) -> points + local tangent scale axes
    faces = [
        ("floor", (2 * h) ** 2),
        ("ceil", (2 * h) ** 2),
        ("x+", 2 * h * H),
        ("x-", 2 * h * H),
        ("y+", 2 * h * H),
        ("y-", 2 * h * H),
    ]
    total = sum(f[1] for f in faces)
    pos, scl = [], []
    spacing = np.sqrt(total / a.n)
    s_t = np.log(spacing * 0.8)  # tangent sigma
    s_n = np.log(spacing * 0.08)  # thin along the normal
    for name, area in faces:
        k = int(round(a.n * area / total))
        u = rng.uniform(-h, h, k)
        v = rng.uniform(0, H, k) if name not in ("floor", "ceil") else rng.uniform(-h, h, k)
        if name == "floor":
            p = np.stack([u, v, np.full(k, 0.0)], 1); s = (s_t, s_t, s_n)
        elif name == "ceil":
            p = np.stack([u, v, np.full(k, H)], 1); s = (s_t, s_t, s_n)
        elif name == "x+":
            p = np.stack([np.full(k, h), u, v], 1); s = (s_n, s_t, s_t)
        elif name == "x-":
            p = np.stack([np.full(k, -h), u, v], 1); s = (s_n, s_t, s_t)
        elif name == "y+":
            p = np.stack([u, np.full(k, h), v], 1); s = (s_t, s_n, s_t)
        else:
            p = np.stack([u, np.full(k, -h), v], 1); s = (s_t, s_n, s_t)
        pos.append(p)
        scl.append(np.tile(np.array(s, np.float32), (k, 1)))
    pos = np.concatenate(pos).astype(np.float32)
    scl = np.concatenate(scl).astype(np.float32)
    n = len(pos)

    # checker (0.25 m) with per-face tint + noise
    chk = (np.floor(pos[:, 0] / 0.25) + np.floor(pos[:, 1] / 0.25) + np.floor(pos[:, 2] / 0.25)) % 2
    base = np.where(chk[:, None] > 0, [0.75, 0.72, 0.65], [0.35, 0.38, 0.45])
    base = base + rng.normal(0, 0.03, (n, 3))
    base[pos[:, 2] < 1e-6] *= [0.9, 0.8, 0.7]  # warmer floor
    f_dc = ((np.clip(base, 0, 1) - 0.5) / C0).astype(np.float32)

    props = (
        ["x", "y", "z", "nx", "ny", "nz"]
        + [f"f_dc_{i}" for i in range(3)]
        + [f"f_rest_{i}" for i in range(45)]
        + ["opacity"]
        + [f"scale_{i}" for i in range(3)]
        + [f"rot_{i}" for i in range(4)]
    )
    data = np.zeros((n, len(props)), np.float32)
    data[:, 0:3] = pos
    data[:, 6:9] = f_dc
    data[:, 54] = 4.0  # logit -> ~0.98 opacity
    data[:, 55:58] = scl
    data[:, 58] = 1.0  # quaternion w (identity)
    header = "ply\nformat binary_little_endian 1.0\nelement vertex %d\n" % n
    header += "".join(f"property float {p}\n" for p in props) + "end_header\n"
    with open(a.out, "wb") as f:
        f.write(header.encode())
        f.write(data.tobytes())
    print(f"wrote {n} splats ({data.nbytes / 1e6:.0f} MB) -> {a.out}")


if __name__ == "__main__":
    main()
