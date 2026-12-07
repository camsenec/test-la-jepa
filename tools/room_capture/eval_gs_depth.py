"""Compare 3DGRUT checkpoints on the held-out views: image PSNR and rendered depth vs the LiDAR depth maps.

    cd third_party/3dgrut && source .venv/bin/activate
    python ../../tools/room_capture/eval_gs_depth.py --data ../../data/stray/<id>_gs --out ../../runs/3dgrut/eval_<id> \
        base=<run_a>/ckpt_last.pt depth=<run_b>/ckpt_last.pt

Needs the dataset patch (patches/3dgrut_depth_loss.patch) and depths_2/ from tools/room_capture/make_gs_dataset.py.
Depth metrics use only pixels with LiDAR depth (high confidence, edges removed), on the test split (every 8th view).
  z      = pred_dist * ray_dir.z            (what the depth loss trains; floaters in front pull it short)
  z_norm = z / pred_opacity                 (expected depth of what is there, independent of total opacity)
  front  = share of pixels whose z is > max(5 cm, 5 %) in front of the LiDAR surface (fog / floaters)
--downsample N renders all checkpoints at the same resolution (to compare models trained at different ones).
Writes <out>/metrics.json and, per view in --show, <out>/view_XX.jpg: photo | renders | LiDAR depth | rendered
depths (same colour scale). The images show the capture: keep them local.
"""

import argparse
import json
import os

import numpy as np
import torch
from PIL import Image

import threedgrut.datasets as datasets
from threedgrut.model.model import MixtureOfGaussians
from threedgrut.utils.render import apply_background

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--show", default="4,12,14,24", help="test indices to save as images")
ap.add_argument("--downsample", type=int, default=None,
                help="evaluate every checkpoint at this dataset.downsample_factor (default: each checkpoint's own)")
ap.add_argument("--save_renders", action="store_true",
                help="also write every test render to <out>/<name>/renders/<idx:05d>.png (full size)")
ap.add_argument("ckpts", nargs="+", help="name=path/to/ckpt.pt")
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
show = [int(s) for s in args.show.split(",")] if args.show else []


def turbo(z, lo=0.3, hi=2.5):
    import matplotlib

    c = matplotlib.colormaps["turbo"](np.clip((z - lo) / (hi - lo), 0, 1))[..., :3]
    c[~np.isfinite(z) | (z <= 0)] = 0
    return (c * 255).astype(np.uint8)


results, panels = {}, {}
for spec in args.ckpts:
    name, path = spec.split("=", 1)
    ckpt = torch.load(path, weights_only=False)
    conf = ckpt["config"]
    conf.path = os.path.abspath(args.data)
    if args.downsample:
        conf.dataset.downsample_factor = args.downsample
    model = MixtureOfGaussians(conf)
    model.init_from_checkpoint(ckpt, setup_optimizer=False)
    model.build_acc()
    dataset = datasets.make_test(name=conf.dataset.type, config=conf)
    loader = torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)
    acc = {k: [] for k in ("psnr", "mae", "mae_norm", "med", "within2cm", "within5cm", "front", "opacity")}
    for i, batch in enumerate(loader):
        gb = dataset.get_gpu_batch_with_intrinsics(batch)
        with torch.no_grad():
            out = model(gb)
            out = apply_background(model.background, out, gb, training=False)
        rgb = out["pred_features"][0].clamp(0, 1)
        if args.save_renders:
            os.makedirs(f"{args.out}/{name}/renders", exist_ok=True)
            Image.fromarray((rgb.cpu().numpy() * 255).round().astype(np.uint8)).save(f"{args.out}/{name}/renders/{i:05d}.png")
        acc["psnr"].append(float(-10 * torch.log10(torch.mean((rgb - gb.rgb_gt[0]) ** 2))))
        z = (out["pred_dist"] * gb.rays_dir[..., 2:3])[0, ..., 0]
        op = out["pred_opacity"][0, ..., 0]
        zn = z / op.clamp_min(1e-3)
        g = gb.depth_gt[0, ..., 0] if gb.depth_gt is not None else None
        if g is not None and (v := g > 0).any():
            e, en = (z - g)[v].abs(), (zn - g)[v].abs()
            acc["mae"].append(float(e.mean()))
            acc["mae_norm"].append(float(en.mean()))
            acc["med"].append(float(e.median()))
            acc["within2cm"].append(float((e < 0.02).float().mean()))
            acc["within5cm"].append(float((e < 0.05).float().mean()))
            acc["front"].append(float((z[v] < g[v] - torch.clamp(0.05 * g[v], min=0.05)).float().mean()))
            acc["opacity"].append(float(op[v].mean()))
        if i in show:
            panels.setdefault(i, {"photo": (gb.rgb_gt[0].cpu().numpy() * 255).astype(np.uint8),
                                  "lidar": turbo(g.cpu().numpy()) if g is not None else None})
            panels[i][name] = ((rgb.cpu().numpy() * 255).astype(np.uint8), turbo(z.cpu().numpy()))
    results[name] = {"checkpoint": path, "downsample": conf.dataset.downsample_factor, "views": len(acc["psnr"]),
                     **{k: round(float(np.mean(v)), 4) for k, v in acc.items() if v},
                     "per_view_mae": [round(x, 4) for x in acc["mae"]]}
    print(name, {k: v for k, v in results[name].items() if k != "per_view_mae"}, flush=True)
    del model, ckpt
    torch.cuda.empty_cache()

json.dump(results, open(f"{args.out}/metrics.json", "w"), indent=1)
names = [s.split("=", 1)[0] for s in args.ckpts]
for i, p in panels.items():
    top = np.hstack([p["photo"]] + [p[n][0] for n in names])
    bot = np.hstack([p["lidar"]] + [p[n][1] for n in names])
    Image.fromarray(np.vstack([top, bot])).resize((top.shape[1] // 2, top.shape[0])).save(f"{args.out}/view_{i:02d}.jpg")
print("wrote", args.out)
