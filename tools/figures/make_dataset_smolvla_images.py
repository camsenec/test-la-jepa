"""Build the P3/P4 figures for docs/learning_guide.html (docs/img/p3_*.jpg, p4_*.jpg).

    ~/dev/isaacsim/env_isaacsim/bin/python tools/figures/make_dataset_smolvla_images.py

Inputs: runs/p3/bulk_plain_raw (randomized lighting/cameras) and the P4 evaluation videos in runs/p4/eval_15k_*.
p4_room_regrasp.jpg shows the 3DGS room (the home interior): keep it out of anything shared without asking.
"""
import os

import imageio.v2 as iio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + "/"
OUT = R + "docs/img/"
GAP, BG = 6, (255, 255, 255)
try:
    FONT = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 18)
except OSError:
    FONT = ImageFont.load_default()


def grid(rows, gap=GAP):
    W = max(sum(t.width for t in r) + gap * (len(r) - 1) for r in rows)
    H = sum(max(t.height for t in r) for r in rows) + gap * (len(rows) - 1)
    out = Image.new("RGB", (W, H), BG)
    y = 0
    for r in rows:
        x = 0
        for t in r:
            out.paste(t, (x, y))
            x += t.width + gap
        y += max(t.height for t in r) + gap
    return out


def label(im, text):
    im = im.copy()
    d = ImageDraw.Draw(im)
    x0, y0, x1, y1 = d.textbbox((8, 6), text, font=FONT)
    d.rectangle((x0 - 4, y0 - 3, x1 + 4, y1 + 3), fill=(0, 0, 0))
    d.text((8, 6), text, fill=(255, 255, 255), font=FONT)
    return im


# P3: six episodes of the bulk recording at the grasp, each with its own lighting and camera sample
raw = R + "runs/p3/bulk_plain_raw/"
pairs = []
for ep in (0, 1, 2, 3, 4, 5):
    d = f"{raw}ep_{ep:06d}/"
    t = 45
    pairs.append([Image.open(f"{d}{cam}/{t:06d}.png").convert("RGB").resize((320, 240), Image.BILINEAR)
                  for cam in ("fixed", "wrist")])
rows = [pairs[i] + pairs[i + 1] for i in (0, 2, 4)]
grid(rows).save(OUT + "domain_randomization.jpg", quality=88)


# P4: rollouts of the 15k checkpoint (video frames are fixed | wrist at 320x240 each)
def rollout(video, ts, out, with_wrist=True):
    r = iio.get_reader(video)
    n = r.count_frames()
    ts = [min(t, n - 1) for t in ts]
    fr = {t: r.get_data(t) for t in sorted(set(ts))}
    top = [label(Image.fromarray(fr[t][:, :320]), f"{t / 15:.1f} s") for t in ts]
    rows = [top]
    if with_wrist:
        rows.append([Image.fromarray(fr[t][:, 320:]) for t in ts])
    grid(rows).save(OUT + out, quality=88)


rollout(R + "runs/p4/eval_15k_plain/ep_001_ok.mp4", [0, 30, 50, 75, 104], "smolvla_rollout_success.jpg")
rollout(R + "runs/p4/eval_15k_plain/ep_002_timeout.mp4", [0, 30, 50, 90, 299], "smolvla_rollout_failure.jpg")
rollout(R + "runs/p4/eval_15k_room/ep_003_ok.mp4", [17, 51, 102, 136, 187], "p4_room_regrasp.jpg")
print("wrote", [f for f in sorted(os.listdir(OUT)) if f.startswith(("p3_", "p4_"))])
