"""Build the P2/G1 figures for docs/learning_guide.html (docs/img/p2_*.jpg, g1_*.jpg).

    ~/dev/isaacsim/env_isaacsim/bin/python tools/figures/make_room_capture_images.py [--before washed_out.jpg]

Inputs: the Stray capture report images, the 3DGRUT eval/check panels, runs/g1_room and runs/p1_g2 episode videos.
--before: a 1280x480 grid (2 rows of 4 tiles, 320x240) whose bottom-left fixed|wrist pair shows the washed-out
robot before the exposure fix (it came from a throwaway run; g1_exposure.jpg is skipped without it).
"""
import argparse
import os

import imageio
import numpy as np
from PIL import Image

R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + "/"
OUT = R + "docs/img/"
ap = argparse.ArgumentParser()
ap.add_argument("--before", default=None)
args = ap.parse_args()
BASE = R + "runs/3dgrut/231d_3dgut_mcmc/231d19a661_gs-2711_163036/usd/"
M1 = R + "runs/3dgrut/231d_3dgut_mcmc_depth_m1/231d19a661_gs-2711_214831/usd/"
GAP, BG = 8, (255, 255, 255)


def grid(rows, gap=GAP):
    """rows: list of lists of PIL images (same size within a row)."""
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


def save(im, name, width=None):
    if width and im.width > width:
        im = im.resize((width, round(im.height * width / im.width)), Image.LANCZOS)
    im.save(OUT + name, quality=85, optimize=True)
    print(name, im.size)


up = lambda t: t.rotate(-90, expand=True)  # dataset frames are stored sideways; clockwise = upright

# 1. what the iPhone records: photo | LiDAR depth | confidence
save(Image.open(R + "data/stray/231d19a661_pc/derived/depth_vs_rgb.jpg").convert("RGB"), "p2_capture.jpg", 1440)
# 2. LiDAR TSDF mesh from above with the detected table top
save(Image.open(R + "data/stray/231d19a661_pc/derived/overview.jpg").convert("RGB"), "p2_lidar_mesh.jpg", 900)
# 3. depth supervision: columns photo/LiDAR, baseline, depth+margin1 ; rows RGB, depth
ev = Image.open(R + "runs/3dgrut/eval_231d_depth_m1/view_04.jpg").convert("RGB")
tw, th = ev.width // 4, ev.height // 2
tile = lambda c, r: up(ev.crop((c * tw, r * th, (c + 1) * tw, (r + 1) * th)))
save(grid([[tile(c, 0) for c in (0, 1, 3)], [tile(c, 1) for c in (0, 1, 3)]]), "p2_depth_compare.jpg", 1080)
# 4. off-trajectory overview: baseline vs depth
ov = [Image.open(p + "check_all_0/overview_table_cube.jpg").convert("RGB") for p in (BASE, M1)]
save(grid([ov]), "p2_overview_compare.jpg", 1440)
# 5. photo | Isaac | 3DGRUT for one test view
ck = Image.open(M1 + "check_all_10/view_12.jpg").convert("RGB")
w3 = ck.width // 3
save(grid([[up(ck.crop((i * w3, 0, (i + 1) * w3, ck.height))) for i in range(3)]]), "p2_isaac_vs_photo.jpg", 1260)

# G1 videos: each frame is fixed | wrist, 640x480 each
g1 = np.stack([f for f in imageio.get_reader(R + "runs/g1_room/episode_000.mp4")])  # list() trips on len=inf
p1 = np.stack([f for f in imageio.get_reader(R + "runs/p1_g2/episode_000.mp4")])
half = lambda f, k: Image.fromarray(f[:, k * 640:(k + 1) * 640])
# 6. one episode in the room: 4 moments x (fixed, wrist)
idx = [0, 34, 68, 103]
save(grid([[half(g1[i], 0) for i in idx], [half(g1[i], 1) for i in idx]]), "g1_sequence.jpg", 1440)
# 7. same moment, plain P1 vs room
save(grid([[half(p1[34], 0), half(p1[34], 1)], [half(g1[34], 0), half(g1[34], 1)]]), "g1_vs_p1.jpg", 1080)
# 8. exposure gotcha: before (robot washed out) vs after
if args.before:
    ends = Image.open(args.before).convert("RGB")
    before = [ends.crop((0, 240, 320, 480)), ends.crop((320, 240, 640, 480))]
    after = [half(g1[0], k).resize((320, 240), Image.LANCZOS) for k in (0, 1)]
    save(grid([before, after]), "g1_exposure.jpg")
