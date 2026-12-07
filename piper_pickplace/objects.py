"""Varied pick-and-place: object library, per-episode layouts, instructions and the USD-side changes.

Every episode picks one target from a fixed library of rigid objects (cubes, blocks, cylinders), colours it, and
places it with 0-2 distractors from the same library; the rest stay parked out of view on an invisible shelf. The
instruction names the target by colour and shape, and (colour, shape) is unique in the scene, so it is unambiguous.
Tray side/pose/colour and the plain table's colour vary too. A layout is plain JSON (``sample_layouts``), stored with
the recording, so the same episode can be re-created on the other background and in evaluation (``apply_layout``).

Recovery demos: with probability ``perturb_p`` an episode carries an approach error for the first grasp (offset beside
the object, or closing above it). The expert notices the miss (right away, after lifting, or mid-carry) and
regrasps; only the part from that moment on is used for training (tools/lerobot_dataset.py trims it), so the deliberate
error itself is never a training label.
"""

from __future__ import annotations

import math

import numpy as np

# ----------------------------------------------------------------------------- library
# shape "box": size = (dx, dy, dz); shape "cylinder": size = (radius, height), axis +Z. Spawned once, parked when unused.
OBJECTS = [
    {"name": "cube_s", "shape": "box", "size": (0.03, 0.03, 0.03), "noun": "cube"},
    {"name": "cube_m", "shape": "box", "size": (0.04, 0.04, 0.04), "noun": "cube"},
    {"name": "cube_l", "shape": "box", "size": (0.05, 0.05, 0.05), "noun": "cube"},
    {"name": "block_a", "shape": "box", "size": (0.06, 0.03, 0.03), "noun": "block"},
    {"name": "block_b", "shape": "box", "size": (0.08, 0.035, 0.03), "noun": "block"},
    {"name": "cyl_s", "shape": "cylinder", "size": (0.02, 0.05), "noun": "cylinder"},
    {"name": "cyl_t", "shape": "cylinder", "size": (0.0175, 0.07), "noun": "cylinder"},
]
OBJ_INDEX = {o["name"]: i for i, o in enumerate(OBJECTS)}
DENSITY = 600.0  # kg/m^3 (light wood / plastic); the P1 cube was 50 g

COLORS = {  # diffuse RGB (linear-ish, PreviewSurface)
    "red": (0.80, 0.08, 0.08),
    "green": (0.10, 0.55, 0.15),
    "blue": (0.10, 0.25, 0.80),
    "yellow": (0.90, 0.75, 0.10),
    "orange": (0.95, 0.40, 0.05),
    "purple": (0.45, 0.15, 0.60),
}
TRAY_COLORS = {"yellow": (0.90, 0.75, 0.10), "white": (0.85, 0.85, 0.82), "gray": (0.40, 0.40, 0.42),
               "blue": (0.35, 0.55, 0.85)}
TABLE_BASE = (0.55, 0.45, 0.35)  # P1 table colour; plain background only (the room's table is the 3DGS capture)

TEMPLATES = [
    "Put the {obj} in the {tray} tray.",
    "Pick up the {obj} and place it in the tray.",
    "Move the {obj} into the tray.",
    "Place the {obj} in the {tray} tray.",
]

# workspace (env frame, table top z = 0, PiPER base at the origin facing +X)
TRAY_HALF = (0.07, 0.05)
LAYOUT_RANGES = {
    # the captured room table is 47 cm wide: with the robot on its centre line (ROOM_Y_SHIFT) every footprint must
    # stay within |y| <= 0.2355; tray |y| + 0.071 (half-extent at 0.3 rad) <= 0.231, objects |y| + r <= 0.215
    "tray_x": (0.20, 0.30), "tray_abs_y": (0.13, 0.16), "tray_yaw": (-0.3, 0.3),
    "obj_x": (0.15, 0.36), "obj_y": (-0.21, 0.21), "obj_abs_y_max": 0.215,
    "obj_radius": (0.17, 0.38),  # distance from the base axis
    "tray_clear": 0.03,  # gap between an object's footprint and the tray's
    "target_gap": 0.06,  # finger clearance: target-distractor centre distance >= gap + r_target/2 + r_distractor
    "distractor_gap": 0.02,
    "n_distractors_p": (0.5, 0.25, 0.25),  # P(0), P(1), P(2)
    "perturb_p": 0.35,
    "perturb_kind_p": {"beside": 0.65, "high": 0.35},  # "yaw" (30-40 deg off) still grasped 12/12: dropped
    "notice_p": {"close": 0.5, "lift": 0.3, "carry": 0.2},
    "table_rgb_jitter": 0.12,
}
ROOM_Y_SHIFT = 0.0  # room.apply_room y_shift for the varied scene (P1/P3 used -0.05; see LAYOUT_RANGES)
SHELF = {"pos": (0.0, 3.0, -1.0), "size": (0.3, 1.6, 0.02)}  # invisible parking shelf, far outside every view


def footprint_radius(o: dict) -> float:
    if o["shape"] == "box":
        return 0.5 * math.hypot(o["size"][0], o["size"][1])
    return o["size"][0]


def height(o: dict) -> float:
    return o["size"][2] if o["shape"] == "box" else o["size"][1]


def mass(o: dict) -> float:
    vol = o["size"][0] * o["size"][1] * o["size"][2] if o["shape"] == "box" else math.pi * o["size"][0] ** 2 * o["size"][1]
    return float(np.clip(DENSITY * vol, 0.015, 0.08))


def park_pose(i: int) -> tuple[float, float, float]:
    x, y, z = SHELF["pos"]
    return (x, y - SHELF["size"][1] / 2 + 0.1 + 0.2 * i, z + SHELF["size"][2] / 2 + height(OBJECTS[i]) / 2 + 0.002)


def object_spec(name: str) -> dict:
    """Geometry the expert needs (shape, size); also stored per episode."""
    o = OBJECTS[OBJ_INDEX[name]]
    return {"name": name, "shape": o["shape"], "size": list(o["size"]), "noun": o["noun"]}


# ----------------------------------------------------------------------------- sampling
def _clear_of_tray(x, y, r, tray, gap):
    """Object disc (x, y, r) does not overlap the tray rectangle dilated by gap."""
    c, s = math.cos(tray["yaw"]), math.sin(tray["yaw"])
    dx, dy = x - tray["x"], y - tray["y"]
    u, v = c * dx + s * dy, -s * dx + c * dy
    qu = max(abs(u) - TRAY_HALF[0], 0.0)
    qv = max(abs(v) - TRAY_HALF[1], 0.0)
    return math.hypot(qu, qv) > r + gap


def _sample_pos(rng, r, tray, R=LAYOUT_RANGES, tries=200):
    for _ in range(tries):
        x, y = rng.uniform(*R["obj_x"]), rng.uniform(*R["obj_y"])
        if not (R["obj_radius"][0] <= math.hypot(x, y) <= R["obj_radius"][1]) or abs(y) + r > R["obj_abs_y_max"]:
            continue
        if _clear_of_tray(x, y, r, tray, R["tray_clear"]):
            return x, y
    return None


def sample_layout(rng: np.random.Generator, index: int, R: dict = LAYOUT_RANGES, perturb: bool = True) -> dict:
    """One episode: tray, target + distractors (pose, colour), table colour, instruction, recovery perturbation."""
    for _ in range(100):
        side = 1 if rng.random() < 0.5 else -1
        tray = {"x": float(rng.uniform(*R["tray_x"])), "y": float(side * rng.uniform(*R["tray_abs_y"])),
                "yaw": float(rng.uniform(*R["tray_yaw"]))}
        tray_color = str(rng.choice(list(TRAY_COLORS)))
        n_d = int(rng.choice(3, p=R["n_distractors_p"]))
        names = [o["name"] for o in OBJECTS]
        picked = [str(x) for x in rng.choice(names, size=1 + n_d, replace=False)]
        tgt = OBJECTS[OBJ_INDEX[picked[0]]]
        t_color = str(rng.choice([c for c in COLORS if c != tray_color]))
        used = {(t_color, tgt["noun"])}
        objs = []
        pos = _sample_pos(rng, footprint_radius(tgt), tray, R)
        if pos is None:
            continue
        objs.append({"name": tgt["name"], "x": pos[0], "y": pos[1], "yaw": float(rng.uniform(-math.pi, math.pi)),
                     "color": t_color, "role": "target"})
        for nm in picked[1:]:
            o = OBJECTS[OBJ_INDEX[nm]]
            col = str(rng.choice([c for c in COLORS if (c, o["noun"]) not in used]))
            used.add((col, o["noun"]))
            r = footprint_radius(o)
            for _ in range(200):
                p = _sample_pos(rng, r, tray, R)
                if p is None:
                    continue
                if math.hypot(p[0] - objs[0]["x"], p[1] - objs[0]["y"]) < R["target_gap"] + footprint_radius(tgt) / 2 + r:
                    continue
                if any(math.hypot(p[0] - q["x"], p[1] - q["y"]) < r + footprint_radius(OBJECTS[OBJ_INDEX[q["name"]]])
                       + R["distractor_gap"] for q in objs[1:]):
                    continue
                objs.append({"name": nm, "x": p[0], "y": p[1], "yaw": float(rng.uniform(-math.pi, math.pi)),
                             "color": col, "role": "distractor"})
                break
        if len(objs) == 1 + n_d:
            break
    else:
        raise RuntimeError("could not sample a layout")
    tpl = str(rng.choice(TEMPLATES))
    obj_words = f"{t_color} {tgt['noun']}"
    instruction = tpl.format(obj=obj_words, tray=tray_color)
    j = R["table_rgb_jitter"]
    table_rgb = [float(np.clip(c + rng.uniform(-j, j), 0.05, 0.95)) for c in TABLE_BASE]
    pert = None
    if perturb and rng.random() < R["perturb_p"]:
        kinds, p = zip(*R["perturb_kind_p"].items())
        kind = str(rng.choice(kinds, p=p))
        notices, pn = zip(*R["notice_p"].items())
        pert = {"kind": kind, "sign": float(rng.choice([-1.0, 1.0])), "u": float(rng.random()),
                "notice": str(rng.choice(notices, p=pn)), "carry_notice_s": float(rng.uniform(0.3, 0.9))}
    rd = lambda v: round(float(v), 5)  # noqa: E731
    for o in objs:
        for k in ("x", "y", "yaw"):
            o[k] = rd(o[k])
    return {"index": index, "target": tgt["name"], "objects": objs,
            "tray": {k: rd(v) for k, v in tray.items()} | {"color": tray_color},
            "table_rgb": [rd(c) for c in table_rgb], "instruction": instruction, "template": tpl,
            "perturb": pert}


def sample_layouts(n: int, seed: int, domain: bool = True, perturb: bool = True) -> list[dict]:
    """Layouts + lighting/camera samples (piper_pickplace.domain_randomization) for ``n`` episodes. Recording uses seed 0, evaluation others."""
    from .domain_randomization import sample_domain

    rng = np.random.default_rng([seed, 7])
    rng_dom = np.random.default_rng([seed, 1])
    out = []
    for i in range(n):
        lay = sample_layout(rng, i, perturb=perturb)
        lay["seed"] = seed
        lay["domain"] = sample_domain(rng_dom) if domain else None
        out.append(lay)
    return out


# ----------------------------------------------------------------------------- Isaac side
def tray_offset(lay: dict) -> list[float]:
    """Tray (dx, dy, dyaw) from env_cfg.TRAY_INIT, the parametrization of mdp.reset_from_placement."""
    from . import env_cfg as C

    return [lay["tray"]["x"] - C.TRAY_INIT[0], lay["tray"]["y"] - C.TRAY_INIT[1], lay["tray"]["yaw"]]


def _set_diffuse(stage, root_path: str, rgb) -> int:
    from pxr import Gf, Usd, UsdShade

    n = 0
    for prim in Usd.PrimRange(stage.GetPrimAtPath(root_path)):
        if prim.IsA(UsdShade.Shader):
            inp = UsdShade.Shader(prim).GetInput("diffuseColor")
            if inp:
                inp.Set(Gf.Vec3f(*[float(c) for c in rgb]))
                n += 1
    return n


def apply_layout(env, lay: dict, plain: bool = True) -> None:
    """Before ``env.reset()``: set what the reset event reads (poses), show/hide and colour the objects, colour the
    tray and (plain background) the table. Then the reset event places everything and the cameras re-render."""
    import torch
    from pxr import UsdGeom

    import omni.usd

    stage = omni.usd.get_context().get_stage()
    ns = "/World/envs/env_0"
    active = {o["name"]: o for o in lay["objects"]}
    env.r2s2r_layout = lay
    env.r2s2r_target = "obj_" + lay["target"]
    env.r2s2r_placement = {"tray": torch.tensor([tray_offset(lay)], dtype=torch.float32)}
    for i, o in enumerate(OBJECTS):
        path = f"{ns}/Obj_{o['name']}"
        img = UsdGeom.Imageable(stage.GetPrimAtPath(path))
        if o["name"] in active:
            img.MakeVisible()
            _set_diffuse(stage, path, COLORS[active[o["name"]]["color"]])
        else:
            img.MakeInvisible()
    _set_diffuse(stage, f"{ns}/Tray", TRAY_COLORS[lay["tray"]["color"]])
    if plain:
        _set_diffuse(stage, f"{ns}/Table", lay["table_rgb"])
