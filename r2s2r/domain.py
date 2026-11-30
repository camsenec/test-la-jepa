"""P3 randomization of what the cameras see: lighting (direction, intensity) and camera poses.

Values are sampled per episode with numpy (``sample_domain``) and stored next to the placement, so the same
episode can be re-rendered exactly on the other background (P5) and in replay/evaluation (``apply_domain``).
The 3DGS room is not lit by these lights (its colours are baked radiance); only the robot, cube and tray are.

Ranges (``DOMAIN_RANGES``):
- dome light intensity x U(0.5, 1.5), sun (distant light) intensity x U(0.3, 1.5)
- sun direction: tilt from straight down U(10, 55) deg, azimuth U(-180, 180) deg (P1 default: 42 deg / 130 deg)
- fixed camera: eye and look-at target each +-2 cm per axis (about +-2 deg of view direction)
- wrist camera mount: +-4 mm per axis, +-2 deg about each camera axis
"""

from __future__ import annotations

import math

import numpy as np

DOMAIN_RANGES = {
    "dome_scale": (0.5, 1.5),
    "sun_scale": (0.3, 1.5),
    "sun_tilt_deg": (10.0, 55.0),
    "sun_az_deg": (-180.0, 180.0),
    "fixed_eye_m": 0.02,
    "fixed_target_m": 0.02,
    "wrist_pos_m": 0.004,
    "wrist_rot_deg": 2.0,
}
FIXED_CAM_TARGET = (0.22, 0.0, 0.05)  # nominal look-at point of the fixed camera (env_cfg.FIXED_CAM_ROT)


def sample_placements(n: int, seed: int, domain: bool) -> list[dict]:
    """Per-episode layouts (cube/tray offsets from the P1 defaults, same ranges as the random reset events) and,
    with ``domain``, lighting/camera samples. Used by the recorder and the policy evaluation (other seeds)."""
    from . import env_cfg as C

    rng = np.random.default_rng(seed)
    rng_dom = np.random.default_rng([seed, 1])  # separate stream: the layouts stay those of domain=False
    out = []
    for i in range(n):
        p = {"index": i, "seed": seed}
        for key, rng_cfg, init in (("cube", C.CUBE_POSE_RANGE, C.CUBE_INIT), ("tray", C.TRAY_POSE_RANGE, C.TRAY_INIT)):
            off = [float(rng.uniform(*rng_cfg[k])) for k in ("x", "y", "yaw")]
            p[key] = {"offset": [round(v, 6) for v in off],
                      "pose": [round(init[0] + off[0], 6), round(init[1] + off[1], 6), round(init[2], 6),
                               round(off[2], 6)]}  # x, y, z, yaw in the env frame
        p["domain"] = sample_domain(rng_dom) if domain else None
        out.append(p)
    return out


def sample_domain(rng: np.random.Generator, r: dict = DOMAIN_RANGES) -> dict:
    u = lambda lo, hi, n=None: rng.uniform(lo, hi, n)  # noqa: E731
    rd = lambda x: [round(float(v), 6) for v in np.atleast_1d(x)]  # noqa: E731
    return {
        "dome_scale": rd(u(*r["dome_scale"]))[0],
        "sun_scale": rd(u(*r["sun_scale"]))[0],
        "sun_tilt_deg": rd(u(*r["sun_tilt_deg"]))[0],
        "sun_az_deg": rd(u(*r["sun_az_deg"]))[0],
        "fixed_eye_d": rd(u(-r["fixed_eye_m"], r["fixed_eye_m"], 3)),
        "fixed_target_d": rd(u(-r["fixed_target_m"], r["fixed_target_m"], 3)),
        "wrist_pos_d": rd(u(-r["wrist_pos_m"], r["wrist_pos_m"], 3)),
        "wrist_rot_d_deg": rd(u(-r["wrist_rot_deg"], r["wrist_rot_deg"], 3)),
    }


# ----------------------------------------------------------------------------- quaternion helpers (xyzw)
def _qmul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz)


def _qaxis(axis, ang):
    s = math.sin(ang / 2)
    return (axis[0] * s, axis[1] * s, axis[2] * s, math.cos(ang / 2))


def sun_quat(tilt_deg: float, az_deg: float):
    """DistantLight orientation whose -Z (direction of travel) is tilted ``tilt`` from straight down, towards ``az``."""
    return _qmul(_qaxis((0, 0, 1), math.radians(az_deg)), _qaxis((0, 1, 0), -math.radians(tilt_deg)))


def camera_poses(d: dict | None) -> dict:
    """Local camera poses (pos, quat xyzw, OpenGL convention) for a domain sample; None = the nominal cfg poses."""
    from . import env_cfg as C

    if d is None:
        return {"fixed": (tuple(C.FIXED_CAM_POS), tuple(C.FIXED_CAM_ROT)), "wrist": ((0.0, 0.0, 0.0), tuple(C.WRIST_CAM_ROT))}
    eye = np.asarray(C.FIXED_CAM_POS) + d["fixed_eye_d"]
    target = np.asarray(FIXED_CAM_TARGET) + d["fixed_target_d"]
    q = C.WRIST_CAM_ROT
    for k, axis in enumerate(((1, 0, 0), (0, 1, 0), (0, 0, 1))):  # small rotations about the camera's own axes
        q = _qmul(q, _qaxis(axis, math.radians(d["wrist_rot_d_deg"][k])))
    return {"fixed": (tuple(float(v) for v in eye), tuple(C.look_at_opengl(eye, target))),
            "wrist": (tuple(float(v) for v in d["wrist_pos_d"]), tuple(float(v) for v in q))}


def apply_domain(env, d: dict | None) -> dict:
    """Set lights and camera poses of env 0 before ``env.reset()`` (the reset re-renders). Returns applied values."""
    import torch
    import warp as wp
    from pxr import Gf

    import omni.usd

    stage = omni.usd.get_context().get_stage()
    sc = env.cfg.scene
    base_dome, base_sun = sc.dome.spawn.intensity, sc.sun.spawn.intensity  # already scaled for the room exposure
    if d is None:
        dome_i, sun_i, sun_q = base_dome, base_sun, tuple(sc.sun.init_state.rot)
    else:
        dome_i, sun_i = base_dome * d["dome_scale"], base_sun * d["sun_scale"]
        sun_q = sun_quat(d["sun_tilt_deg"], d["sun_az_deg"])
    stage.GetPrimAtPath(sc.dome.prim_path).GetAttribute("inputs:intensity").Set(float(dome_i))
    sun = stage.GetPrimAtPath(sc.sun.prim_path)
    sun.GetAttribute("inputs:intensity").Set(float(sun_i))
    orient = sun.GetAttribute("xformOp:orient")
    quat_t = Gf.Quatd if "d" in str(orient.GetTypeName())[-1:] else Gf.Quatf
    orient.Set(quat_t(float(sun_q[3]), float(sun_q[0]), float(sun_q[1]), float(sun_q[2])))

    poses = camera_poses(d)
    for k in ("fixed", "wrist"):
        cam = env.scene[f"cam_{k}"]
        pos, quat = poses[k]
        t = torch.tensor([pos], dtype=torch.float32, device=env.device)
        q = torch.tensor([quat], dtype=torch.float32, device=env.device)
        cam._view.set_local_poses(wp.from_torch(t, dtype=wp.vec3f), wp.from_torch(q, dtype=wp.vec4f))
    return {"dome_intensity": round(float(dome_i), 6), "sun_intensity": round(float(sun_i), 6),
            "sun_quat_xyzw": [round(float(v), 6) for v in sun_q],
            "cam_local_opengl": {k: {"pos": [round(v, 6) for v in p], "quat_xyzw": [round(v, 6) for v in q]}
                                 for k, (p, q) in poses.items()}}
