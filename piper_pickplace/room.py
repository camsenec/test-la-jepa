"""P2/G1: put the P1 work cell on the captured table (3DGS background + invisible collision layer).

The P1 env frame is kept unchanged (z=0 = table top, PiPER base at the origin facing +X), so the cell layout ranges,
cameras, expert and seed value are identical to the plain scene (P5 compares the two backgrounds). The sampled
placements did not match the P1 run with the same seed, though (docs/04_robot_in_captured_room.md). The room is moved into that frame
instead:

- Visual: room.usda from tools/room_capture/splat_to_isaac.py (3DGS in the "sim" frame: Z-up, floor z=0), referenced once at
  /World/Room with the pose that maps the detected table top onto the env frame.
- Geometry: invisible colliders, a slab for the table top (size/yaw from the LiDAR plane fit in report.json) and a
  floor. They match the splat surfaces to about 1 mm (docs/03_room_capture_3dgs.md, G1 section).
- The robot sits on the table's long axis, `edge_margin` in from one end, facing the other end; the table
  centre line is offset by `y_shift` so the P1 cube/tray ranges stay on the 0.47 m wide top.
"""

import json
import math

import numpy as np

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.sim import RigidBodyMaterialCfg

SLAB = 0.03  # collider thickness below the table top [m]
# The splat must be seen through an identity exposure (its colours are trained radiance), but the P1 cameras use
# Kit's default physical exposure (fStop 5, time 0.02 s, responsivity 1.1027). The lit assets (robot, cube, tray)
# keep their P1 look when every light source is scaled by the same factor, including RTX's constant ambient term
# (/rtx/sceneDb/ambientLightIntensity, which otherwise washes the image out). Measured on the plain P1 scene:
# identity exposure + this scale reproduces the default-exposure images at 40.6 dB (fixed) / 45.0 dB (wrist).
P1_EXPOSURE = 0.02 * 1.1026709079742432 / 5.0**2


def table_frame(report_json: str, end: int = -1, edge_margin: float = 0.08, y_shift: float = -0.05):
    """Robot base pose on the detected table top, in the room ("sim") frame.

    Returns (base_xyz, yaw, table) where yaw is the env +X direction in the sim frame and table holds the top's
    length L (along env X), width W, height z, and the top centre in env coordinates.
    end = -1 puts the robot at the table end with the smaller coordinate along the long axis, facing the other.
    """
    rep = json.load(open(report_json))
    tt = rep["table_tops"][0]
    C = np.asarray(tt["corners"], float)
    edges = [C[(k + 1) % 4] - C[k] for k in range(4)]
    u = max(edges, key=np.linalg.norm)
    u = u / np.linalg.norm(u)
    if u[np.argmax(np.abs(u))] < 0:
        u = -u  # deterministic sign: the dominant component positive
    u = u * (-end)  # env +X points from the robot's end towards the other end
    v = np.array([-u[1], u[0]])
    L, W = sorted(tt["size"])[::-1]
    c = np.asarray(tt["center_xy"], float)
    base_xy = c - u * (L / 2 - edge_margin) - v * y_shift
    yaw = math.atan2(u[1], u[0])
    table = {"L": L, "W": W, "z": tt["z"], "center_env": (L / 2 - edge_margin, y_shift)}
    return np.array([*base_xy, tt["z"]]), yaw, table


def _quat_z(yaw: float) -> tuple[float, float, float, float]:
    return (0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2))  # xyzw


def apply_room(env_cfg, room_usda: str, report_json: str, end: int = -1, edge_margin: float = 0.08,
               y_shift: float = -0.05) -> dict:
    """Swap the P1 plain table/ground for the captured room. Returns the layout (for logging)."""
    base, yaw, table = table_frame(report_json, end, edge_margin, y_shift)
    # env <- sim: p_env = Rz(-yaw) (p_sim - base)
    cy, sy = math.cos(-yaw), math.sin(-yaw)
    t = -np.array([cy * base[0] - sy * base[1], sy * base[0] + cy * base[1], base[2]])
    scene = env_cfg.scene
    scene.table = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/TableCollider",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(*table["center_env"], -SLAB / 2)),
        spawn=sim_utils.CuboidCfg(
            size=(table["L"], table["W"], SLAB),
            visible=False,
            collision_props=sim_utils.UsdPhysicsCollisionCfg(),
            physics_material=RigidBodyMaterialCfg(static_friction=0.8, dynamic_friction=0.6),
        ),
    )
    scene.plane = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/FloorCollider",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, -table["z"] - 0.05)),
        spawn=sim_utils.CuboidCfg(
            size=(6.0, 6.0, 0.1),
            visible=False,
            collision_props=sim_utils.UsdPhysicsCollisionCfg(),
            physics_material=RigidBodyMaterialCfg(static_friction=0.8, dynamic_friction=0.6),
        ),
    )
    scene.room = AssetBaseCfg(
        prim_path="/World/Room",
        init_state=AssetBaseCfg.InitialStateCfg(pos=tuple(float(x) for x in t), rot=_quat_z(-yaw)),
        spawn=sim_utils.UsdFileCfg(usd_path=room_usda),
    )
    scene.dome.spawn.intensity *= P1_EXPOSURE
    scene.sun.spawn.intensity *= P1_EXPOSURE
    return {"room_usda": room_usda, "end": end, "light_scale": P1_EXPOSURE, "edge_margin": edge_margin, "y_shift": y_shift,
            "base_in_sim": [round(float(x), 4) for x in base], "yaw_deg": round(math.degrees(yaw), 2),
            "table": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in table.items()}}


ROOM_KIT_ARGS = ("--enable omni.rtx.spg --enable omni.usd.schema.usd_particle_field "
                 "--enable isaacsim.replicator.nurec_utils --/renderer/multiGpu/enabled=false")


def setup_room_rendering(env) -> dict:
    """After the env exists: NuRec render settings for the stage and identity exposure on every camera."""
    import omni.usd
    from pxr import UsdGeom
    from isaacsim.replicator.nurec_utils.render import ensure_identity_exposure
    from isaacsim.replicator.nurec_utils.rendering_setup import setup_for_rendering

    import carb

    stage = omni.usd.get_context().get_stage()
    ok = setup_for_rendering(stage)
    st = carb.settings.get_settings()
    amb = st.get("/rtx/sceneDb/ambientLightIntensity")
    st.set("/rtx/sceneDb/ambientLightIntensity", amb * P1_EXPOSURE)
    fixed = {}
    for prim in stage.Traverse():
        if prim.IsA(UsdGeom.Camera) and "/envs/" in str(prim.GetPath()):
            fixed[str(prim.GetPath())] = ensure_identity_exposure(stage, str(prim.GetPath()))
    return {"setup_for_rendering": str(ok), "ambient_light": [amb, amb * P1_EXPOSURE], "exposure_fixed": fixed}
