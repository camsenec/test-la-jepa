"""P1 work cell: PiPER on a plain table, red cube -> yellow tray, fixed + wrist RGB.

World frame per env: z=0 is the table top, PiPER base at the origin facing +X.
Control 15 Hz (dt 1/120 s, decimation 8); cameras render once per control step.
Action (7): 6 absolute arm joint targets [rad] + gripper width [m] (data contract, PDF Step 8).
"""

import math

import numpy as np

import isaaclab.envs.mdp as base_mdp
import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import CameraCfg
from isaaclab.sim import RigidBodyMaterialCfg
from isaaclab.utils import configclass
from isaaclab_physx.physics import PhysxCfg
from isaaclab_physx.sim.schemas import PhysxRigidBodyCfg

from . import mdp, piper

TABLE_H = 0.75
CUBE_SIZE = 0.04
TRAY_SIZE = (0.14, 0.10, 0.01)
CUBE_INIT = (0.26, 0.07, CUBE_SIZE / 2)
TRAY_INIT = (0.25, -0.17, TRAY_SIZE[2] / 2)
CAM_RES = (640, 480)  # (W, H)
# Reset randomization: offsets from CUBE_INIT / TRAY_INIT (x, y [m], yaw [rad]). The two ranges never overlap.
CUBE_POSE_RANGE = {"x": (-0.06, 0.06), "y": (-0.06, 0.07), "yaw": (-math.pi / 4, math.pi / 4)}
TRAY_POSE_RANGE = {"x": (-0.04, 0.04), "y": (-0.03, 0.03), "yaw": (-0.3, 0.3)}


def _quat_xyzw_from_matrix(R: np.ndarray) -> tuple[float, float, float, float]:
    w = math.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = math.copysign(math.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2, R[2, 1] - R[1, 2])
    y = math.copysign(math.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2, R[0, 2] - R[2, 0])
    z = math.copysign(math.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2, R[1, 0] - R[0, 1])
    return (x, y, z, w)


def look_at_opengl(eye, target, up=(0.0, 0.0, 1.0)):
    """Quaternion (xyzw) of an OpenGL/USD camera (-Z forward, +Y up) at eye looking at target."""
    f = np.asarray(target, float) - np.asarray(eye, float)
    f /= np.linalg.norm(f)
    x = np.cross(f, up)
    x /= np.linalg.norm(x)
    y = np.cross(-f, x)
    return _quat_xyzw_from_matrix(np.stack([x, y, -f], axis=1))


# camera_link (RealSense convention, +X forward, +Z up) -> OpenGL camera axes (verified in P0)
WRIST_CAM_ROT = _quat_xyzw_from_matrix(np.array([[0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]))
FIXED_CAM_POS = (0.95, 0.0, 0.55)
FIXED_CAM_ROT = look_at_opengl(FIXED_CAM_POS, (0.22, 0.0, 0.05))


def _hfov_focal(hfov_deg: float, aperture: float = 20.955) -> float:
    return aperture / 2 / math.tan(math.radians(hfov_deg) / 2)


@configclass
class PickPlaceSceneCfg(InteractiveSceneCfg):
    robot = piper.PIPER_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")

    table = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Table",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.25, 0.0, -TABLE_H / 2)),
        spawn=sim_utils.CuboidCfg(
            size=(0.9, 1.2, TABLE_H),
            collision_props=sim_utils.UsdPhysicsCollisionCfg(),
            physics_material=RigidBodyMaterialCfg(static_friction=0.8, dynamic_friction=0.6),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.55, 0.45, 0.35), roughness=0.7),
        ),
    )
    plane = AssetBaseCfg(
        prim_path="/World/GroundPlane",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, -TABLE_H)),
        spawn=sim_utils.GroundPlaneCfg(color=(0.35, 0.35, 0.35)),
    )
    dome = AssetBaseCfg(prim_path="/World/Dome", spawn=sim_utils.DomeLightCfg(intensity=600.0))
    sun = AssetBaseCfg(
        prim_path="/World/Sun",
        init_state=AssetBaseCfg.InitialStateCfg(rot=(0.3, 0.2, 0.1, 0.927)),
        spawn=sim_utils.DistantLightCfg(intensity=1500.0, angle=5.0),
    )

    cube = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Cube",
        init_state=RigidObjectCfg.InitialStateCfg(pos=CUBE_INIT),
        spawn=sim_utils.CuboidCfg(
            size=(CUBE_SIZE,) * 3,
            rigid_props=PhysxRigidBodyCfg(
                solver_position_iteration_count=16, solver_velocity_iteration_count=1, max_depenetration_velocity=1.0
            ),
            mass_props=sim_utils.MassCfg(mass=0.05),
            collision_props=sim_utils.UsdPhysicsCollisionCfg(),
            physics_material=RigidBodyMaterialCfg(static_friction=1.0, dynamic_friction=0.8),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.8, 0.08, 0.08), roughness=0.5),
        ),
    )
    tray = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Tray",
        init_state=RigidObjectCfg.InitialStateCfg(pos=TRAY_INIT),
        spawn=sim_utils.CuboidCfg(
            size=TRAY_SIZE,
            rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(kinematic_enabled=True),
            collision_props=sim_utils.UsdPhysicsCollisionCfg(),
            physics_material=RigidBodyMaterialCfg(static_friction=0.8, dynamic_friction=0.6),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.9, 0.75, 0.1), roughness=0.6),
        ),
    )

    cam_fixed = CameraCfg(
        prim_path="{ENV_REGEX_NS}/cam_fixed",
        update_period=0.0,
        width=CAM_RES[0],
        height=CAM_RES[1],
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=_hfov_focal(60.0), horizontal_aperture=20.955, clipping_range=(0.01, 10.0)
        ),
        offset=CameraCfg.OffsetCfg(pos=FIXED_CAM_POS, rot=FIXED_CAM_ROT, convention="opengl"),
    )
    cam_wrist = CameraCfg(
        prim_path="{ENV_REGEX_NS}/Robot/camera_link/wrist_cam",
        update_period=0.0,
        width=CAM_RES[0],
        height=CAM_RES[1],
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=_hfov_focal(69.0), horizontal_aperture=20.955, clipping_range=(0.01, 10.0)
        ),
        offset=CameraCfg.OffsetCfg(pos=(0.0, 0.0, 0.0), rot=WRIST_CAM_ROT, convention="opengl"),
    )


@configclass
class ActionsCfg:
    arm = base_mdp.JointPositionActionCfg(
        asset_name="robot",
        joint_names=piper.ARM_JOINTS,
        preserve_order=True,
        scale=1.0,
        use_default_offset=False,
        clip=piper.JOINT_LIMITS,
    )
    gripper = mdp.GripperWidthActionCfg(asset_name="robot")


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        """What a policy may see (data contract)."""

        state = ObsTerm(func=mdp.robot_state)
        rgb_fixed = ObsTerm(func=base_mdp.image_rgb, params={"sensor_cfg": SceneEntityCfg("cam_fixed"), "normalize": False})
        rgb_wrist = ObsTerm(func=base_mdp.image_rgb, params={"sensor_cfg": SceneEntityCfg("cam_wrist"), "normalize": False})

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = False

    @configclass
    class PrivilegedCfg(ObsGroup):
        """Ground truth for the expert and evaluation only; never a policy input."""

        tcp = ObsTerm(func=mdp.tcp_pose)
        cube = ObsTerm(func=mdp.object_pose, params={"asset_cfg": SceneEntityCfg("cube")})
        tray = ObsTerm(func=mdp.object_pose, params={"asset_cfg": SceneEntityCfg("tray")})

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = False

    policy: PolicyCfg = PolicyCfg()
    privileged: PrivilegedCfg = PrivilegedCfg()


@configclass
class EventsCfg:
    reset_all = EventTerm(func=base_mdp.reset_scene_to_default, mode="reset", params={"reset_joint_targets": True})
    cube_pose = EventTerm(
        func=base_mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": CUBE_POSE_RANGE,
            "velocity_range": {},
            "asset_cfg": SceneEntityCfg("cube"),
        },
    )
    tray_pose = EventTerm(
        func=base_mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": TRAY_POSE_RANGE,
            "velocity_range": {},
            "asset_cfg": SceneEntityCfg("tray"),
        },
    )


@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=base_mdp.time_out, time_out=True)
    cube_dropped = DoneTerm(
        func=base_mdp.root_height_below_minimum, params={"minimum_height": -0.05, "asset_cfg": SceneEntityCfg("cube")}
    )


@configclass
class PickPlaceEnvCfg(ManagerBasedRLEnvCfg):
    scene: PickPlaceSceneCfg = PickPlaceSceneCfg(num_envs=1, env_spacing=2.5)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    events: EventsCfg = EventsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    commands = None
    rewards = None
    curriculum = None

    task: str = "Put the red cube in the yellow tray."
    use_cameras: bool = True

    def __post_init__(self):
        self.decimation = 8
        self.episode_length_s = 20.0
        self.sim.dt = 1.0 / 120.0
        self.sim.render_interval = self.decimation
        self.sim.physics = PhysxCfg(
            bounce_threshold_velocity=0.01,
            friction_correlation_distance=0.00625,
            solve_articulation_contact_last=True,
        )
        self.viewer.eye = (1.2, 0.8, 0.8)
        self.viewer.lookat = (0.2, 0.0, 0.0)

    def use_fixed_placements(self):
        """P3 recording: objects go to ``env.r2s2r_placement`` (set before each reset) instead of random poses, and
        the cameras re-render after reset so the first observation shows the new layout, not the previous episode."""
        self.events.cube_pose = EventTerm(
            func=mdp.reset_from_placement, mode="reset", params={"asset_cfg": SceneEntityCfg("cube"), "key": "cube"}
        )
        self.events.tray_pose = EventTerm(
            func=mdp.reset_from_placement, mode="reset", params={"asset_cfg": SceneEntityCfg("tray"), "key": "tray"}
        )
        self.num_rerenders_on_reset = 1

    def disable_cameras(self):
        """Drop camera sensors and image observations (fast state-only expert evaluation)."""
        self.use_cameras = False
        self.scene.cam_fixed = None
        self.scene.cam_wrist = None
        self.observations.policy.rgb_fixed = None
        self.observations.policy.rgb_wrist = None


# ----------------------------------------------------------------------------- varied scenes
def _object_cfg(i: int) -> RigidObjectCfg:
    """Library object i (piper_pickplace/objects.py), spawned parked on the hidden shelf."""
    from . import objects as O

    o = O.OBJECTS[i]
    common = dict(
        rigid_props=PhysxRigidBodyCfg(
            solver_position_iteration_count=16, solver_velocity_iteration_count=1, max_depenetration_velocity=1.0
        ),
        mass_props=sim_utils.MassCfg(mass=O.mass(o)),
        collision_props=sim_utils.UsdPhysicsCollisionCfg(),
        physics_material=RigidBodyMaterialCfg(static_friction=1.0, dynamic_friction=0.8),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.8, 0.08, 0.08), roughness=0.5),
    )
    if o["shape"] == "box":
        spawn = sim_utils.CuboidCfg(size=tuple(o["size"]), **common)
    else:
        spawn = sim_utils.CylinderCfg(radius=o["size"][0], height=o["size"][1], axis="Z", **common)
    return RigidObjectCfg(prim_path="{ENV_REGEX_NS}/Obj_" + o["name"], spawn=spawn,
                          init_state=RigidObjectCfg.InitialStateCfg(pos=O.park_pose(i)))


@configclass
class VariedSceneCfg(PickPlaceSceneCfg):
    """P1 cell with the object library instead of the single cube (one RigidObject per library entry)."""

    cube = None
    shelf = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Shelf",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 3.0, -1.0)),
        spawn=sim_utils.CuboidCfg(size=(0.3, 1.6, 0.02), visible=False,
                                  collision_props=sim_utils.UsdPhysicsCollisionCfg()),
    )
    obj_cube_s = _object_cfg(0)
    obj_cube_m = _object_cfg(1)
    obj_cube_l = _object_cfg(2)
    obj_block_a = _object_cfg(3)
    obj_block_b = _object_cfg(4)
    obj_cyl_s = _object_cfg(5)
    obj_cyl_t = _object_cfg(6)


@configclass
class VariedPickPlaceEnvCfg(PickPlaceEnvCfg):
    """Varied objects/layouts/colours per episode (piper_pickplace/objects.py). Layouts come from ``env.r2s2r_layout``, set by
    ``objects.apply_layout`` before each reset; the instruction is per episode (layout["instruction"])."""

    scene: VariedSceneCfg = VariedSceneCfg(num_envs=1, env_spacing=2.5)

    def __post_init__(self):
        super().__post_init__()
        self.observations.privileged.cube = None
        self.observations.privileged.target = ObsTerm(func=mdp.target_pose)
        self.events.cube_pose = EventTerm(func=mdp.reset_layout, mode="reset")
        self.events.tray_pose = EventTerm(
            func=mdp.reset_from_placement, mode="reset", params={"asset_cfg": SceneEntityCfg("tray"), "key": "tray"}
        )
        self.terminations.cube_dropped = DoneTerm(func=mdp.target_dropped)
        self.num_rerenders_on_reset = 1
        self.task = ""
