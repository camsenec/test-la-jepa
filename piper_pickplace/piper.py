"""AgileX PiPER articulation config and robot constants.

Notes on the official Isaac asset (piper_isaac_sim @ 8e1f88f, see docs/01_environment_checks.md):
  * Imported PhysX gains are unusable (gripper kp=0.19, kd=0) -> set explicitly here.
  * USD joint limits differ from the SDK. Commands are clipped to the intersection of
    the USD and SDK limits (``JOINT_LIMITS``).
"""

import os
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repository root

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg
from isaaclab_physx.sim.schemas import PhysxArticulationCfg, PhysxRigidBodyCfg

PIPER_USD = os.path.join(REPO_ROOT,
    "third_party/piper_isaac_sim/piper_description/urdf/"
    "piper_description_v100_realsense_camera_v2/piper_description_v100_realsense_camera_v2.usd"
)

ARM_JOINTS = ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"]
FINGER_JOINTS = ["joint7", "joint8"]  # joint7 in [0, +w/2], joint8 in [-w/2, 0]
EE_BODY = "link6"
# Grasp point (between finger pads) in the link6 frame. Fingers close along link6 +/-X and
# extend along +Z to 0.135 m (collision mesh); 0.12 puts a 4 cm cube's center at the pads.
TCP_OFFSET = (0.0, 0.0, 0.12)

# [rad] intersection of USD limits and piper_sdk arm_motor_angle_limit_max_spd_config.py
JOINT_LIMITS = {
    "joint1": (-2.618, 2.618),
    "joint2": (0.0, 3.14),
    "joint3": (-2.697, 0.0),  # USD -154.5 deg (SDK -170 deg)
    "joint4": (-1.745, 1.745),  # SDK +-100 deg (USD +-105 deg)
    "joint5": (-1.22, 1.22),
    "joint6": (-2.094, 2.094),  # SDK +-120 deg (USD +-180 deg)
}
GRIPPER_WIDTH_MAX = 0.07  # [m] SDK stroke 0-70 mm (USD allows 100 mm)

# Episodes start from the all-zero pose (gripper pointing forward, as on the real arm after
# power-on), fingers open. The expert reorients the tool on its way to the cube.
READY_JOINT_POS = {
    "joint1": 0.0,
    "joint2": 0.0,
    "joint3": 0.0,
    "joint4": 0.0,
    "joint5": 0.0,
    "joint6": 0.0,
    "joint7": 0.035,
    "joint8": -0.035,
}

PIPER_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=PIPER_USD,
        rigid_props=PhysxRigidBodyCfg(disable_gravity=False, max_depenetration_velocity=1.0),
        articulation_props=PhysxArticulationCfg(
            enabled_self_collisions=False, solver_position_iteration_count=16, solver_velocity_iteration_count=1
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, 0.0), rot=(0.0, 0.0, 0.0, 1.0), joint_pos=READY_JOINT_POS),
    actuators={
        # Placeholder gains (critically damped-ish). Tune against the real arm in P6.
        "shoulder": ImplicitActuatorCfg(
            joint_names_expr=["joint[1-3]"],
            stiffness=400.0,
            damping=40.0,
            joint_effort_limit=40.0,
            joint_velocity_limit=3.0,  # SDK max joint speed
        ),
        "wrist": ImplicitActuatorCfg(
            joint_names_expr=["joint[4-6]"],
            stiffness=150.0,
            damping=15.0,
            joint_effort_limit=10.0,
            joint_velocity_limit=3.0,
        ),
        "gripper": ImplicitActuatorCfg(
            joint_names_expr=["joint[7-8]"],
            stiffness=2000.0,
            damping=100.0,
            joint_effort_limit=20.0,
            joint_velocity_limit=0.2,
        ),
    },
    soft_joint_pos_limit_factor=1.0,
)
