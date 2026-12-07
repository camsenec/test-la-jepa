"""Task-specific MDP terms: 1-D gripper width action, state/privileged observations, success check."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

import isaaclab.utils.math as math_utils
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers.action_manager import ActionTerm
from isaaclab.managers.manager_term_cfg import ActionTermCfg
from isaaclab.utils import configclass

from . import piper

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


# ----------------------------------------------------------------------------- actions
class GripperWidthAction(ActionTerm):
    """Map one gripper opening width [m] to the two prismatic fingers (+w/2, -w/2)."""

    cfg: GripperWidthActionCfg

    def __init__(self, cfg: GripperWidthActionCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        self._joint_ids, _ = self._asset.find_joints(cfg.joint_names, preserve_order=True)
        self._raw = torch.zeros(self.num_envs, 1, device=self.device)
        self._targets = torch.zeros(self.num_envs, 2, device=self.device)

    @property
    def action_dim(self) -> int:
        return 1

    @property
    def raw_actions(self) -> torch.Tensor:
        return self._raw

    @property
    def processed_actions(self) -> torch.Tensor:
        return self._targets

    def process_actions(self, actions: torch.Tensor):
        self._raw[:] = actions
        half = actions[:, 0].clamp(0.0, self.cfg.max_width) * 0.5
        self._targets[:, 0] = half
        self._targets[:, 1] = -half

    def apply_actions(self):
        self._asset.set_joint_position_target_index(target=self._targets, joint_ids=self._joint_ids)

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        pass


@configclass
class GripperWidthActionCfg(ActionTermCfg):
    class_type: type[ActionTerm] = GripperWidthAction
    joint_names: list[str] = piper.FINGER_JOINTS
    max_width: float = piper.GRIPPER_WIDTH_MAX


# ----------------------------------------------------------------------------- observations
def robot_state(env: ManagerBasedEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """observation.state: 6 arm joint angles [rad] + gripper width [m] -> (N, 7)."""
    robot = env.scene[asset_cfg.name]
    names = robot.joint_names
    q = robot.data.joint_pos.torch
    arm = q[:, [names.index(n) for n in piper.ARM_JOINTS]]
    width = q[:, names.index("joint7")] - q[:, names.index("joint8")]
    return torch.cat([arm, width[:, None]], dim=-1)


def tcp_pose(env: ManagerBasedEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Grasp-point pose in the env frame (pos, quat xyzw) -> (N, 7). Privileged/debug only."""
    robot = env.scene[asset_cfg.name]
    idx = robot.body_names.index(piper.EE_BODY)
    pos_w = robot.data.body_pos_w.torch[:, idx]
    quat_w = robot.data.body_quat_w.torch[:, idx]
    off = torch.tensor(piper.TCP_OFFSET, device=env.device).expand_as(pos_w)
    tcp_w = pos_w + math_utils.quat_apply(quat_w, off)
    return torch.cat([tcp_w - env.scene.env_origins, quat_w], dim=-1)


def object_pose(env: ManagerBasedEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Rigid object pose in the env frame (pos, quat xyzw) -> (N, 7). Privileged only."""
    obj = env.scene[asset_cfg.name]
    return torch.cat([obj.data.root_pos_w.torch - env.scene.env_origins, obj.data.root_quat_w.torch], dim=-1)


# ----------------------------------------------------------------------------- events
def reset_from_placement(env: ManagerBasedEnv, env_ids, asset_cfg: SceneEntityCfg, key: str):
    """Reset event: put an object at an explicit placement instead of a random one.

    Reads ``env.r2s2r_placement[key]``, a (num_envs, 3) tensor of (dx, dy, dyaw) offsets from the asset's default
    pose (the same parametrization as ``reset_root_state_uniform``). The recorder fills it before ``env.reset()``, so
    a layout can be reproduced exactly (P3 records the same layouts on two backgrounds; P5 compares them).
    """
    asset = env.scene[asset_cfg.name]
    default = asset.data.default_root_pose.torch[env_ids]
    n = default.shape[0]
    placement = getattr(env, "r2s2r_placement", None)
    if placement is None:  # nothing set yet: default pose
        off = torch.zeros(n, 3, device=env.device)
    else:
        off = placement[key].to(env.device)[env_ids]
    pos = default[:, 0:3] + env.scene.env_origins[env_ids]
    pos = pos + torch.cat([off[:, 0:2], torch.zeros(n, 1, device=env.device)], dim=-1)
    zero = torch.zeros(n, device=env.device)
    quat = math_utils.quat_mul(default[:, 3:7], math_utils.quat_from_euler_xyz(zero, zero, off[:, 2]))
    asset.write_root_pose_to_sim_index(root_pose=torch.cat([pos, quat], dim=-1), env_ids=env_ids)
    asset.write_root_velocity_to_sim_index(root_velocity=torch.zeros(n, 6, device=env.device), env_ids=env_ids)


# ----------------------------------------------------------------------------- success
def cube_in_tray(
    env: ManagerBasedEnv,
    cube_cfg: SceneEntityCfg = SceneEntityCfg("cube"),
    tray_cfg: SceneEntityCfg = SceneEntityCfg("tray"),
    tray_half_xy: tuple[float, float] = (0.07, 0.05),
    margin: float = 0.005,
    max_height: float = 0.05,
    max_speed: float = 0.05,
) -> torch.Tensor:
    """Cube center over the tray footprint, resting on it (low height, low speed)."""
    cube, tray = env.scene[cube_cfg.name], env.scene[tray_cfg.name]
    rel_w = cube.data.root_pos_w.torch - tray.data.root_pos_w.torch
    rel_t = math_utils.quat_apply_inverse(tray.data.root_quat_w.torch, rel_w)
    inside = (rel_t[:, 0].abs() < tray_half_xy[0] - margin) & (rel_t[:, 1].abs() < tray_half_xy[1] - margin)
    resting = (rel_t[:, 2] > 0.0) & (rel_t[:, 2] < max_height)
    still = torch.linalg.norm(cube.data.root_lin_vel_w.torch, dim=-1) < max_speed
    return inside & resting & still


# ----------------------------------------------------------------------------- varied scenes (piper_pickplace/objects.py)
def _target_name(env) -> str:
    return getattr(env, "r2s2r_target", None) or "obj_cube_m"


def reset_layout(env: ManagerBasedEnv, env_ids):
    """Reset event for the varied scene: active objects to ``env.r2s2r_layout`` poses (resting on the table top),
    every other library object to its parking spot on the hidden shelf. Single-env scenes (recording/evaluation)."""
    from . import objects as O

    lay = getattr(env, "r2s2r_layout", None)
    active = {o["name"]: o for o in lay["objects"]} if lay else {}
    zero = torch.zeros(1, device=env.device)
    for i, o in enumerate(O.OBJECTS):
        asset = env.scene[f"obj_{o['name']}"]
        origin = env.scene.env_origins[env_ids]
        if o["name"] in active:
            a = active[o["name"]]
            pos = torch.tensor([[a["x"], a["y"], O.height(o) / 2 + 0.0005]], device=env.device)
            quat = math_utils.quat_from_euler_xyz(zero, zero, torch.tensor([a["yaw"]], device=env.device))
        else:
            pos = torch.tensor([O.park_pose(i)], device=env.device)
            quat = torch.tensor([[0.0, 0.0, 0.0, 1.0]], device=env.device)
        n = len(origin)
        pose = torch.cat([pos.expand(n, 3) + origin, quat.expand(n, 4)], dim=-1)
        asset.write_root_pose_to_sim_index(root_pose=pose, env_ids=env_ids)
        asset.write_root_velocity_to_sim_index(root_velocity=torch.zeros(n, 6, device=env.device), env_ids=env_ids)


def target_pose(env: ManagerBasedEnv) -> torch.Tensor:
    """Pose of the episode's target object in the env frame (pos, quat xyzw) -> (N, 7). Privileged only."""
    return object_pose(env, SceneEntityCfg(_target_name(env)))


def target_dropped(env: ManagerBasedEnv, minimum_height: float = -0.05) -> torch.Tensor:
    obj = env.scene[_target_name(env)]
    return (obj.data.root_pos_w.torch[:, 2] - env.scene.env_origins[:, 2]) < minimum_height


def target_in_tray(env: ManagerBasedEnv, margin: float = 0.005, max_height: float = 0.06, max_speed: float = 0.05):
    """Target centre over the tray footprint, resting on it (low height, low speed)."""
    return cube_in_tray(env, cube_cfg=SceneEntityCfg(_target_name(env)), margin=margin, max_height=max_height,
                        max_speed=max_speed)
