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
