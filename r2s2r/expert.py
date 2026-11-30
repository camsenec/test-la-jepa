"""Scripted expert for pick-and-place: Cartesian waypoints -> differential IK -> joint targets.

Uses ground-truth object poses (privileged). Output is the 7-D data-contract action
(6 absolute arm joint targets [rad] + gripper width [m]), so recorded demos need no conversion.
Vectorized over envs with torch.
"""

from __future__ import annotations

import math

import torch

import isaaclab.utils.math as math_utils
from isaaclab.controllers import DifferentialIKController, DifferentialIKControllerCfg

from . import piper


class S:
    """Expert states."""

    ABOVE_CUBE, DESCEND, CLOSE, LIFT, CARRY, LOWER, OPEN, RETREAT, DONE, FAILED = range(10)
    NAMES = ["above_cube", "descend", "close", "lift", "carry", "lower", "open", "retreat", "done", "failed"]


class PickPlaceExpert:
    def __init__(
        self,
        env,
        hover_z: float = 0.10,
        carry_z: float = 0.12,
        grasp_dz: float = 0.0,
        place_clearance: float = 0.012,
        speed: float = 0.25,
        slow_speed: float = 0.08,
        pos_tol: float = 0.008,
        open_width: float = 0.07,
        close_width: float = 0.0,
        close_wait_s: float = 0.6,
        open_wait_s: float = 0.4,
        state_timeout_s: float = 4.0,
        tilt_deg: float = 10.0,
        max_joint_speed: float | None = 1.5,
    ):
        self.env = env.unwrapped if hasattr(env, "unwrapped") else env
        e = self.env
        self.n, self.device = e.num_envs, e.device
        self.dt = e.step_dt
        self.robot = e.scene["robot"]
        names = self.robot.joint_names
        self.arm_ids = [names.index(j) for j in piper.ARM_JOINTS]
        self.body_idx = self.robot.body_names.index(piper.EE_BODY)
        self.jac_idx = self.body_idx - 1 if self.robot.is_fixed_base else self.body_idx
        self.tcp_off = torch.tensor(piper.TCP_OFFSET, device=self.device).repeat(self.n, 1)
        self.ik = DifferentialIKController(
            DifferentialIKControllerCfg(command_type="pose", use_relative_mode=False, ik_method="dls",
                                        ik_params={"lambda_val": 0.05}),
            num_envs=self.n, device=self.device,
        )
        self.p = dict(hover_z=hover_z, carry_z=carry_z, grasp_dz=grasp_dz, place_clearance=place_clearance,
                      speed=speed, slow_speed=slow_speed, pos_tol=pos_tol, open_width=open_width,
                      close_width=close_width, close_wait_s=close_wait_s, open_wait_s=open_wait_s,
                      state_timeout_s=state_timeout_s, tilt_deg=tilt_deg, max_joint_speed=max_joint_speed)
        self.state = torch.zeros(self.n, dtype=torch.long, device=self.device)
        self.t_state = torch.zeros(self.n, device=self.device)
        self.cmd_pos = torch.zeros(self.n, 3, device=self.device)
        self.grasp_yaw = torch.zeros(self.n, device=self.device)
        self.fail_state = torch.full((self.n,), -1, dtype=torch.long, device=self.device)
        self.active = torch.ones(self.n, dtype=torch.bool, device=self.device)
        # emit only feasible targets: the env clips to the same limits, so recorded action == applied target
        self.q_lo = torch.tensor([piper.JOINT_LIMITS[j][0] for j in piper.ARM_JOINTS], device=self.device)
        self.q_hi = torch.tensor([piper.JOINT_LIMITS[j][1] for j in piper.ARM_JOINTS], device=self.device)
        # rate limit on the joint targets [rad/s]: the raw IK target can jump far from the current pose (the first
        # steps re-orient the tool), which the joints then chase at their 3 rad/s limit. None disables it.
        self.q_cmd = self.robot.data.joint_pos.torch[:, self.arm_ids].clone()

    # ------------------------------------------------------------------ kinematics
    def tcp_pose_b(self):
        d = self.robot.data
        body_pos, body_quat = d.body_pos_w.torch[:, self.body_idx], d.body_quat_w.torch[:, self.body_idx]
        pos_b, quat_b = math_utils.subtract_frame_transforms(d.root_pos_w.torch, d.root_quat_w.torch, body_pos, body_quat)
        pos_b = pos_b + math_utils.quat_apply(quat_b, self.tcp_off)
        return pos_b, quat_b

    def jacobian_b(self):
        d = self.robot.data
        J = d.body_link_jacobian_w.torch[:, self.jac_idx, :, :][:, :, self.arm_ids].clone()
        R = math_utils.matrix_from_quat(math_utils.quat_inv(d.root_quat_w.torch))
        J[:, :3] = torch.bmm(R, J[:, :3])
        J[:, 3:] = torch.bmm(R, J[:, 3:])
        # shift linear part from link6 origin to the TCP
        _, quat_b = math_utils.subtract_frame_transforms(
            d.root_pos_w.torch, d.root_quat_w.torch, d.body_pos_w.torch[:, self.body_idx], d.body_quat_w.torch[:, self.body_idx]
        )
        r = math_utils.quat_apply(quat_b, self.tcp_off)
        J[:, :3] += torch.linalg.cross(J[:, 3:], r[:, :, None].expand_as(J[:, 3:]), dim=1)
        return J

    def down_quat(self, yaw: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        """Gripper pointing down, tilted outward (away from the base) by ``tilt_deg``; fingers close
        along (cos yaw, sin yaw, 0) projected orthogonal to the approach axis.

        PiPER's J5 is limited to +-70 deg, so a perfectly vertical tool near the base saturates J5.
        """
        tilt = math.radians(self.p["tilt_deg"])
        radial = torch.nn.functional.normalize(
            torch.stack([pos[:, 0], pos[:, 1], torch.zeros_like(yaw)], -1), dim=-1
        )
        down = torch.tensor([0.0, 0.0, -1.0], device=self.device).expand_as(radial)
        z6 = torch.nn.functional.normalize(math.cos(tilt) * down + math.sin(tilt) * radial, dim=-1)
        x6 = torch.stack([torch.cos(yaw), torch.sin(yaw), torch.zeros_like(yaw)], -1)
        x6 = torch.nn.functional.normalize(x6 - (x6 * z6).sum(-1, keepdim=True) * z6, dim=-1)
        y6 = torch.linalg.cross(z6, x6, dim=-1)
        return math_utils.quat_from_matrix(torch.stack([x6, y6, z6], -1))

    # ------------------------------------------------------------------ API
    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self.state[ids] = S.ABOVE_CUBE
        self.t_state[ids] = 0.0
        self.fail_state[ids] = -1
        self.active[ids] = True
        pos, _ = self.tcp_pose_b()
        self.cmd_pos[ids] = pos[ids]
        self.ik.reset()
        self.q_cmd[ids] = self.robot.data.joint_pos.torch[:, self.arm_ids][ids]
        self._yaw_pending = torch.ones(self.n, dtype=torch.bool, device=self.device) if env_ids is None else self._yaw_pending
        self._yaw_pending[ids] = True

    def _pick_yaw(self, cube_pos: torch.Tensor, cube_quat: torch.Tensor) -> torch.Tensor:
        """Among cube yaw + k*90deg pick the one nearest the J6~0 finger direction, which for a
        downward tool is the base bearing + 90deg."""
        _, _, yaw = math_utils.euler_xyz_from_quat(cube_quat)
        natural = torch.atan2(cube_pos[:, 1], cube_pos[:, 0]) + math.pi / 2
        best = yaw.clone()
        bestd = torch.full_like(yaw, 1e9)
        for k in range(-4, 5):
            cand = yaw + k * math.pi / 2
            d = (cand - natural).abs()
            m = d < bestd
            best[m], bestd[m] = cand[m], d[m]
        return best

    def act(self, priv: dict) -> torch.Tensor:
        """priv: privileged obs dict with 'cube' and 'tray' (N, 7) in env frame."""
        p = self.p
        cube, tray = priv["cube"], priv["tray"]
        if self._yaw_pending.any():
            m = self._yaw_pending
            self.grasp_yaw[m] = self._pick_yaw(cube[m, :3], cube[m, 3:7])
            self._yaw_pending[:] = False

        z = torch.zeros(self.n, device=self.device)
        above_cube = torch.stack([cube[:, 0], cube[:, 1], z + p["hover_z"]], -1)
        at_cube = torch.stack([cube[:, 0], cube[:, 1], cube[:, 2] + p["grasp_dz"]], -1)
        lift = torch.stack([self.cmd_pos[:, 0], self.cmd_pos[:, 1], z + p["carry_z"]], -1)
        above_tray = torch.stack([tray[:, 0], tray[:, 1], z + p["carry_z"]], -1)
        place_z = tray[:, 2] + 0.005 + 0.02 + p["place_clearance"]  # tray half-height + cube half + gap
        at_tray = torch.stack([tray[:, 0], tray[:, 1], place_z], -1)
        retreat = torch.stack([self.cmd_pos[:, 0], self.cmd_pos[:, 1], z + p["carry_z"]], -1)

        st = self.state
        goal = torch.where((st == S.ABOVE_CUBE)[:, None], above_cube, self.cmd_pos)
        goal = torch.where((st == S.DESCEND)[:, None], at_cube, goal)
        goal = torch.where((st == S.LIFT)[:, None], lift, goal)
        goal = torch.where((st == S.CARRY)[:, None], above_tray, goal)
        goal = torch.where((st == S.LOWER)[:, None], at_tray, goal)
        goal = torch.where((st == S.RETREAT)[:, None], retreat, goal)

        slow = (st == S.DESCEND) | (st == S.LOWER)
        vmax = torch.where(slow, z + p["slow_speed"], z + p["speed"]) * self.dt
        delta = goal - self.cmd_pos
        dist = torch.linalg.norm(delta, dim=-1, keepdim=True).clamp_min(1e-9)
        self.cmd_pos = self.cmd_pos + delta * torch.clamp(vmax[:, None] / dist, max=1.0)

        width = torch.where((st >= S.CLOSE) & (st <= S.LOWER), z + p["close_width"], z + p["open_width"])

        # IK toward the interpolated command
        tcp_pos, tcp_quat = self.tcp_pose_b()
        self.ik.set_command(torch.cat([self.cmd_pos, self.down_quat(self.grasp_yaw, self.cmd_pos)], -1))
        q = self.robot.data.joint_pos.torch[:, self.arm_ids]
        q_des = self.ik.compute(tcp_pos, tcp_quat, self.jacobian_b(), q)

        # transitions
        self.t_state += self.dt
        self.goal_err = torch.linalg.norm(tcp_pos - goal, dim=-1)
        reached = self.goal_err < p["pos_tol"]
        cmd_done = torch.linalg.norm(goal - self.cmd_pos, dim=-1) < 1e-4
        moving = (st == S.ABOVE_CUBE) | (st == S.DESCEND) | (st == S.LIFT) | (st == S.CARRY) | (st == S.LOWER) | (st == S.RETREAT)
        adv = moving & reached & cmd_done
        adv |= (st == S.CLOSE) & (self.t_state > p["close_wait_s"])
        adv |= (st == S.OPEN) & (self.t_state > p["open_wait_s"])
        timeout = (st < S.DONE) & (self.t_state > p["state_timeout_s"])
        self.fail_state = torch.where(timeout & (self.fail_state < 0), st, self.fail_state)
        new_state = torch.where(adv, st + 1, st)
        new_state = torch.where(timeout, torch.full_like(st, S.FAILED), new_state)
        self.t_state = torch.where(new_state != st, torch.zeros_like(self.t_state), self.t_state)
        self.state = new_state

        q_des = torch.maximum(torch.minimum(q_des, self.q_hi), self.q_lo)
        if p["max_joint_speed"] is not None:
            step = p["max_joint_speed"] * self.dt
            q_des = self.q_cmd + (q_des - self.q_cmd).clamp(-step, step)
        self.q_cmd = q_des.clone()
        width = width.clamp(0.0, piper.GRIPPER_WIDTH_MAX)
        return torch.cat([q_des, width[:, None]], -1)
