"""Scripted expert for pick-and-place: Cartesian waypoints -> differential IK -> joint targets.

Uses ground-truth object poses (privileged). Output is the 7-D data-contract action
(6 absolute arm joint targets [rad] + gripper width [m]), so recorded demos need no conversion.
Vectorized over envs with torch; the grasp choice runs per env in Python (it happens once per approach).

Objects: a box (size dx, dy, dz) or an upright/lying cylinder (radius, height), given per env with ``set_objects``
(default: the P1 4 cm cube). The fingers close along the narrower horizontal side that fits the 70 mm stroke.

Recovery: after closing, the expert checks the finger opening against the expected object width; while lifting it
checks that the object rises; while carrying, that it stays in the hand. A miss (or a stalled descent) opens the
fingers (R_OPEN), rises (R_RISE) and approaches again with a grasp re-planned from the object's current pose, up to
``max_retries`` times. ``reset(perturb=...)`` adds a deliberate error to the first approach for recovery demos and
can delay noticing the miss until after the lift or part of the carry (see piper_pickplace/objects.py).
"""

from __future__ import annotations

import math

import torch

import isaaclab.utils.math as math_utils
from isaaclab.controllers import DifferentialIKController, DifferentialIKControllerCfg

from . import piper


class S:
    """Expert states."""

    ABOVE_CUBE, DESCEND, CLOSE, LIFT, CARRY, LOWER, OPEN, RETREAT, DONE, FAILED, R_OPEN, R_RISE = range(12)
    NAMES = ["above_cube", "descend", "close", "lift", "carry", "lower", "open", "retreat", "done", "failed",
             "recover_open", "recover_rise"]
    CLOSED = (CLOSE, LIFT, CARRY, LOWER)
    MOVING = (ABOVE_CUBE, DESCEND, LIFT, CARRY, LOWER, RETREAT, R_RISE)


DEFAULT_OBJECT = {"shape": "box", "size": [0.04, 0.04, 0.04]}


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
        descend_timeout_s: float = 2.5,
        tilt_deg: float = 10.0,
        max_joint_speed: float | None = 1.5,
        min_tcp_z: float = 0.016,
        max_grasp_width: float = 0.058,
        miss_tol: float = 0.008,
        max_retries: int = 3,
    ):
        self.env = env.unwrapped if hasattr(env, "unwrapped") else env
        e = self.env
        self.n, self.device = e.num_envs, e.device
        self.dt = e.step_dt
        self.robot = e.scene["robot"]
        names = self.robot.joint_names
        self.arm_ids = [names.index(j) for j in piper.ARM_JOINTS]
        self.finger_ids = [names.index(j) for j in piper.FINGER_JOINTS]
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
                      state_timeout_s=state_timeout_s, descend_timeout_s=descend_timeout_s, tilt_deg=tilt_deg,
                      max_joint_speed=max_joint_speed, min_tcp_z=min_tcp_z, max_grasp_width=max_grasp_width,
                      miss_tol=miss_tol, max_retries=max_retries)
        z = lambda: torch.zeros(self.n, device=self.device)  # noqa: E731
        self.state = torch.zeros(self.n, dtype=torch.long, device=self.device)
        self.t_state = z()
        self.cmd_pos = torch.zeros(self.n, 3, device=self.device)
        self.grasp_yaw, self.grasp_z, self.grasp_w = z(), z(), z()
        self.grasp_bearing = z()  # bearing (from the base) of the grasp point
        self.hover_z, self.carry_z = z() + hover_z, z() + carry_z
        self.grasp_off = torch.zeros(self.n, 2, device=self.device)  # deliberate xy error (first approach only)
        self.obj_z_closed = z()
        self.obj_bottom = z()  # object bottom height at the last grasp plan
        self.fail_state = torch.full((self.n,), -1, dtype=torch.long, device=self.device)
        self.retries = torch.zeros(self.n, dtype=torch.long, device=self.device)
        self.pending_miss = torch.zeros(self.n, dtype=torch.bool, device=self.device)
        self.first_held = torch.zeros(self.n, dtype=torch.bool, device=self.device)  # first grasp attempt held
        self.attempt = torch.zeros(self.n, dtype=torch.long, device=self.device)
        self.objects = [dict(DEFAULT_OBJECT) for _ in range(self.n)]
        self.perturb = [None] * self.n
        self.events: list[list[tuple[int, str]]] = [[] for _ in range(self.n)]  # (step, event) per env
        self.step_i = torch.zeros(self.n, dtype=torch.long, device=self.device)
        self._plan_pending = torch.ones(self.n, dtype=torch.bool, device=self.device)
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

    def finger_width(self) -> torch.Tensor:
        q = self.robot.data.joint_pos.torch
        return q[:, self.finger_ids[0]] - q[:, self.finger_ids[1]]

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
    def set_objects(self, specs: list[dict], env_ids=None):
        """Per-env object geometry: {"shape": "box", "size": [dx, dy, dz]} or {"shape": "cylinder", "size": [r, h]}."""
        ids = range(self.n) if env_ids is None else env_ids
        for i, s in zip(ids, specs):
            self.objects[i] = {"shape": s["shape"], "size": list(s["size"])}

    def reset(self, env_ids=None, perturb: list | None = None):
        ids = slice(None) if env_ids is None else env_ids
        idx = list(range(self.n)) if env_ids is None else list(env_ids)
        self.state[ids] = S.ABOVE_CUBE
        self.t_state[ids] = 0.0
        self.fail_state[ids] = -1
        self.retries[ids] = 0
        self.attempt[ids] = 0
        self.pending_miss[ids] = False
        self.first_held[ids] = False
        self.step_i[ids] = 0
        pos, _ = self.tcp_pose_b()
        self.cmd_pos[ids] = pos[ids]
        self.ik.reset()
        self.q_cmd[ids] = self.robot.data.joint_pos.torch[:, self.arm_ids][ids]
        self._plan_pending[ids] = True
        for k, i in enumerate(idx):
            self.perturb[i] = None if perturb is None else perturb[k]
            self.events[i] = []

    # ------------------------------------------------------------------ grasp planning
    def _plan(self, i: int, pos: torch.Tensor, quat: torch.Tensor):
        """Closing direction (yaw), TCP height, expected width, hover/carry heights for env i from the object pose."""
        p = self.p
        o = self.objects[i]
        R = math_utils.matrix_from_quat(quat[None])[0].cpu()
        px, py, pz = (float(v) for v in pos.cpu())
        natural = math.atan2(py, px) + math.pi / 2  # J6 ~ 0 for a downward tool
        cands = []  # (base yaw, period, width, perpendicular half-extent)
        if o["shape"] == "box":
            d = o["size"]
            up = max(range(3), key=lambda k: abs(float(R[2, k])))
            hor = [k for k in range(3) if k != up]
            for a, b in (hor, hor[::-1]):
                if d[a] <= p["max_grasp_width"]:
                    cands.append((math.atan2(float(R[1, a]), float(R[0, a])), math.pi, d[a], d[b] / 2))
            if not cands:  # nothing fits: take the narrower side anyway
                a, b = sorted(hor, key=lambda k: d[k])
                cands.append((math.atan2(float(R[1, a]), float(R[0, a])), math.pi, d[a], d[b] / 2))
            h_up = d[up]
        else:
            r, h = o["size"]
            ax = R[:, 2]
            if abs(float(ax[2])) > 0.7:  # upright: any direction
                cands.append((natural, 2 * math.pi, 2 * r, r))
                h_up = h
            else:  # lying: close across the diameter, perpendicular to the axis
                cands.append((math.atan2(float(ax[1]), float(ax[0])) + math.pi / 2, math.pi, 2 * r, h / 2))
                h_up = 2 * r
        best = None
        for base, period, w, half_perp in cands:
            for m in range(-4, 5):
                y = base + m * period
                dd = abs(y - natural)
                if best is None or dd < best[0]:
                    best = (dd, y, w, half_perp)
        _, yaw, w, half_perp = best
        gz = max(pz + p["grasp_dz"], p["min_tcp_z"])
        off = (0.0, 0.0)
        pert = self.perturb[i]
        if pert is not None and int(self.attempt[i]) == 0:
            if pert["kind"] == "beside":  # fingers come down next to the object and close on nothing
                m_off = pert["sign"] * (half_perp + 0.016 + 0.012 * pert["u"])
                off = (-math.sin(yaw) * m_off, math.cos(yaw) * m_off)
            elif pert["kind"] == "high":  # close above the object's top
                gz = max(gz, pz + h_up / 2 + 0.012 + 0.01 * pert["u"])
            elif pert["kind"] == "yaw":
                yaw += pert["sign"] * (0.45 + 0.25 * pert["u"])
        self.grasp_yaw[i] = yaw
        self.grasp_bearing[i] = math.atan2(py + off[1], px + off[0])
        self.grasp_z[i] = gz
        self.grasp_w[i] = w
        self.grasp_off[i] = torch.tensor(off, device=self.device)
        top = pz + h_up / 2
        self.hover_z[i] = max(p["hover_z"], top + 0.05)
        self.carry_z[i] = max(p["carry_z"], gz - max(0.0, pz - h_up / 2) + 0.09)
        self.obj_bottom[i] = pz - h_up / 2

    def _event(self, i, name):
        self.events[i].append((int(self.step_i[i]), name))

    def act(self, priv: dict) -> torch.Tensor:
        """priv: privileged obs dict with the object ('target' or, in the P1 scene, 'cube') and 'tray' (N, 7)."""
        p = self.p
        obj = priv["target"] if "target" in priv else priv["cube"]
        tray = priv["tray"]
        if self._plan_pending.any():
            for i in torch.nonzero(self._plan_pending).flatten().tolist():
                self._plan(i, obj[i, :3], obj[i, 3:7])
            self._plan_pending[:] = False

        z = torch.zeros(self.n, device=self.device)
        tcp_pos, tcp_quat = self.tcp_pose_b()
        oxy = obj[:, :2] + self.grasp_off
        above_obj = torch.cat([oxy, self.hover_z[:, None]], -1)
        at_obj = torch.cat([oxy, self.grasp_z[:, None]], -1)
        lift = torch.stack([self.cmd_pos[:, 0], self.cmd_pos[:, 1], self.carry_z], -1)
        above_tray = torch.stack([tray[:, 0], tray[:, 1], self.carry_z], -1)
        # TCP height that puts the object's bottom place_clearance above the tray top (tray half-height 5 mm)
        place_z = tray[:, 2] + 0.005 + (self.grasp_z - self._bottom()) + p["place_clearance"]
        at_tray = torch.stack([tray[:, 0], tray[:, 1], place_z], -1)
        retreat = torch.stack([self.cmd_pos[:, 0], self.cmd_pos[:, 1], self.carry_z], -1)
        rise = torch.stack([self.cmd_pos[:, 0], self.cmd_pos[:, 1], self.hover_z], -1)

        st = self.state
        goal = self.cmd_pos.clone()
        for s, g in ((S.ABOVE_CUBE, above_obj), (S.DESCEND, at_obj), (S.LIFT, lift), (S.CARRY, above_tray),
                     (S.LOWER, at_tray), (S.RETREAT, retreat), (S.R_RISE, rise)):
            goal = torch.where((st == s)[:, None], g, goal)

        slow = (st == S.DESCEND) | (st == S.LOWER)
        vmax = torch.where(slow, z + p["slow_speed"], z + p["speed"]) * self.dt
        delta = goal - self.cmd_pos
        dist = torch.linalg.norm(delta, dim=-1, keepdim=True).clamp_min(1e-9)
        self.cmd_pos = self.cmd_pos + delta * torch.clamp(vmax[:, None] / dist, max=1.0)

        closed = torch.zeros_like(st, dtype=torch.bool)
        for s in S.CLOSED:
            closed |= st == s
        width = torch.where(closed, z + p["close_width"], z + p["open_width"])

        # IK toward the interpolated command. The tool tilt follows the bearing of the command (down_quat), so while
        # the object is in hand the closing direction turns with the bearing too: the held object then only yaws on the
        # way to the tray instead of tilting by up to tilt_deg (tall cylinders placed tilted toppled after release).
        yaw = self.grasp_yaw
        carrying = torch.zeros_like(closed)
        # DONE keeps the carry yaw too: without it the wrist turned back to grasp_yaw at the rate limit in the frames
        # recorded after DONE (varied bulk data, 2026-11-30: the last 5 frames of every episode).
        for s in (S.LIFT, S.CARRY, S.LOWER, S.OPEN, S.RETREAT, S.DONE, S.R_OPEN, S.R_RISE):
            carrying |= st == s
        if carrying.any():
            bearing = torch.atan2(self.cmd_pos[:, 1], self.cmd_pos[:, 0])
            d_b = torch.atan2(torch.sin(bearing - self.grasp_bearing), torch.cos(bearing - self.grasp_bearing))
            yaw = torch.where(carrying, self.grasp_yaw + d_b, self.grasp_yaw)
        self.ik.set_command(torch.cat([self.cmd_pos, self.down_quat(yaw, self.cmd_pos)], -1))
        q = self.robot.data.joint_pos.torch[:, self.arm_ids]
        q_des = self.ik.compute(tcp_pos, tcp_quat, self.jacobian_b(), q)

        # ---------------------------------------------------------------- transitions
        self.t_state += self.dt
        self.goal_err = torch.linalg.norm(tcp_pos - goal, dim=-1)
        reached = self.goal_err < p["pos_tol"]
        cmd_done = torch.linalg.norm(goal - self.cmd_pos, dim=-1) < 1e-4
        moving = torch.zeros_like(closed)
        for s in S.MOVING:
            moving |= st == s
        arrived = moving & reached & cmd_done
        fw = self.finger_width()
        obj_tcp = torch.linalg.norm(obj[:, :3] - tcp_pos, dim=-1)
        new = st.clone()
        recover = torch.zeros_like(closed)
        for i in range(self.n):
            s, t = int(st[i]), float(self.t_state[i])
            pert = self.perturb[i]
            notice = pert["notice"] if (pert is not None and int(self.attempt[i]) == 0) else "close"
            if s == S.ABOVE_CUBE and arrived[i]:
                new[i] = S.DESCEND
            elif s == S.DESCEND:
                if arrived[i]:
                    new[i] = S.CLOSE
                elif t > p["descend_timeout_s"]:  # blocked (fingers on the object or a neighbour)
                    self._event(i, "miss_descend")
                    recover[i] = True
            elif s == S.CLOSE and t > p["close_wait_s"]:
                held = bool(fw[i] > self.grasp_w[i] - p["miss_tol"])
                self.obj_z_closed[i] = obj[i, 2]
                if int(self.attempt[i]) == 0:
                    self.first_held[i] = held
                if held:
                    new[i] = S.LIFT
                else:
                    self._event(i, "miss_close")
                    if notice == "close":
                        recover[i] = True
                    else:
                        self.pending_miss[i] = True
                        new[i] = S.LIFT
            elif s == S.LIFT:
                rose = float(tcp_pos[i, 2]) > float(self.grasp_z[i]) + 0.03
                if self.pending_miss[i]:
                    if arrived[i]:
                        if notice == "lift":
                            recover[i] = True
                        else:
                            new[i] = S.CARRY
                elif rose and float(obj[i, 2]) < float(self.obj_z_closed[i]) + 0.015:
                    self._event(i, "slip_lift")
                    recover[i] = True
                elif arrived[i]:
                    new[i] = S.CARRY
            elif s in (S.CARRY, S.LOWER):
                if self.pending_miss[i]:
                    if s == S.CARRY and t > pert["carry_notice_s"]:
                        recover[i] = True
                    elif arrived[i]:
                        recover[i] = True
                elif float(obj_tcp[i]) > 0.05:
                    self._event(i, "drop_" + S.NAMES[s])
                    recover[i] = True
                elif arrived[i]:
                    new[i] = s + 1
            elif s == S.OPEN and t > p["open_wait_s"]:
                new[i] = S.RETREAT
            elif s == S.RETREAT and arrived[i]:
                new[i] = S.DONE
            elif s == S.R_OPEN and t > p["open_wait_s"]:
                new[i] = S.R_RISE
            elif s == S.R_RISE and arrived[i]:
                if int(self.retries[i]) >= p["max_retries"]:
                    self.fail_state[i] = S.R_RISE
                    new[i] = S.FAILED
                else:
                    self.retries[i] += 1
                    self.attempt[i] += 1
                    self._plan_pending[i] = True
                    self.grasp_off[i] = 0.0
                    new[i] = S.ABOVE_CUBE
            if recover[i]:
                self._event(i, "recover")
                self.pending_miss[i] = False
                new[i] = S.R_OPEN
        timeout = (new == st) & (st != S.DONE) & (st != S.FAILED) & (self.t_state > p["state_timeout_s"])
        self.fail_state = torch.where(timeout & (self.fail_state < 0), st, self.fail_state)
        new = torch.where(timeout, torch.full_like(st, S.FAILED), new)
        self.t_state = torch.where(new != st, torch.zeros_like(self.t_state), self.t_state)
        self.state = new
        self.step_i += 1

        q_des = torch.maximum(torch.minimum(q_des, self.q_hi), self.q_lo)
        if p["max_joint_speed"] is not None:
            step = p["max_joint_speed"] * self.dt
            q_des = self.q_cmd + (q_des - self.q_cmd).clamp(-step, step)
        self.q_cmd = q_des.clone()
        width = width.clamp(0.0, piper.GRIPPER_WIDTH_MAX)
        return torch.cat([q_des, width[:, None]], -1)

    def _bottom(self) -> torch.Tensor:
        """Object bottom height at the last grasp plan (0 for an object resting on the table)."""
        return self.obj_bottom.clamp_min(0.0)
