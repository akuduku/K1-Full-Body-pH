r"""The A1 arm-raise task, written once: the request, where the right arm should be, what a step costs, the scores.

The robot stands (the stand task) and, while a 0/1 request is on, raises the right arm forward to horizontal, holds
it, and lowers it when the request goes off.  A known-answer test of the gradient learner: the arm's PD spring is soft
(kp 3.95 N.m/rad) against gravity (1.55 N.m at horizontal), so a target of "horizontal" leaves the arm about 21 deg
low (rule A); the gravity-corrected target (rule B) is horizontal plus holding torque / kp.

No plant lives in this file (as rl/walk/task.py).  Both environments use it:

    rl/arm/env.py                           the C++ plant: scoring, evaluation, export, video
    Model Based RL mbrl/grad/arm_env.py     the Python plant: autograd through plant and cost

    task = ArmTask(model)
    mem  = task.new_memory(B, rand, "train" | "score")      # request, its timer, episode time, the reference
    mem  = task.update_request(mem, dt, rand, schedule)      # between control steps only
    mem  = task.advance_reference(mem, dt)                   # the damped spring towards the request's goal
    terms = task.terms(...); reward = task.reward(terms, dt) # this step's cost (what the learner differentiates)

The memory is never written in place: every call returns a new dict, so a state can be kept and put back (the
learner's backward pass replays every control step with the memory it had).

The cost (design A1, decisions D1, D2): the stand task's eleven smooth terms with its weights, against ONE reference
pose x_opt(t) = the home pose with the reference in the right shoulder pitch: `similar_to_default` is the distance to
x_opt (not to home), `action_excess` leaves the four right-arm actions out (holding horizontal needs about -2.2), and
`arm_track` = (right shoulder pitch - reference)^2 is added.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from ph_k1.dynamics import forward_kinematics, generalized_force, gravity_wrenches
from ph_k1 import firmware as fwm
from rl.stand.env import REWARDS as STAND_REWARDS

from . import contract as C

SMOOTH = ("orientation", "base_height", "base_lin_vel", "base_ang_vel", "joint_vel", "joint_acc", "action_rate",
          "similar_to_default", "joint_limits", "action_excess", "copper_loss", "arm_track")
STATE_TERMS = ("orientation", "base_height", "similar_to_default", "arm_track")   # read only the pose: term 2
RIGHT_ARM_BODIES = ("Right_Arm_1", "Right_Arm_2", "Right_Arm_3", "right_hand_link")   # the plant's names


@dataclass(frozen=True)
class ArmParams:
    tau_s: float = 0.35                  # the reference's time constant (>= 0.33 s: the firmware's 6 rad/s arm slew)
    goal_rad: float = -math.pi / 2       # right shoulder pitch with the request on: forward, horizontal
    train_on_s: tuple = (1.0, 2.0)       # training: request on this long ...
    train_off_s: tuple = (0.5, 2.5)      # ... then off this long (about half the robot-steps on)
    score_first_s: float = 3.0           # scoring: first request at 3 s, on 1.5 s, off 4.5 s: 10 per 60 s
    score_on_s: float = 1.5
    score_off_s: float = 4.5
    w_track: float = 2.0                 # arm_track's weight per rad^2 per second (set in stage S6)
    cost: str = "a1"                     # "a1": one reference pose (D1, D2); "stand+track": the stand cost with
                                         # arm_track on top (alternative C1, run once in S4: the arm stops short)
    hold_tail_s: float = 0.5             # hold error and hold action: the last 0.5 s of each request
    near_deg: float = 5.0                # a completed raise: within 5 deg of the reference ...
    hold_min_s: float = 1.0              # ... for at least 1 s while requested ...
    home_deg: float = 10.0               # ... then back within 10 deg of home ...
    back_s: float = 1.0                  # ... at most 1 s after the request ends, no fall


class ArmTask:
    def __init__(self, model, params: ArmParams | None = None, dtype=torch.float32, device="cpu"):
        self.p = params or ArmParams()
        self.dtype, self.device = dtype, torch.device(device)
        T = lambda a: torch.as_tensor(a, dtype=dtype, device=self.device)  # noqa: E731
        self.default_qpos = T(C.DEFAULT_QPOS)
        self.home_rsp = float(C.DEFAULT_QPOS[C.RSP])
        self.jnt_low, self.jnt_high = T(model.jnt_low), T(model.jnt_high)
        if self.p.cost not in ("a1", "stand+track"):
            raise ValueError(f"cost {self.p.cost!r}: a1 or stand+track")
        mask = torch.ones(C.NUM_ACTIONS, dtype=dtype, device=self.device)
        if self.p.cost == "a1":
            mask[list(C.RIGHT_ARM_ACTIONS)] = 0.0
        self.excess_mask = mask                                   # action_excess without the right arm (a1)
        self.weights = {k: STAND_REWARDS[k] for k in SMOOTH if k != "arm_track"}
        self.weights["arm_track"] = -self.p.w_track
        kp, _ = fwm.gains(model, C.GAINS)
        self.kp_rsp = float(kp[C.RSP])
        self.action_scale_rsp = float(C.ACTION_SCALE[C.RSP])
        self._holding_table(model)

    # ------------------------------------------------------------------ the request and the reference
    def new_memory(self, B: int, rand, schedule: str = "train") -> dict:
        z = torch.zeros(B, dtype=self.dtype, device=self.device)
        timer = rand(B) * self.p.train_off_s[1] if schedule == "train" else z.clone()   # staggered first requests
        return {"t": z.clone(), "request": z.clone(), "timer": timer, "ref": z + self.home_rsp}

    def reset_memory(self, mem: dict, ids: torch.Tensor, rand, schedule: str = "train") -> dict:
        """Rows `ids` start a new episode: time 0, request off, the arm's reference at home."""
        out = {k: v.clone() for k, v in mem.items()}
        n = int(ids.numel())
        if n == 0:
            return out
        out["t"][ids] = 0.0
        out["request"][ids] = 0.0
        out["ref"][ids] = self.home_rsp
        out["timer"][ids] = rand(n) * self.p.train_off_s[1] if schedule == "train" else 0.0
        return out

    def update_request(self, mem: dict, dt: float, rand, schedule: str = "train") -> dict:
        """One control step later: the episode time, and the request (train: random on/off times; score: fixed)."""
        p = self.p
        t = mem["t"] + dt
        if schedule == "score":
            phase = t - p.score_first_s + 0.5 * dt      # mid-step: the summed time's rounding cannot move an edge
            on = (phase >= 0) & (torch.remainder(phase, p.score_on_s + p.score_off_s) < p.score_on_s)
            return {**mem, "t": t, "request": on.to(self.dtype)}
        timer = mem["timer"] - dt
        flip = timer <= 0
        request = torch.where(flip, 1.0 - mem["request"], mem["request"])
        B = t.shape[0]
        on_draw = p.train_on_s[0] + (p.train_on_s[1] - p.train_on_s[0]) * rand(B)
        off_draw = p.train_off_s[0] + (p.train_off_s[1] - p.train_off_s[0]) * rand(B)
        timer = torch.where(flip, torch.where(request > 0.5, on_draw, off_draw), timer)
        return {**mem, "t": t, "request": request, "timer": timer}

    def advance_reference(self, mem: dict, dt: float) -> dict:
        """The right shoulder pitch's reference moves 1 - exp(-dt/tau) of the way to its goal (a damped spring)."""
        goal = mem["request"] * self.p.goal_rad + (1.0 - mem["request"]) * self.home_rsp
        ref = mem["ref"] + (goal - mem["ref"]) * (1.0 - math.exp(-dt / self.p.tau_s))
        return {**mem, "ref": ref}

    def pose_ref(self, mem: dict) -> torch.Tensor:
        """What similar_to_default measures against: x_opt (a1), or the home pose (stand+track)."""
        return self.x_opt(mem) if self.p.cost == "a1" else self.default_qpos.expand(mem["ref"].shape[0], -1)

    def x_opt(self, mem: dict) -> torch.Tensor:
        """(B,22) the reference pose: home, with the reference in the right shoulder pitch."""
        B = mem["ref"].shape[0]
        x = self.default_qpos.expand(B, -1)
        sel = torch.zeros(C.NUM_ACTIONS, dtype=self.dtype, device=self.device)
        sel[C.RSP] = 1.0
        return x * (1 - sel) + mem["ref"][:, None] * sel

    # ------------------------------------------------------------------ the cost
    def terms(self, theta, qd, prev_qd, gravity_b, height, stand_height, v_body, gyro, a, a_last, copper_w,
              mem: dict, policy_dt: float) -> dict:
        """This control step's unweighted terms (B,) each.  theta, qd, prev_qd (B,22) real order at the step's end;
        gravity_b (B,3) projected gravity; a, a_last (B,22) sim order (this and the last action)."""
        return {
            "orientation": gravity_b[:, :2].square().sum(-1),
            "base_height": (height - stand_height).square(),
            "base_lin_vel": v_body.square().sum(-1),
            "base_ang_vel": gyro.square().sum(-1),
            "joint_vel": qd.square().sum(-1),
            "joint_acc": ((qd - prev_qd) / policy_dt).square().sum(-1),
            "action_rate": (a - a_last).square().sum(-1),
            "similar_to_default": (theta - self.pose_ref(mem)).abs().sum(-1),
            "joint_limits": ((self.jnt_low - theta).clamp_min(0) + (theta - self.jnt_high).clamp_min(0)).sum(-1),
            "action_excess": (((a.abs() - 1.0).clamp_min(0) * self.excess_mask).sum(-1)).clamp(max=10.0),
            "copper_loss": copper_w,
            "arm_track": (theta[:, C.RSP] - mem["ref"]).square(),
        }

    def weighted(self, terms: dict, policy_dt: float) -> torch.Tensor:
        """(len(SMOOTH), B): each term x its weight x the policy step (the reward's parts)."""
        return torch.stack([self.weights[k] * terms[k] * policy_dt for k in SMOOTH])

    def state_terms(self, theta, gravity_b, height, stand_height, mem: dict) -> torch.Tensor:
        """(B, len(STATE_TERMS)) >= 0: what the pose costs per second if it stayed (term 2's pose part)."""
        return torch.stack((-self.weights["orientation"] * gravity_b[:, :2].square().sum(-1),
                            -self.weights["base_height"] * (height - stand_height).square(),
                            -self.weights["similar_to_default"] * (theta - self.pose_ref(mem)).abs().sum(-1),
                            -self.weights["arm_track"] * (theta[:, C.RSP] - mem["ref"]).square()), -1)

    # ------------------------------------------------------------------ gravity and the hand rules
    def _holding_table(self, model, n: int = 361) -> None:
        """The torque the right shoulder pitch motor must give to hold the arm still at each angle (the other joints
        at home, trunk upright), from the model's masses and kinematics: -(gravity's generalized force)."""
        dt = torch.float64
        angles = torch.linspace(-math.pi, 0.5, n, dtype=dt)
        q = torch.zeros(n, 7 + C.NUM_ACTIONS, dtype=dt)
        q[:, 2], q[:, 3] = 0.55, 1.0
        q[:, 7:] = torch.as_tensor(C.DEFAULT_QPOS, dtype=dt)
        q[:, 7 + C.RSP] = angles
        m64 = model if model.dtype == dt else _model64(model)
        kin = forward_kinematics(m64, q.to(m64.device))
        hold = -generalized_force(kin, gravity_wrenches(m64, kin))[:, 6 + C.RSP]
        self._tab_angle = angles.to(self.dtype).to(self.device)
        self._tab_hold = hold.to(self.dtype).to(self.device)

    def holding_torque(self, angle: torch.Tensor) -> torch.Tensor:
        """Holding torque [N.m] at the right shoulder pitch angle(s), linear between the table's points."""
        a = angle.clamp(float(self._tab_angle[0]), float(self._tab_angle[-1]))
        x = (a - self._tab_angle[0]) / (self._tab_angle[1] - self._tab_angle[0])
        i = x.floor().long().clamp(0, self._tab_angle.numel() - 2)
        w = x - i.to(x.dtype)
        return self._tab_hold[i] * (1 - w) + self._tab_hold[i + 1] * w

    def rule_target(self, ref: torch.Tensor, rule: str) -> torch.Tensor:
        """The hand rules' PD target for the right shoulder pitch: A = the reference; B = the reference plus the
        holding torque / kp (the target that makes the soft PD spring hold the arm at the reference at rest)."""
        if rule == "A":
            return ref
        if rule == "B":
            return ref + self.holding_torque(ref) / self.kp_rsp
        raise ValueError(f"rule {rule!r}: A or B")

    def rule_action(self, ref: torch.Tensor, rule: str) -> torch.Tensor:
        """The action entry (C.RSP_ACTION) that decodes to rule_target: (target - home) / action scale."""
        return (self.rule_target(ref, rule) - self.home_rsp) / self.action_scale_rsp


def _model64(model):
    from ph_k1.model import load_k1
    return load_k1(dtype=torch.float64, device="cpu")


def arm_height_energy(model, q: torch.Tensor, q_home: torch.Tensor) -> torch.Tensor:
    """(B,) the right arm's gravity energy above the home pose [J] (the four right-arm bodies), from the model."""
    names = list(model.body_names)      # the plant's own names: Right_Arm_1..3 and right_hand_link (1.58 kg)
    ids = [names.index(n) for n in RIGHT_ARM_BODIES]
    g = 9.81

    def pe(qq):
        kin = forward_kinematics(model, qq)
        return (model.mass[ids][None, :] * g * kin.com[:, ids, 2]).sum(-1)

    return pe(q) - pe(q_home)


class ArmScore:
    """The scores, counted per robot (no derivative): requests ended, completed raises, the hold error and hold action
    over the last hold_tail_s of each request.  update() once per control step; reset(ids) when robots restart."""

    def __init__(self, B: int, params: ArmParams, policy_dt: float, device="cpu", home_rad: float = float(C.DEFAULT_QPOS[C.RSP])):
        self.p, self.dt, self.B, self.home_rad = params, policy_dt, B, home_rad
        self.n_tail = max(1, int(round(params.hold_tail_s / policy_dt)))
        dev = torch.device(device)
        f = lambda: torch.zeros(B, dtype=torch.float64, device=dev)  # noqa: E731
        self.err_ring = torch.zeros(B, self.n_tail, dtype=torch.float64, device=dev)
        self.act_ring = torch.zeros(B, self.n_tail, dtype=torch.float64, device=dev)
        self.k = 0
        self.near, self.after = f(), f()
        self.was_on = torch.zeros(B, dtype=torch.bool, device=dev)
        self.pending = torch.zeros(B, dtype=torch.bool, device=dev)
        self.requests, self.completed, self.err_sum, self.act_sum, self.holds = f(), f(), f(), f(), f()

    def reset(self, ids: torch.Tensor) -> None:
        for t in (self.near, self.after):
            t[ids] = 0.0
        self.was_on[ids] = False
        self.pending[ids] = False

    @torch.no_grad()
    def update(self, rsp_angle, rsp_action, request, ref, fallen) -> None:
        """One control step: rsp_angle, rsp_action, ref (B,) after the step; request (B,) 0/1; fallen (B,) bool."""
        p = self.p
        rsp_angle, rsp_action, ref = (x.detach().double() for x in (rsp_angle, rsp_action, ref))
        on = request.detach() > 0.5
        ended = self.was_on & ~on               # the request ended before this step: the ring holds its last steps
        if bool(ended.any()):
            zero = torch.zeros_like(self.err_sum)
            self.requests += ended.double()
            self.err_sum += torch.where(ended, self.err_ring.mean(-1), zero)
            self.act_sum += torch.where(ended, self.act_ring.mean(-1), zero)
            self.holds += ended.double()
            self.pending = torch.where(ended, self.near >= p.hold_min_s - 1e-9, self.pending)
            self.after = torch.where(ended, zero, self.after)
            self.near = torch.where(ended, zero, self.near)
        if bool(on.any()):                      # the ring: the last hold_tail_s of the request (rows with it on)
            slot = self.k % self.n_tail
            self.err_ring[:, slot] = torch.where(on, torch.rad2deg((rsp_angle - p.goal_rad).abs()), self.err_ring[:, slot])
            self.act_ring[:, slot] = torch.where(on, rsp_action, self.act_ring[:, slot])
            self.k += 1
        near = torch.rad2deg((rsp_angle - ref).abs()) <= p.near_deg
        self.near = torch.where(on & near, self.near + self.dt, self.near)
        home = torch.rad2deg((rsp_angle - self.home_rad).abs()) <= p.home_deg
        back = self.pending & home & ~on
        self.completed += back.double()
        self.after = torch.where(self.pending & ~on, self.after + self.dt, self.after)
        self.pending = self.pending & ~back & (self.after <= p.back_s) & ~fallen.detach().bool()
        self.was_on = on

    def summary(self) -> dict:
        holds = self.holds.sum().clamp_min(1.0)
        return {"requests": float(self.requests.sum()), "raises_completed": float(self.completed.sum()),
                "raises_completed_per_robot": float(self.completed.mean()),
                "hold_error_deg": float(self.err_sum.sum() / holds), "hold_action": float(self.act_sum.sum() / holds)}
