r"""A1 on the port-Hamiltonian K1's C++ plant: raise the right arm forward on a 0/1 request (rl/arm/task.py).

The stand environment (rl/stand/env.py: plant, firmware command path, pushes, noise, gain errors, falls) with the arm
task on top:

  * 73 inputs (rl/arm/contract.py: the stand's 72, then the request);
  * the reward: rl/arm/task.py's smooth terms against the reference pose x_opt(t) (the same function the
    differentiable plant uses, Model Based RL mbrl/grad/arm_env.py), plus the stand's counted terms (alive,
    feet_grounded, undesired_contacts, termination) with the stand's weights;
  * the task's memory (request, reference) moves on between control steps, as in GradArm.between_steps(): the
    observation and the cost of a step see the request and reference after that update;
  * the scores (rl/arm/task.py ArmScore): requests ended, completed raises, hold error and hold action.

Episodes last 60 s (D5).  `schedule`: "train" (random request times) or "score" (10 requests in 60 s).
No per-joint energy book here: the C++ plant books per robot (the shoulder's own joules come from the Python plant).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
from tensordict import TensorDict

from rl.stand.env import REWARDS as STAND_REWARDS
from rl.stand.env import StandConfig, StandEnv

from . import contract as C
from .task import SMOOTH, ArmParams, ArmScore, ArmTask

COUNTED = ("undesired_contacts", "feet_grounded", "alive", "termination")   # no derivative: the stand's weights


def rewards_for(params: ArmParams) -> dict:
    """The weights: rl/arm/task.py's for the smooth terms (arm_track = -params.w_track), the stand's for the rest."""
    return {**{k: STAND_REWARDS[k] for k in SMOOTH if k != "arm_track"}, "arm_track": -params.w_track,
            **{k: STAND_REWARDS[k] for k in COUNTED}}


REWARDS = rewards_for(ArmParams())


@dataclass
class ArmConfig(StandConfig):
    episode_s: float = 60.0
    schedule: str = "train"          # "train": random request times; "score": 10 requests per 60 s
    params: ArmParams = field(default_factory=ArmParams)
    rewards: dict | None = None      # None: rewards_for(params); a dict changes single weights (ablations)


class ArmEnv(StandEnv):
    def __init__(self, cfg: ArmConfig | None = None):
        cfg = cfg or ArmConfig()
        if cfg.schedule not in ("train", "score"):
            raise ValueError(f"schedule {cfg.schedule!r}: train or score")
        if cfg.rewards is None:
            from dataclasses import replace
            cfg = replace(cfg, rewards=rewards_for(cfg.params))
        unknown = set(cfg.rewards) - set(REWARDS)
        if unknown:
            raise KeyError(f"unknown reward terms {sorted(unknown)}; known: {sorted(REWARDS)}")
        self.task, self.mem, self.score = None, None, None
        stand_rewards = {k: v for k, v in cfg.rewards.items() if k in STAND_REWARDS}
        super().__init__(_as_stand(cfg, stand_rewards))      # the stand env's checks see only its own terms
        self.cfg = cfg
        self.episode_sums = {k: torch.zeros(self.num_envs, dtype=self.dtype, device=self.device) for k in cfg.rewards}
        # self.contract stays the stand's (StandEnv.get_observations calls it with 72 inputs); the request is
        # appended in get_observations below, as rl/arm/contract.py Contract.observe does
        self.task = ArmTask(self.model, cfg.params, dtype=self.dtype, device=self.device)
        self.score = ArmScore(self.num_envs, cfg.params, cfg.policy_dt, self.device)
        self.mem = self.task.new_memory(self.num_envs, self._rand, cfg.schedule)
        self._tick()

    # ------------------------------------------------------------------ the task's memory
    def _rand(self, *shape) -> torch.Tensor:
        return torch.rand(*shape, dtype=self.dtype, device=self.device)

    def _tick(self) -> None:
        """One control step on for the request and the reference (GradArm.between_steps)."""
        dt = self.cfg.policy_dt
        self.mem = self.task.update_request(self.mem, dt, self._rand, self.cfg.schedule)
        self.mem = self.task.advance_reference(self.mem, dt)

    def _reset_idx(self, ids: torch.Tensor) -> None:
        super()._reset_idx(ids)
        if self.task is None or int(ids.numel()) == 0:      # StandEnv.__init__'s first reset: the task comes after
            return
        self.mem = self.task.reset_memory(self.mem, ids, self._rand, self.cfg.schedule)
        self.score.reset(ids)

    def restart(self) -> None:
        """Every robot starts a new episode (scores kept: the evaluation counts over one episode per robot)."""
        self._reset_idx(torch.arange(self.num_envs, device=self.device))
        self._tick()

    # --------------------------------------------------------- observations
    def get_observations(self) -> TensorDict:
        td = super().get_observations()
        if self.mem is None:
            return td
        r = self.mem["request"].reshape(-1, 1)
        actor = torch.cat((td["policy"], r.to(td["policy"].dtype)), -1)
        # the critic: the clean 73 inputs, then the stand's privileged 6 (trunk velocity, height, feet)
        crit = td["critic"]
        critic = torch.cat((crit[:, :C.S.OBS_DIM], r.to(crit.dtype), crit[:, C.S.OBS_DIM:]), -1)
        return TensorDict({"policy": actor, "critic": critic}, batch_size=[self.num_envs], device=self.device)

    # ----------------------------------------------------------------- step
    def step(self, actions: torch.Tensor):
        c = self.cfg
        a = torch.nan_to_num(actions.to(self.device, self.dtype)).clamp(-c.action_guard, c.action_guard)
        self.prev_actions = self.actions
        self.actions = a
        led = self.plant.ledger
        copper0, supplied0 = led.copper.clone(), led.supplied.clone()
        info = self.plant.policy_step(self.contract.decode(a), self.substeps, kp=self.kp, kd=self.kd,
                                      push_dv=self._pushes())
        nu = info.extra["nu"]
        self.prev_qd = self.qd
        self.qd, self.v_body, self.gyro = nu[:, 6:].clone(), nu[:, 3:6].clone(), info.extra["gyro"].clone()
        self.contact = info.contact_active.clone()
        led = self.plant.ledger
        copper_w = (led.copper - copper0) / c.policy_dt
        supplied_w = (led.supplied - supplied0) / c.policy_dt
        self.episode_length_buf += 1

        q = self.plant.q
        rp = self.contract.roll_pitch(q[:, 3:7])
        fell = (rp.abs() > C.TILT_ABORT).any(-1)
        low = q[:, 2] < c.min_trunk_height
        terminated = fell | low

        theta, g = q[:, 7:], self.contract.projected_gravity(q[:, 3:7])
        terms = self.task.terms(theta, self.qd, self.prev_qd, g, q[:, 2], self.stand_height, self.v_body, self.gyro,
                                a, self.prev_actions, copper_w, self.mem, c.policy_dt)
        stand = self._terms(copper_w, terminated)          # the counted terms, as the stand env counts them
        terms.update({k: stand[k] for k in COUNTED})
        reward = torch.zeros(self.num_envs, dtype=self.dtype, device=self.device)
        for k, w in c.rewards.items():
            v = w * terms[k] * c.policy_dt
            self.episode_sums[k] += v
            reward += v

        rsp, ref, request = theta[:, C.RSP], self.mem["ref"], self.mem["request"]
        self.score.update(rsp, a[:, C.RSP_ACTION], request, ref, terminated)
        timeout = (self.episode_length_buf >= self.max_episode_length) & ~terminated
        dones = terminated | timeout

        on = request > 0.5
        log = {
            "Metrics/copper_W": copper_w.mean(),
            "Metrics/supplied_W": supplied_w.mean(),
            "Metrics/tilt_deg": torch.rad2deg(rp.abs().amax(-1)).mean(),
            "Metrics/trunk_height_m": q[:, 2].mean(),
            "Metrics/arm_error_deg": torch.rad2deg((rsp - ref).abs()).mean(),
            "Metrics/request_share": on.to(self.dtype).mean(),
        }
        ids = dones.nonzero(as_tuple=False).squeeze(-1)
        if ids.numel() > 0:
            s = self.score.summary()
            log.update({"Metrics/hold_error_deg": s["hold_error_deg"], "Metrics/hold_action": s["hold_action"],
                        "Metrics/raises_completed": s["raises_completed_per_robot"]})
            for k, v in self.episode_sums.items():
                log[f"Episode_Reward/{k}"] = v[ids].mean()
            log["Episode_Termination/fell"] = fell[ids].to(self.dtype).mean()
            log["Episode_Termination/too_low"] = low[ids].to(self.dtype).mean()
            log["Episode_Termination/timeout"] = timeout[ids].to(self.dtype).mean()
            log["Episode/length_s"] = self.episode_length_buf[ids].to(self.dtype).mean() * c.policy_dt
            self._reset_idx(ids)
        self._tick()
        self.extras = {"time_outs": timeout, "log": log, "terms": terms, "terminated": terminated,
                       "supplied_W": supplied_w, "copper_W": copper_w, "request": request, "ref": ref,
                       "rsp_angle": rsp}
        return self.get_observations(), reward, dones, self.extras

    # ------------------------------------------------------------ snapshots
    def snapshot(self, rows: torch.Tensor | None = None) -> dict:
        snap = super().snapshot(rows)
        snap["mem"] = {k: (v if rows is None else v[rows]).clone() for k, v in self.mem.items()}
        return snap

    def restore(self, snap: dict, rows: torch.Tensor | None = None) -> None:
        super().restore(snap, rows)
        mem = {}
        for k, v in snap["mem"].items():
            old = self.mem[k].clone()
            if rows is None:
                mem[k] = v.to(old).clone()
            else:
                old[rows] = v.to(old)
                mem[k] = old
        self.mem = mem

    def config_dict(self) -> dict:
        d = super().config_dict()
        d["contract"].update(agent="arm (A1, no firmware agent)", obs_dim=C.OBS_DIM, request_column=C.REQUEST_COLUMN)
        d["schedule"] = self.cfg.schedule
        return d


def _as_stand(cfg: ArmConfig, rewards: dict) -> StandConfig:
    """The stand env's own config (its fields only) for StandEnv.__init__."""
    from dataclasses import fields
    keep = {f.name: getattr(cfg, f.name) for f in fields(StandConfig)}
    keep["rewards"] = rewards
    return StandConfig(**keep)


def quiet(cfg: ArmConfig, **changes) -> ArmConfig:
    """No pushes, no sensor noise, nominal gains, 20 ms delay (rl/stand/evaluate.py quiet)."""
    from dataclasses import replace
    return replace(cfg, obs_noise={}, push_dv=0.0, gain_dr=0.0, delay_ms=(20.0, 20.0), **changes)
