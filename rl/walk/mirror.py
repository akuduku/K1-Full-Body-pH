r"""Left/right mirror of the walk agent's samples, for PPO's mirror augmentation (rsl-rl symmetry_cfg).

Copied from the team's walk training so that the pH run mirrors exactly as theirs does:
  * joint map: RL_Core rl_core/envs/k1_skill.py mirror_joints, MIRRORED_SIGNS (rl_core 25f077e)
  * actor and critic maps: RL_Core k1_skill.py mirror_actor / mirror_critic, k1_sprint/env.py mirror_actor_obs,
    mirror_critic_obs, mirror (eric.plass/k1_sprint 06e1181), with one history frame (WalkEnv has no history)
rl/walk/tests/test_mirror.py checks the copy against those functions (when they can be imported) and against a
table recorded from them (tests/data/mirror_golden.npz).

Layouts (rl/walk/contract.py observe, rl/walk/task.py critic_extra), in the team's order:
  actor  (75): gyro 3 | gravity 3 | theta - HOME 22 | qd 22 | last action 22 | request (vx, vy, wz) 3
  critic (90): the actor's 75 | trunk velocity 3 | foot height (L, R) | air time (L, R) | contact (L, R) | foot forces 2 x 3

Used as rsl-rl's data_augmentation_func: "rl.walk.mirror:mirror", called as mirror(env=..., obs=..., actions=...).
"""

from __future__ import annotations

import torch
from tensordict import TensorDict

# joints whose axis flips sign in a left/right mirror (joint order of rl/walk/contract.py = the team's joint_names)
MIRRORED_SIGNS = (0, 3, 5, 7, 9, 11, 12, 15, 17, 18, 21)
ACTOR_DIM, CRITIC_DIM = 75, 90


def mirror_joints(x: torch.Tensor) -> torch.Tensor:
    """Swap left and right joints (22 values) and flip the mirrored axes."""
    out = torch.cat([x[:, 0:2], x[:, 6:10], x[:, 2:6], x[:, 16:22], x[:, 10:16]], dim=1)
    out[:, list(MIRRORED_SIGNS)] *= -1.0
    return out


def mirror_actor(obs: torch.Tensor) -> torch.Tensor:
    if obs.shape[1] != ACTOR_DIM:
        raise ValueError(f"mirror_actor: {obs.shape[1]} inputs, expected {ACTOR_DIM} (the gait clock has no mirror map)")
    flip = obs.new_tensor([1.0, -1.0, 1.0])
    return torch.cat([
        obs[:, 0:3] * -flip,                                   # gyro: roll and yaw rates flip
        obs[:, 3:6] * flip,                                    # gravity: y flips
        mirror_joints(obs[:, 6:28]),                           # joint angles
        mirror_joints(obs[:, 28:50]),                          # joint speeds
        mirror_joints(obs[:, 50:72]),                          # last action
        obs[:, 72:75] * obs.new_tensor([1.0, -1.0, -1.0]),     # request: vy and wz flip
    ], dim=1)


def mirror_critic(obs: torch.Tensor) -> torch.Tensor:
    if obs.shape[1] != CRITIC_DIM:
        raise ValueError(f"mirror_critic: {obs.shape[1]} inputs, expected {CRITIC_DIM}")
    flip = obs.new_tensor([1.0, -1.0, 1.0])
    forces = obs[:, 84:90]
    return torch.cat([
        mirror_actor(obs[:, :75]),
        obs[:, 75:78] * flip,                                  # trunk velocity: y flips
        obs[:, [79, 78]], obs[:, [81, 80]], obs[:, [83, 82]],  # foot height, air time, contact: swap the feet
        forces[:, 3:6] * flip, forces[:, 0:3] * flip,          # foot forces: swap, y flips (sign-log keeps the sign)
    ], dim=1)


def mirror(env=None, obs: TensorDict | None = None, actions: torch.Tensor | None = None):
    """rsl-rl symmetry augmentation: every sample followed by its left/right mirror (WalkEnv's keys policy, critic)."""
    del env
    if obs is not None:
        n = obs.batch_size[0]
        obs = TensorDict({"policy": torch.cat([obs["policy"], mirror_actor(obs["policy"])]),
                          "critic": torch.cat([obs["critic"], mirror_critic(obs["critic"])])},
                         batch_size=[2 * n], device=obs.device)
    if actions is not None:
        actions = torch.cat([actions, mirror_joints(actions)])
    return obs, actions
