"""rl/walk/mirror.py is the team's left/right mirror (k1_sprint/env.py, RL_Core k1_skill.py), and an involution."""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from tensordict import TensorDict

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from rl.walk import mirror as M  # noqa: E402

GOLDEN = Path(__file__).with_name("data") / "mirror_golden.npz"
TEAM = REPO.parent  # RL Policy for pH: RL_Core/ and k1_sprint/ next to Full Body on the laptop


def _random(n=32, seed=3):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(n, 75, generator=g, dtype=torch.float64), torch.randn(n, 90, generator=g, dtype=torch.float64),
            torch.randn(n, 22, generator=g, dtype=torch.float64))


def test_mirror_twice_is_identity():
    actor, critic, act = _random()
    torch.testing.assert_close(M.mirror_actor(M.mirror_actor(actor)), actor, rtol=0, atol=0)
    torch.testing.assert_close(M.mirror_critic(M.mirror_critic(critic)), critic, rtol=0, atol=0)
    torch.testing.assert_close(M.mirror_joints(M.mirror_joints(act)), act, rtol=0, atol=0)


def test_matches_recorded_team_table():
    d = np.load(GOLDEN)
    t = lambda k: torch.from_numpy(d[k])  # noqa: E731
    torch.testing.assert_close(M.mirror_actor(t("actor")), t("actor_m"), rtol=0, atol=0)
    torch.testing.assert_close(M.mirror_critic(t("critic")), t("critic_m"), rtol=0, atol=0)
    torch.testing.assert_close(M.mirror_joints(t("actions")), t("actions_m"), rtol=0, atol=0)


def test_matches_team_functions_when_available():
    if not ((TEAM / "RL_Core").is_dir() and (TEAM / "k1_sprint" / "env.py").is_file()):
        pytest.skip("the team's RL_Core / k1_sprint are not next to Full Body (only on the laptop)")
    sys.path.insert(0, str(TEAM / "RL_Core"))
    sys.path.insert(0, str(TEAM / "k1_sprint"))
    try:
        from rl_core.envs.k1_skill import mirror_joints
        import env as ks
    except Exception as e:  # the team's stack needs mjlab etc.
        pytest.skip(f"team code not importable: {e}")
    actor, critic, act = _random(seed=11)
    torch.testing.assert_close(M.mirror_actor(actor), ks.mirror_actor_obs(actor), rtol=0, atol=0)
    torch.testing.assert_close(M.mirror_critic(critic), ks.mirror_critic_obs(critic), rtol=0, atol=0)
    torch.testing.assert_close(M.mirror_joints(act), mirror_joints(act), rtol=0, atol=0)


def test_augmentation_shapes_and_order():
    actor, critic, act = _random(n=8)
    obs = TensorDict({"policy": actor, "critic": critic}, batch_size=[8])
    out, a = M.mirror(env=None, obs=obs, actions=act)
    assert out.batch_size[0] == 16 and a.shape == (16, 22)
    torch.testing.assert_close(out["policy"][:8], actor)
    torch.testing.assert_close(out["policy"][8:], M.mirror_actor(actor))
    torch.testing.assert_close(a[8:], M.mirror_joints(act))


def test_gait_clock_inputs_are_refused():
    with pytest.raises(ValueError):
        M.mirror_actor(torch.zeros(2, 77))
