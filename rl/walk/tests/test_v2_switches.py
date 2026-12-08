r"""walk-ph-v2's switches (Journal step 21): with all of them off the environment is walk-ph-v1's, bit for bit; each
switch does what it says.

    python -m pytest rl/walk/tests/test_v2_switches.py -q
"""

from __future__ import annotations

import importlib.util
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from ph_k1 import servo  # noqa: E402
from rl.walk import contract as C  # noqa: E402
from rl.walk.env import TEAM_START_VELOCITY, WalkConfig, WalkEnv, quiet  # noqa: E402
from rl.walk.evaluate import WalkEval  # noqa: E402
from rl.walk.task import REWARDS  # noqa: E402

GOLDEN = Path(__file__).with_name("data") / "walk_v1_golden.npz"


def cfg(**changes) -> WalkConfig:
    return replace(WalkConfig(num_envs=8, device="cpu", seed=3), **changes)


def test_all_switches_off_is_walk_ph_v1_bit_for_bit():
    """The recording of commit 11922e4 (the code walk-ph-v1 trained with): observations, rewards, dones, the plant
    state and every reward term of 80 steps with seeded random actions must come out the same."""
    golden = np.load(GOLDEN)
    if str(golden["profile"]) != servo.PROFILE:
        pytest.skip(f"recorded with motor profile {golden['profile']}, this process has {servo.PROFILE}")
    spec = importlib.util.spec_from_file_location("make_v1_golden", Path(__file__).with_name("make_v1_golden.py"))
    maker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(maker)
    threads = torch.get_num_threads()
    try:
        now = maker.record()
    finally:
        torch.set_num_threads(threads)
    assert list(now["term_names"]) == list(golden["term_names"])
    for key in ("obs", "critic", "reward", "dones", "q", "terms"):
        assert np.array_equal(now[key], golden[key]), f"{key} differs from walk-ph-v1's environment"


def test_energy_off_removes_exactly_the_energy_part_of_the_reward():
    from rl.walk.train import rewards_with_energy

    assert rewards_with_energy(REWARDS["energy"]) == REWARDS
    assert "energy" not in rewards_with_energy(0.0)

    def run(rewards):       # one env after the other: WalkEnv seeds torch's global generator, which both would share
        env, gen, out = WalkEnv(cfg(rewards=rewards)), torch.Generator().manual_seed(0), []
        for _ in range(3):
            _, r, _, extras = env.step(torch.randn(8, 22, generator=gen))
            out.append((r, extras["terms"]))
        return out

    for (r_on, t_on), (r_off, t_off) in zip(run(dict(REWARDS)), run(rewards_with_energy(0.0))):
        assert "energy" not in t_off
        part = REWARDS["energy"] * t_on["energy"] * C.POLICY_DT
        torch.testing.assert_close(r_on - r_off, part, rtol=1e-4, atol=1e-6)


def test_the_curriculum_raises_after_few_falls_holds_after_many_and_stops_at_one():
    env = WalkEnv(cfg(curriculum=True, command_scale=0.3, curriculum_every=5))
    env.curriculum_window = {"steps": 4, "ended": 10, "fell": 2}          # 20 % falls: at the gate
    assert env._curriculum_step() == {"Curriculum/fall_share": 0.2}
    assert env.task.command_scale == pytest.approx(0.4) and env.cfg.command_scale == pytest.approx(0.4)
    env.curriculum_window = {"steps": 4, "ended": 10, "fell": 3}          # 30 %: hold
    env._curriculum_step()
    assert env.task.command_scale == pytest.approx(0.4)
    env.curriculum_window = {"steps": 2, "ended": 10, "fell": 0}          # window not full yet: nothing happens
    assert env._curriculum_step() == {}
    assert env.task.command_scale == pytest.approx(0.4)
    env.task.command_scale = 0.95
    env.curriculum_window = {"steps": 4, "ended": 10, "fell": 0}
    env._curriculum_step()
    assert env.task.command_scale == pytest.approx(1.0)
    env.curriculum_window = {"steps": 4, "ended": 10, "fell": 0}
    env._curriculum_step()
    assert env.task.command_scale == pytest.approx(1.0)


def test_the_curriculum_runs_inside_step_and_its_scale_survives_a_checkpoint():
    env = WalkEnv(quiet(cfg(), curriculum=True, command_scale=0.3, curriculum_every=2))
    zero = torch.zeros(8, 22)
    for _ in range(2):                       # standing still for 2 steps: nobody falls, the window passes
        _, _, _, extras = env.step(zero)
    assert extras["log"]["Curriculum/fall_share"] == 0.0
    assert env.task.command_scale == pytest.approx(0.4)
    fresh = WalkEnv(quiet(cfg(), curriculum=True, command_scale=0.3))
    fresh.load_curriculum_state(env.curriculum_state())
    assert fresh.task.command_scale == pytest.approx(0.4)


def test_the_start_velocity_is_given_once_at_the_first_step_after_a_reset():
    env = WalkEnv(cfg(start_velocity=TEAM_START_VELOCITY, push_dv=0.0))
    ref = WalkEnv(cfg(push_dv=0.0))
    assert bool(env.start_pending.all())
    for i, (lo, hi) in enumerate(TEAM_START_VELOCITY):
        assert bool((env.start_dv[:, i] >= lo).all() and (env.start_dv[:, i] <= hi).all())
    given = env.start_dv.clone()
    zero = torch.zeros(8, 22)
    env.step(zero)
    ref.step(zero)
    assert not bool(env.start_pending.any())
    gained = env.sig.lin_vel_w[:, :2] - ref.sig.lin_vel_w[:, :2]       # world velocity the shove left after 20 ms
    big = given[:, :2].abs() > 0.3
    assert bool((torch.sign(gained[big]) == torch.sign(given[:, :2][big])).all())
    assert env._shoves() is None                                       # no second shove, no pushes in this cfg
    env._reset_idx(torch.tensor([2, 5]))
    assert env.start_pending.tolist() == [i in (2, 5) for i in range(8)]


def test_evaluation_and_video_stay_as_in_v1():
    c = cfg(start_velocity=TEAM_START_VELOCITY, curriculum=True)
    q = quiet(c)
    assert q.start_velocity is None and q.curriculum is False
    e = WalkEval(c, robots=4)
    assert e.cfg.start_velocity is None and e.cfg.curriculum is False


def test_the_new_log_keys_are_there_and_finite():
    env = WalkEnv(cfg(num_envs=16))
    gen = torch.Generator().manual_seed(1)
    seen: dict = {}
    for _ in range(60):
        _, _, _, extras = env.step(1.5 * torch.randn(16, 22, generator=gen))
        seen.update(extras["log"])
    for key in ("EpisodeRate/total", "EpisodeRate/air_time", "Episode_Termination/tilt",
                "Episode_Termination/ground", "Episode_Termination/low_trunk", "Metrics/single_support_share",
                "Metrics/speed_along_mps", "Metrics/speed_along_ratio", "Curriculum/command_scale"):
        assert key in seen, key
    for key, value in seen.items():
        assert bool(torch.isfinite(torch.as_tensor(value, dtype=torch.float64)).all()), key


def test_the_presets():
    from rl.walk.train import PRESETS

    v1, v2 = PRESETS["walk-ph-v1"], PRESETS["walk-ph-v2"]
    assert v1["profile"] == "k1_skill_cfg"
    assert v1["args"]["command_scale"] == 1.0 and v1["args"]["energy_weight"] == REWARDS["energy"]
    assert not v1["args"]["curriculum"] and not v1["args"]["start_velocity"]
    assert v2["args"]["energy_weight"] == 0.0 and v2["args"]["curriculum"] and v2["args"]["start_velocity"]
    assert v2["args"]["command_scale"] == 0.3
