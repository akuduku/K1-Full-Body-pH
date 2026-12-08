"""Record walk-ph-v1's environment (WalkConfig() with every later switch off) for test_v2_switches.py.

Run once with the code of commit 11922e4 (the code walk-ph-v1 trained with), before the v2 switches were added:
    python rl/walk/tests/make_v1_golden.py            -> rl/walk/tests/data/walk_v1_golden.npz
80 policy steps of 16 robots on the CPU, seeded random actions; stores observations, rewards, dones, the trunk
state and every reward term, and the motor profile it was made with."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from ph_k1 import servo  # noqa: E402
from rl.walk.env import WalkConfig, WalkEnv  # noqa: E402

OUT = Path(__file__).with_name("data") / "walk_v1_golden.npz"
STEPS, ROBOTS, SEED = 80, 16, 5


def record() -> dict:
    torch.set_num_threads(1)
    env = WalkEnv(WalkConfig(num_envs=ROBOTS, device="cpu", seed=SEED, energy_every=0))
    gen = torch.Generator().manual_seed(123)
    out = {k: [] for k in ("obs", "critic", "reward", "dones", "q", "terms")}
    for _ in range(STEPS):
        a = 1.5 * torch.randn(ROBOTS, env.num_actions, generator=gen)
        obs, reward, dones, extras = env.step(a)
        out["obs"].append(obs["policy"].numpy().copy())
        out["critic"].append(obs["critic"].numpy().copy())
        out["reward"].append(reward.numpy().copy())
        out["dones"].append(dones.numpy().copy())
        out["q"].append(env.plant.q.numpy().copy())
        out["terms"].append(np.stack([extras["terms"][k].numpy() for k in sorted(extras["terms"])]))
    rec = {k: np.stack(v) for k, v in out.items()}
    rec["term_names"] = np.array(sorted(extras["terms"]))
    rec["profile"] = np.array(servo.PROFILE)
    return rec


if __name__ == "__main__":
    a, b = record(), record()
    same = all(np.array_equal(a[k], b[k]) for k in a)
    print(f"two recordings identical: {same}; falls in the recording: {int(a['dones'].sum())}")
    if not same:
        sys.exit("not deterministic on this machine: no golden file written")
    OUT.parent.mkdir(exist_ok=True)
    np.savez_compressed(OUT, **a)
    print(f"wrote {OUT} (profile {a['profile']})")
