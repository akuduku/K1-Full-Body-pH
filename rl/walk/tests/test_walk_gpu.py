"""The walk training's GPU path, run by colab/setup_gpu.sh before any Kaggle walk run (PH_TEST_DEVICE=cuda).

walk-ph-speed (Kaggle T4, 4 Dec 2026) crashed in its first policy step: the energy book's batched solve
(ph_k1/solve.py) raised CUBLAS_STATUS_NOT_INITIALIZED on 4096 robots, after 16 min of setup whose tests never ran
rl/walk on the GPU.  This test steps WalkEnv with the energy book and the in-run evaluation on the test device.
"""

import math
import os
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

DEVICE = os.environ.get("PH_TEST_DEVICE", "cpu")
if DEVICE == "cuda" and not torch.cuda.is_available():
    pytest.skip("PH_TEST_DEVICE=cuda but no GPU", allow_module_level=True)
ROBOTS = 512 if DEVICE == "cuda" else 8   # on the GPU enough robots for torch's batched cuBLAS path


def test_walk_steps_with_the_energy_book_on_the_device():
    from rl.walk.env import WalkConfig, WalkEnv

    env = WalkEnv(WalkConfig(num_envs=ROBOTS, device=DEVICE, dtype="float32", seed=3, energy_every=1))
    for _ in range(3):
        obs, rew, done, extras = env.step(0.1 * torch.randn(ROBOTS, 22, device=DEVICE))
    log = extras["log"]
    for key in ("Energy/H_total_J", "Energy/supplied_W", "Energy/unbooked_W"):
        assert math.isfinite(float(log[key])), key
    assert bool(torch.isfinite(obs["policy"]).all()) and bool(torch.isfinite(rew).all())


def test_the_in_run_evaluation_runs_on_the_device():
    from rl.walk.env import WalkConfig
    from rl.walk.evaluate import WalkEval

    ev = WalkEval(WalkConfig(num_envs=ROBOTS, device=DEVICE, dtype="float32", seed=3, energy_every=24), robots=4,
                  device=DEVICE, seconds=1.0)
    out = ev(lambda o: torch.zeros(o["policy"].shape[0], 22, device=DEVICE))
    assert out, "no evaluation numbers"
