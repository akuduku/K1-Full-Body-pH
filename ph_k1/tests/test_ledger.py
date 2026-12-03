"""The plant's energy book per joint (A1): booked beside the per-robot sums, without changing them.

    python -m pytest ph_k1/tests/test_ledger.py -q
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from ph_k1 import firmware as fwm  # noqa: E402
from ph_k1.model import NJ, load_k1  # noqa: E402
from ph_k1.plant import K1PHPlant, Ledger  # noqa: E402
from rl.stand import contract as C  # noqa: E402

PER_ROBOT = ("supplied", "mech_input", "copper", "gearbox", "stops", "contact")


def moving_robots(joints: bool, seconds: float = 1.0, robots: int = 2) -> Ledger:
    """Two robots from the stand's home pose, every joint driven by a slow sine through the firmware chain."""
    dt, dev = torch.float64, torch.device("cpu")
    plant = K1PHPlant(model=load_k1(dtype=dt, device=dev), batch=robots, timestep=1e-3)
    con = C.Contract(dt, dev)
    plant.reset(pose=con.default_qpos)
    fw = fwm.K1Firmware(plant, fwm.FirmwareConfig(gains=C.GAINS, slew=C.SLEW, delay_ms=(20.0, 20.0), policy_dt=0.02,
                                                  delay_hold_prob=None))
    fw.reset()
    if joints:
        plant.ledger = Ledger.zeros(robots, dt, dev, joints=True)
    for k in range(int(round(seconds / 0.02))):
        a = 0.4 * torch.sin(torch.arange(NJ, dtype=dt) * 0.7 + 0.15 * k).expand(robots, NJ).clone()
        a[1] *= -1
        fw.policy_step(con.decode(a), 20)
    return plant.ledger


def test_per_joint_book_adds_up_to_the_per_robot_book():
    led = moving_robots(joints=True)
    for per_joint, per_robot in (("supplied_j", "supplied"), ("copper_j", "copper"), ("gearbox_j", "gearbox")):
        j = getattr(led, per_joint)
        assert j.shape == (2, NJ)
        torch.testing.assert_close(j.sum(-1), getattr(led, per_robot), rtol=0.0, atol=1e-12)
    assert bool((led.copper_j >= 0).all()) and bool((led.copper_j[:, 6] > 0).all())   # the right shoulder pitch works


def test_per_joint_book_leaves_the_per_robot_book_bit_identical():
    off, on = moving_robots(joints=False), moving_robots(joints=True)
    assert off.supplied_j is None and off.copper_j is None and off.gearbox_j is None
    for name in PER_ROBOT:
        assert torch.equal(getattr(off, name), getattr(on, name)), name


def test_reset_of_some_rows_skips_absent_fields_and_zeros_present_ones():
    dt, dev = torch.float64, torch.device("cpu")
    plant = K1PHPlant(model=load_k1(dtype=dt, device=dev), batch=3, timestep=1e-3)
    con = C.Contract(dt, dev)
    plant.reset(pose=con.default_qpos)
    plant.reset(pose=con.default_qpos, env_ids=torch.tensor([1]))          # no per-joint fields: must not fail
    plant.ledger = Ledger.zeros(3, dt, dev, joints=True)
    plant.ledger.copper_j += 1.0
    plant.reset(pose=con.default_qpos, env_ids=torch.tensor([1]))
    assert float(plant.ledger.copper_j[1].abs().sum()) == 0.0 and float(plant.ledger.copper_j[0].sum()) == NJ
