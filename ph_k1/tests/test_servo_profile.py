"""The servo profile datasheet3 (ph_k1/servo.py) equals the team's table (Organisatorisch/k1_motor_model.md, 4 Dec 2026)
in BOTH engines: the pH plant's model and motors, and MuJoCo's model after apply_servo_table.  The old profile
k1_skill_cfg is still selectable (PH_K1_MOTOR_PROFILE) so earlier runs repeat."""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from ph_k1 import servo  # noqa: E402
from ph_k1.firmware import gains  # noqa: E402
from ph_k1.model import NB, apply_servo_table, load_k1, load_mj  # noqa: E402
from ph_k1.motors import build_motors  # noqa: E402

if servo.PROFILE != "datasheet3":
    pytest.skip("these numbers are datasheet3's (PH_K1_MOTOR_PROFILE is set to another profile)", allow_module_level=True)

# k1_motor_model.md, per joint group: peak torque, knee-point speed, no-load speed, armature, kp, kd
DOC = {
    "head": (6.0, None, 7.85, 0.001, 4.0, 0.25),
    "arm": (14.0, 10.47, 32.99, 0.001, 10.0, 1.0),
    "hip_pitch": (30.0, 13.14, 15.77, 0.03891, 80.0, 4.0),
    "hip_roll": (57.0, 10.08, 12.28, 0.0324, 80.0, 4.0),
    "hip_yaw": (30.0, 14.04, 17.49, 0.02462, 80.0, 4.0),
    "knee": (96.0, 9.446, 12.79, 0.065, 80.0, 4.0),
    "ankle_pitch": (30.0, 9.961, 17.59, 0.03955, 50.0, 3.072),
    "ankle_roll": (30.0, 9.961, 17.59, 0.0113, 50.0, 1.115),
}


def group(name: str) -> str:
    n = name.lower()
    for g in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll", "head"):
        if g in n:
            return g
    return "arm"


def test_ph_plant_has_the_documents_numbers():
    model = load_k1(dtype=torch.float64)
    mot = build_motors(model)
    kp, kd = gains(model, "standup")
    for j, name in enumerate(model.joint_names):
        peak, knee, w0, arm, p, d = DOC[group(name)]
        assert float(model.effort[j]) == peak and float(mot.tau_max[j]) == peak, name
        assert float(model.armature[j]) == pytest.approx(arm, abs=1e-12), name
        assert (float(kp[j]), float(kd[j])) == pytest.approx((p, d)), name
        # the DC motor's full-voltage line: 0 at the no-load speed, the peak at the knee point
        k, R, v = float(mot.k[j]), float(mot.R[j]), mot.v_max
        line = lambda w: (v - k * w) * k / R  # noqa: E731
        assert line(w0) == pytest.approx(0.0, abs=1e-9), name
        if knee is not None:
            assert line(knee) == pytest.approx(peak, rel=1e-9), name
    assert servo.DELAY_MS == (5.0, 40.0) and servo.DELAY_HOLD_PROB == 0.3


def test_mujoco_gets_the_same_numbers():
    model = load_k1(dtype=torch.float64)
    m = apply_servo_table(load_mj(model.xml_path))
    np.testing.assert_allclose(m.dof_armature[NB:], model.armature.numpy(), atol=1e-12)
    for a in range(m.nu):
        j = int(m.actuator_trnid[a, 0]) - 1
        assert tuple(m.actuator_forcerange[a]) == (-servo.EFFORT[j], servo.EFFORT[j])


def test_the_previous_profile_is_still_selectable():
    code = ("from ph_k1 import servo; print(servo.PROFILE, servo.EFFORT[13], servo.ARMATURE[10], servo.KD[14], "
            "servo.DELAY_MS)")
    out = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True, check=True,
                         env={**os.environ, "PH_K1_MOTOR_PROFILE": "k1_skill_cfg"}).stdout.split()
    assert out[:4] == ["k1_skill_cfg", "112.0", "0.0478125", "5.625"]
