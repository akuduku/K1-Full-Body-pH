r"""A1's policy interface: the stand agent's 72 inputs, then the request (73 inputs) -> the same 22 actions.

Everything but the last input is rl/stand/contract.py unchanged (joint order, home pose, action scale, gains, slew,
decode).  The request is 0 (stand) or 1 (raise the right arm forward to horizontal).

Index trap: the network's joint order ("sim") is not the firmware's ("real").  The right shoulder pitch is real
joint 6; the action entry that drives it is SIM2REAL[6] = 2, and its inputs are columns 8 (angle), 30 (speed) and
52 (last action).  Plant joint 2 is the LEFT shoulder pitch.  The constants below are derived from the names, and the
module refuses to load if the names and indices disagree.
"""

from __future__ import annotations

import torch

from rl.stand import contract as S
from rl.stand.contract import (  # noqa: F401  (re-exported: A1 uses the stand's interface unchanged)
    ACTION_SCALE, DEFAULT_QPOS, GAINS, HIDDEN_DIMS, JOINT_NAMES, NORMALIZER_EPS, NUM_ACTIONS, REAL2SIM, SIM2REAL, SLEW,
    TILT_ABORT,
)

OBS_DIM = S.OBS_DIM + 1          # 73: the stand's 72, then the request
REQUEST_COLUMN = S.OBS_DIM       # 72

RIGHT_ARM_JOINTS = ("ARight_Shoulder_Pitch", "Right_Shoulder_Roll", "Right_Elbow_Pitch", "Right_Elbow_Yaw")
RIGHT_ARM_REAL = tuple(JOINT_NAMES.index(n) for n in RIGHT_ARM_JOINTS)        # (6, 7, 8, 9)
RIGHT_ARM_ACTIONS = tuple(SIM2REAL[r] for r in RIGHT_ARM_REAL)                # the action entries that drive them
RSP = RIGHT_ARM_REAL[0]                                                       # right shoulder pitch, real joint 6
RSP_ACTION = RIGHT_ARM_ACTIONS[0]                                             # its action entry (2)

# observation layout (rl/stand/contract.py observe): gyro 0-2 | gravity 3-5 | angle 6-27 | speed 28-49 | last action
# 50-71, joints in sim order; real joint r sits at sim index SIM2REAL[r] in all three blocks
ANGLE0, SPEED0, LAST_ACTION0 = 6, 28, 50
RIGHT_ARM_OBS = {name: (ANGLE0 + SIM2REAL[r], SPEED0 + SIM2REAL[r], LAST_ACTION0 + SIM2REAL[r])
                 for name, r in zip(RIGHT_ARM_JOINTS, RIGHT_ARM_REAL)}
RIGHT_ARM_OBS_COLUMNS = tuple(sorted(c for cols in RIGHT_ARM_OBS.values() for c in cols))   # the 12 arm inputs

if JOINT_NAMES[RSP] != "ARight_Shoulder_Pitch" or REAL2SIM[RSP_ACTION] != RSP or RIGHT_ARM_OBS[RIGHT_ARM_JOINTS[0]] != (8, 30, 52):
    raise ImportError("rl/arm/contract.py: the right shoulder pitch's indices disagree with the joint names")


class Contract(S.Contract):
    """The stand contract with the request appended to the observation."""

    def observe(self, theta, qd, gyro, quat, last_action, request, gravity=None) -> torch.Tensor:  # noqa: D401
        """The stand's 72 inputs (obs.h fill_proprio), then the request (B,) as 0/1."""
        base = super().observe(theta, qd, gyro, quat, last_action, gravity)
        return torch.cat((base, request.reshape(-1, 1).to(base.dtype)), -1)
