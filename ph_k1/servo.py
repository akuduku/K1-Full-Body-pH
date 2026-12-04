"""K1 servo numbers of the team's training configuration, as two profiles; one is active per process.

Both engines read this table: the pH plant (model.py armature and torque ceiling, motors.py torque-speed line,
firmware.py gains) and the MuJoCo set-up (model.apply_servo_table, motors.build_motors).  Choose the profile with the
environment variable PH_K1_MOTOR_PROFILE before ph_k1 is imported; default "datasheet3".

  * datasheet3     the team's current training plant (motor profile datasheet3, rl_core 5611de2, 4 Dec 2026), from
                   Organisatorisch/k1_motor_model.md (k1_joint_models(actuator_profile="contract",
                   effort_profile="genesis_legacy", servo_overrides=BOOSTER_K1_SERVOS_KD, motor_profile="datasheet3")).
                   The commit itself was not reachable on 4 Dec (not on the HTWK Gitea branches): the numbers come
                   from that document.
  * k1_skill_cfg   the previous one: RL_Core rl_core/envs/k1_skill_cfg.py (RL_Core 61fc36a, delay 302107a), used for
                   every pH run up to 4 Dec 2026 (walk-ph-speed included).  PH_K1_MOTOR_PROFILE=k1_skill_cfg repeats them.

Per profile, per joint group:
  * ARMATURE      reflected motor inertia [kg m^2]
  * EFFORT        peak torque = the torque ceiling [N m]
  * MOTOR_CURVE   (peak, no-load speed, knee-point speed): full torque up to the knee point, linear to 0 at the
                  no-load speed (motors.py builds the DC motor on these corners)
  * KD            PD damping; KP is the same in both (legs 80, ankles 50, arms 10, head 4)
  * DELAY_MS      command delay range, kept for a policy step with probability 0.3
Passive damping 0.2 on the ankles, none elsewhere, in both.

Not modelled from datasheet3: backlash (10' hips, 15' knees, randomised), and its |tau| clamp in the braking direction
(the DC motor here brakes up to the peak torque).  Joint order: firmware = MJCF order (head 2, arms 8, legs 12).
"""

from __future__ import annotations

import os

JOINTS = (
    "Head_Yaw", "Head_Pitch",
    "Left_Shoulder_Pitch", "Left_Shoulder_Roll", "Left_Elbow_Pitch", "Left_Elbow_Yaw",
    "Right_Shoulder_Pitch", "Right_Shoulder_Roll", "Right_Elbow_Pitch", "Right_Elbow_Yaw",
    "Left_Hip_Pitch", "Left_Hip_Roll", "Left_Hip_Yaw", "Left_Knee_Pitch", "Left_Ankle_Pitch", "Left_Ankle_Roll",
    "Right_Hip_Pitch", "Right_Hip_Roll", "Right_Hip_Yaw", "Right_Knee_Pitch", "Right_Ankle_Pitch", "Right_Ankle_Roll",
)

ANKLE_PASSIVE_DAMPING = 0.2  # N m s/rad, the ankles' "damping" (both profiles)
JOINT_DAMPING = 0.0          # every other joint: no passive damping
DELAY_HOLD_PROB = 0.3        # a drawn delay is kept for a policy step with this probability (both profiles)

# PD stiffness per joint (both profiles)
KP = (4.0, 4.0) + (10.0,) * 8 + (80.0, 80.0, 80.0, 80.0, 50.0, 50.0) * 2


def _legs(hip_pitch, hip_roll, hip_yaw, knee, ankle_pitch, ankle_roll, head, arm):
    return (head, head) + (arm,) * 8 + (hip_pitch, hip_roll, hip_yaw, knee, ankle_pitch, ankle_roll) * 2


# motor kinds: E6408 hip pitch, E4315 hip roll, E4310 hip yaw, E4310x2 the ankles (two E4310 in a parallel linkage,
# modelled as serial joints), E6416 knee, R14 arms, HT4438 head (its knee point = no-load speed: a straight line)
PROFILES = {
    "datasheet3": dict(
        source="team training plant, motor profile datasheet3 (rl_core 5611de2; Organisatorisch/k1_motor_model.md)",
        armature=_legs(0.03891, 0.0324, 0.02462, 0.065, 0.03955, 0.0113, head=0.001, arm=0.001),
        effort=_legs(30.0, 57.0, 30.0, 96.0, 30.0, 30.0, head=6.0, arm=14.0),   # hip pitch capped at 30 (board fault)
        curve={"E6408": (30.0, 15.77, 13.14), "E4315": (57.0, 12.28, 10.08), "E4310": (30.0, 17.49, 14.04),
               "E4310x2": (30.0, 17.59, 9.961), "E6416": (96.0, 12.79, 9.446), "R14": (14.0, 32.99, 10.47),
               "HT4438": (6.0, 7.85, 7.85)},
        kd=_legs(4.0, 4.0, 4.0, 4.0, 3.072, 1.115, head=0.25, arm=1.0),         # ankles: Booster's 2.130 per motor
        delay_ms=(5.0, 40.0),
    ),
    "k1_skill_cfg": dict(
        source="RL_Core rl_core/envs/k1_skill_cfg.py (RL_Core 61fc36a)",
        armature=_legs(0.0478125, 0.0339552, 0.0282528, 0.095625, 0.0395539, 0.0113011, head=0.001, arm=0.001),
        effort=_legs(68.0, 76.0, 38.3, 112.0, 38.3, 38.3, head=6.0, arm=14.0),
        curve={"E6408": (68.0, 14.66, 1.88), "E4315": (76.0, 12.57, 2.62), "E4310": (38.3, 17.59, 7.85),
               "E4310x2": (38.3, 17.59, 7.85), "E6416": (112.0, 12.57, 2.09), "R14": (14.0, 33.51, 5.24),
               "HT4438": (6.0, 7.85, 7.85)},
        kd=_legs(4.0, 4.0, 4.0, 4.0, 5.625, 3.007, head=0.25, arm=1.0),
        delay_ms=(10.0, 70.0),
    ),
}

PROFILE = os.environ.get("PH_K1_MOTOR_PROFILE", "datasheet3")
if PROFILE not in PROFILES:
    raise ValueError(f"PH_K1_MOTOR_PROFILE={PROFILE!r}; known: {sorted(PROFILES)}")
_P = PROFILES[PROFILE]

SOURCE = _P["source"]
ARMATURE = _P["armature"]
EFFORT = _P["effort"]
MOTOR_CURVE = dict(_P["curve"])
KD = _P["kd"]
DELAY_MS = _P["delay_ms"]
