r"""A1 in MuJoCo: the sim-to-sim check of an arm policy trained on the pH plant.

The same command path as rl/stand/eval_mujoco.py (the contract's observation and decode, ph_k1/firmware.py's filter,
delay line, PD driver; MuJoCo gets the plant's gearbox damping and end stops; the motors are torque sources inside
the plant's torque-speed envelope), with A1's request appended to the 72 inputs and the scoring schedule of
rl/arm/task.py: requests from 3 s, on 1.5 s, off 4.5 s (10 in 60 s).  Counted as on the pH plant (ArmScore):
completed raises, hold error and hold action over the last 0.5 s of each request, and whether it fell.

    python rl/arm/eval_mujoco.py --policy logs/<run>/deploy_120.bin                          # the learner
    python rl/arm/eval_mujoco.py --policy policies/grad-stand-v1c_80.pt --spreads steps/A1_spreads.json --rule B
    python rl/arm/eval_mujoco.py --policy <file> --push 0.3 --viewer

A stand checkpoint (72 inputs) is widened on loading (rl/arm/evaluate.py load_arm_policy); `--rule A|B` drives the
right shoulder pitch by a hand rule (rl/arm/baselines.py).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import deque
from pathlib import Path

import mujoco
import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from ph_k1.firmware import FirmwareConfig, gains, safety_filter  # noqa: E402
from ph_k1.model import apply_servo_table, load_k1, load_mj  # noqa: E402
from ph_k1.motors import build_motors  # noqa: E402
from rl.arm import contract as C  # noqa: E402
from rl.arm.baselines import RulePolicy  # noqa: E402
from rl.arm.evaluate import load_arm_policy  # noqa: E402
from rl.arm.task import ArmParams, ArmScore, ArmTask  # noqa: E402


def run(policy, seconds: float = 60.0, delay_ms: float = 20.0, push: float = 0.0, slew: bool = True, rule=None,
        viewer: bool = False, params: ArmParams | None = None) -> dict:
    """One robot in MuJoCo under the scoring schedule.  policy: obs (1,73) float64 tensor -> actions (1,22)."""
    model = load_k1()                                   # float64 CPU: tables, ranges, motor constants
    mot = build_motors(model)
    C.S.check_joint_order(model.joint_names)
    con = C.Contract(torch.float64)
    cfg = FirmwareConfig(gains=C.GAINS, slew=slew)
    kp, kd = (g[None] for g in gains(model, C.GAINS))
    task = ArmTask(model, params, dtype=torch.float64)
    score = ArmScore(1, task.p, cfg.policy_dt)
    rand = lambda *s: torch.rand(*s, dtype=torch.float64)  # noqa: E731  (unused by the scoring schedule)
    mem = task.new_memory(1, rand, "score")
    act = policy if rule is None else RulePolicy(policy, rule, task, lambda: mem["ref"], n_in=C.OBS_DIM)

    mj = apply_servo_table(load_mj(model.xml_path))
    mj.jnt_range[1:, 0] = model.stop_low.numpy()
    mj.jnt_range[1:, 1] = model.stop_high.numpy()
    mj.dof_damping[6:] = mot.damping.numpy()
    d = mujoco.MjData(mj)
    h = mj.opt.timestep
    substeps, lag = round(cfg.policy_dt / h), round(delay_ms * 1e-3 / h)
    d.qpos[3:7] = (1, 0, 0, 0)
    d.qpos[7:] = C.DEFAULT_QPOS
    d.qpos[2] = 1.0
    mujoco.mj_forward(mj, d)
    feet = [mujoco.mj_name2id(mj, mujoco.mjtObj.mjOBJ_BODY, n) for n in ("left_foot_link", "right_foot_link")]
    lowest = min(d.geom_xpos[g][2] - mj.geom_size[g][2] for g in range(mj.ngeom)
                 if mj.geom_bodyid[g] in feet and mj.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX and mj.geom_contype[g])
    d.qpos[2] -= lowest
    mujoco.mj_forward(mj, d)

    T = lambda x: torch.as_tensor(np.asarray(x, dtype=np.float64))[None]  # noqa: E731
    last_target = T(C.DEFAULT_QPOS)
    ring = deque([np.array(C.DEFAULT_QPOS)] * lag, maxlen=lag + 1)
    last_action = torch.zeros(1, C.NUM_ACTIONS, dtype=torch.float64)
    k, R, vmax, tau_max = mot.k.numpy(), mot.R.numpy(), float(mot.v_max), mot.tau_max.numpy()
    kp_np, kd_np = kp[0].numpy(), kd[0].numpy()
    view = None
    if viewer:
        import mujoco.viewer as mj_viewer        # (a plain `import mujoco.viewer` would make `mujoco` local here)
        view = mj_viewer.launch_passive(mj, d)
    fell_at, max_tilt, wall = None, 0.0, time.time()
    for it in range(round(seconds / cfg.policy_dt)):
        if push and it > 0 and it % round(4.0 / cfg.policy_dt) == 0:
            d.qvel[1] += push * (1 if (it // round(4.0 / cfg.policy_dt)) % 2 else -1)
        mem = task.advance_reference(task.update_request(mem, cfg.policy_dt, rand, "score"), cfg.policy_dt)
        theta, qd = T(d.qpos[7:]), T(d.qvel[6:])
        obs = con.observe(theta, qd, T(d.qvel[3:6]), T(d.qpos[3:7]), last_action, mem["request"])
        action = torch.as_tensor(act(obs), dtype=torch.float64)
        last_action = action
        target = safety_filter(model, cfg, con.decode(action), last_target, theta, qd, kp, kd)
        last_target = target
        for _ in range(substeps):
            ring.append(target[0].numpy())
            sent = ring[0]
            q, v = d.qpos[7:], d.qvel[6:]
            tau = kp_np * (sent - q) - kd_np * v
            avail = np.maximum((vmax - k * v * np.sign(tau)) * k / R, 0.0)
            cap = np.minimum(avail, tau_max)
            d.ctrl[:] = np.clip(tau, -cap, cap)
            mujoco.mj_step(mj, d)
        rp = con.roll_pitch(T(d.qpos[3:7]))[0].abs()
        max_tilt = max(max_tilt, float(rp.max()))
        fallen = float(rp.max()) > C.TILT_ABORT or d.qpos[2] < 0.28
        score.update(T([d.qpos[7 + C.RSP]])[0], action[:, C.RSP_ACTION], mem["request"], mem["ref"],
                     torch.tensor([fallen]))
        if fallen:
            fell_at = it * cfg.policy_dt
            break
        if view is not None:
            if not view.is_running():
                break
            view.sync()
            time.sleep(max(0.0, cfg.policy_dt - (time.time() - wall) % cfg.policy_dt))
    if view is not None:
        view.close()
    s = score.summary()
    return {"fell_at_s": fell_at, "max_tilt_deg": math.degrees(max_tilt), **s}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", required=True, help=".pt checkpoint or .bin, 72 (stand) or 73 (arm) inputs")
    ap.add_argument("--spreads", type=Path, default=None, help="S0's normaliser spreads (steps/A1_spreads.json)")
    ap.add_argument("--rule", choices=("A", "B"), default=None)
    ap.add_argument("--seconds", type=float, default=60.0)
    ap.add_argument("--delay-ms", type=float, default=20.0)
    ap.add_argument("--no-slew", action="store_true")
    ap.add_argument("--push", type=float, default=0.0, help="sideways trunk velocity change every 4 s [m/s]")
    ap.add_argument("--viewer", action="store_true")
    ap.add_argument("--json", type=Path, default=None)
    args = ap.parse_args()
    spreads = json.loads(args.spreads.read_text()) if args.spreads else None
    net, _ = load_arm_policy(args.policy, spreads, dtype=torch.float64)
    r = run(net, args.seconds, args.delay_ms, args.push, not args.no_slew, args.rule, args.viewer)
    name = Path(args.policy).name + (f" + rule {args.rule}" if args.rule else "")
    print(f"{name} in MuJoCo ({args.seconds:g} s, push {args.push:g} m/s, delay {args.delay_ms:g} ms): "
          f"{'FELL at %.2f s' % r['fell_at_s'] if r['fell_at_s'] is not None else 'stood'}, raises "
          f"{r['raises_completed']:.0f} of {r['requests']:.0f}, hold error {r['hold_error_deg']:.2f} deg, hold action "
          f"{r['hold_action']:+.3f}, max tilt {r['max_tilt_deg']:.1f} deg")
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps({"policy": str(args.policy), "rule": args.rule, "push": args.push, **r},
                                        indent=1) + "\n")
    return 0 if r["fell_at_s"] is None else 1


if __name__ == "__main__":
    sys.exit(main())
