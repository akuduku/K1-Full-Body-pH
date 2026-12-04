r"""Train the walk policy on the pH plant with rsl-rl PPO, from scratch (model-based RL: only pH-model experience).

    python rl/walk/train.py --command-scale 0 --hours 10 --run-name walk-ph-v1                 # GPU, stage 1: stand
    python rl/walk/train.py --resume-wandb walk-ph-v1 --command-scale 0.5 --hours 10            # next session
    python rl/walk/train.py --device cpu --num-envs 16 --iterations 3 --no-wandb               # smoke test

The environment is rl/walk/env.py (the firmware's sprint agent: 75 inputs, 22 joint targets, the robot's command
path on the C++ plant) with the team's walk task on the pH plant's quantities (rl/walk/task.py).  PPO as the team's
k1_skill_ppo_cfg: 512-256-128 actor and critic, entropy 0.01, init std 1.0, 24 steps x 5 epochs x 4 minibatches,
adaptive learning rate (KL 0.01), and left/right mirror augmentation (rl/walk/mirror.py, the team's map).

Motor numbers: ph_k1/servo.py, profile datasheet3 by default (PH_K1_MOTOR_PROFILE=k1_skill_cfg repeats the runs up to
4 Dec 2026); delay and ground friction ranges follow the team's training (5-40 ms, U[0.3, 2.0]).

Stages (Model Based RL docs/EXPERIMENTS.md rule 2/3): --command-scale 0 trains standing in the walk contract; a
resumed session continues the checkpoint's command scale unless --command-scale / --top-speed are given again.

W&B (unless --no-wandb): project "Akos pH Walk", run = --run-name.  Per iteration: losses, KL, learning rate,
action std, reward terms, falls, speed error, gradient norms per layer (Grad/...), GPU peak memory, the energy
book (Energy/...: H by part, supplied/loss rates, unbooked rest), non-finite robots (Health/...); every
--eval-every-min the six fixed commands of rl/walk/evaluate.py (Eval/...); every --video-every-min a video with the
Hamiltonian figure (rl/walk/video.py); checkpoints model_<it>.pt + deploy_<it>.bin every --save-every-min.
Design: Offline notes rl_policy_briefs/mbrl_ph/walk_kaggle/walk_ph_first_run.md; Journal step 20.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")  # before mujoco is imported (ph_k1 imports it); videos draw in a child
os.environ.setdefault("PYOPENGL_PLATFORM", os.environ["MUJOCO_GL"])

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from ph_k1 import servo  # noqa: E402
from rl.common import harness as H  # noqa: E402
from rl.walk import contract as C  # noqa: E402
from rl.walk.env import WalkConfig, WalkEnv  # noqa: E402
from rl.walk.evaluate import WalkEval  # noqa: E402
from rl.walk.export import HIDDEN_DIMS, export_bin  # noqa: E402
from rl.walk.task import REWARDS  # noqa: E402
from rl.walk.video import WalkVideo  # noqa: E402

MIRROR = "rl.walk.mirror:mirror"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    H.add_arguments(ap, run_prefix="walk-ph", wandb_project="Akos pH Walk", iterations=1_000_000, save_every=0,
                    video_every=0, save_every_min=10.0, video_every_min=30.0, entropy_coef=0.01, init_std=1.0,
                    eval_every_min=30.0, first_eval_min=5.0)
    ap.add_argument("--command-scale", type=float, default=None,
                    help="x the team's command ranges: 0 = stand (stage 1), 1 = full; default: 0, or the checkpoint's")
    ap.add_argument("--top-speed", type=float, default=None, help="the sprints' top speed; default: the task's / checkpoint's")
    ap.add_argument("--push-dv", type=float, default=0.5, help="push: trunk velocity change per axis, m/s (0 = none)")
    ap.add_argument("--delay-ms", default=",".join(f"{x:g}" for x in servo.DELAY_MS),
                    help="transport delay range, ms (default: the servo profile's)")
    ap.add_argument("--friction", default="0.3,2.0", help="ground friction range per robot ('none' = the plant's 0.7)")
    ap.add_argument("--energy-every", type=int, default=24, help="energy book every N policy steps (0 = off)")
    ap.add_argument("--eval-robots", type=int, default=64)
    ap.add_argument("--no-mirror", action="store_true", help="without the mirror augmentation")
    args = ap.parse_args()

    lo, hi = (float(x) for x in args.delay_ms.split(","))
    friction = None if args.friction.lower() == "none" else tuple(float(x) for x in args.friction.split(","))
    cfg = WalkConfig(num_envs=args.num_envs, device=args.device, dtype=args.dtype, seed=args.seed,
                     delay_ms=(lo, hi), friction=friction, push_dv=args.push_dv, energy_every=args.energy_every, rewards=dict(REWARDS),
                     command_scale=0.0 if args.command_scale is None else args.command_scale,
                     top_speed=args.top_speed)
    env = WalkEnv(cfg)
    env.pinned_curriculum = {k for k, v in (("command_scale", args.command_scale), ("top_speed", args.top_speed))
                             if v is not None}
    log_dir = Path(args.log_root) / args.run_name
    print(f"[walk] {args.num_envs} robots on {args.device}, {env.substeps} plant steps per policy step, "
          f"command scale {env.task.command_scale:g}, top speed {env.task.top_speed:g}, "
          f"mirror {'off' if args.no_mirror else 'on'}, motor profile {servo.PROFILE}, delay {lo:g}-{hi:g} ms, "
          f"friction {friction or 'plant 0.7'}, logs -> {log_dir}", flush=True)
    evaluate = WalkEval(cfg, robots=args.eval_robots, device=args.device)
    video = WalkVideo(cfg, log_dir / "videos", seconds=max(args.video_seconds, 10.0))
    H.train(env, args, tag="walk", hidden_dims=HIDDEN_DIMS, export=export_bin, video=video, evaluate=evaluate,
            artifact="k1-walk-ph", artifact_meta={"agent": "sprint", "obs_dim": C.OBS_DIM},
            symmetry=None if args.no_mirror else MIRROR, grad_norms=True)


if __name__ == "__main__":
    main()
