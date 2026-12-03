r"""Score an A1 policy on the pH plant (C++): the scoring schedule, one 60 s episode per robot.

    python rl/arm/evaluate.py --policy logs/<run>/model_120.pt -B 128 --seeds 3
    python rl/arm/evaluate.py --policy policies/grad-stand-v1c_80.pt --spreads steps/A1_spreads.json --rule B
    python rl/arm/evaluate.py --policy <file> --quiet          # no pushes, no sensor noise, nominal gains

Ten requests per robot (from 3 s, on 1.5 s, off 4.5 s).  Counted per robot until it falls (one episode each):
completed raises (of 10), hold error and hold action over the last 0.5 s of each request, watts, and the stand guard:
falls and watts while no raise is asked for.  Default: the training's world (pushes, sensor noise, gain errors,
10-70 ms delays).

A stand checkpoint (72 inputs) is widened on loading as Model Based RL mbrl/grad/warm.py does: the request input gets
weight 0 (the same actions), and `--spreads` (S0's file) replaces the normaliser spreads of the right arm's inputs.
Without them the stand network falls on every raise (S0: 8 of 8).  `--rule A|B` keeps the network for every joint
and drives the right shoulder pitch by the hand rule (rl/arm/baselines.py).

ArmEval is the same for a training loop: evaluate(policy, it) -> {"Eval/...": ...}.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from rl.arm import contract as C  # noqa: E402
from rl.arm.baselines import RulePolicy  # noqa: E402
from rl.arm.env import ArmConfig, ArmEnv, quiet  # noqa: E402

COUNTERS = ("requests", "completed", "err_sum", "act_sum", "holds")
SETTLED_RAD = 0.035     # 2 deg: "settled" = no raise asked and the reference back within 2 deg of home (1.3 s after
                        # a request ends); "request off" alone includes lowering the arm, which only a raise costs


def play(env: ArmEnv, policy, seconds: float | None = None) -> dict:
    """One episode per robot under the scoring schedule.  policy: the env's observations (TensorDict) -> actions."""
    B, dt = env.num_envs, env.cfg.policy_dt
    env.score = type(env.score)(B, env.cfg.params, dt, env.device)
    env.restart()
    obs = env.get_observations()
    steps = int(round((seconds or env.cfg.episode_s) / dt))
    f = lambda: torch.zeros(B, dtype=torch.float64, device=env.device)  # noqa: E731
    alive = torch.ones(B, dtype=torch.bool, device=env.device)
    fell_off = torch.zeros(B, dtype=torch.bool, device=env.device)      # fell while no raise was asked for
    fell_settled = torch.zeros(B, dtype=torch.bool, device=env.device)  # ... and the arm's reference was home
    watts, steps_alive, off_watts, off_steps, set_watts, set_steps = f(), f(), f(), f(), f(), f()
    home = float(C.DEFAULT_QPOS[C.RSP])
    kept = {k: f() for k in COUNTERS}
    for _ in range(steps):
        obs, _, dones, ex = env.step(policy(obs))
        fell = dones.bool() & ~ex["time_outs"].bool() & alive
        off = ex["request"] < 0.5
        live = alive & ~fell
        w = ex["supplied_W"].double()
        watts += torch.where(live, w, 0.0)
        steps_alive += live.double()
        off_watts += torch.where(live & off, w, 0.0)
        off_steps += (live & off).double()
        fell_off |= fell & off
        settled = off & ((ex["ref"] - home).abs() < SETTLED_RAD)
        set_watts += torch.where(live & settled, w, 0.0)
        set_steps += (live & settled).double()
        fell_settled |= fell & settled
        for k in COUNTERS:                     # the counts up to the fall (a fallen robot restarts: not counted)
            kept[k] = torch.where(alive, getattr(env.score, k), kept[k])
        alive &= ~fell
    holds = kept["holds"].sum().clamp_min(1.0)
    return {"fell": float((~alive).double().mean()), "fell_request_off": float(fell_off.double().mean()),
            "raises_completed": float(kept["completed"].mean()), "requests": float(kept["requests"].mean()),
            "hold_error_deg": float(kept["err_sum"].sum() / holds), "hold_action": float(kept["act_sum"].sum() / holds),
            "watts": float((watts / steps_alive.clamp_min(1.0)).mean()),
            "watts_request_off": float((off_watts / off_steps.clamp_min(1.0)).mean()),
            "fell_settled": float(fell_settled.double().mean()),
            "watts_settled": float((set_watts / set_steps.clamp_min(1.0)).mean()),
            "robots": B, "seconds": steps * dt}


class ArmEval:
    """evaluate(policy, it) for a training loop: one 60 s episode per robot in the training's world and, with
    `quiet_too`, one without disturbances.

    same_pushes (default): every call builds its world afresh from the same seed, so the start policy and update N meet
    the same pushes, and torch's global generator (the world draws from it: rl/stand/env.py) is put back afterwards, so
    evaluating does not change the training's pushes.  same_pushes=False is the old way (3 Dec, before Journal step 17
    mistake 18): the worlds were kept and went on with the training's random stream, so each call met new pushes and
    two calls on one network differed by up to 11 points of falls."""

    def __init__(self, cfg: ArmConfig, robots: int = 64, device: str = "cpu", seconds: float | None = None,
                 quiet_too: bool = True, same_pushes: bool = True):
        base = replace(cfg, num_envs=robots, device=device, schedule="score")
        self.cfgs = {"": replace(base, seed=cfg.seed + 7)}
        if quiet_too:
            self.cfgs["quiet_"] = quiet(base, seed=cfg.seed + 8)
        self.envs, self.seconds, self.same_pushes = {}, seconds, same_pushes

    def __call__(self, policy, it: int = 0) -> dict:
        if not self.same_pushes:
            return self._play_all(policy, keep=True)
        with torch.random.fork_rng():
            return self._play_all(policy, keep=False)

    def _play_all(self, policy, keep: bool) -> dict:
        out = {}
        with torch.no_grad():
            for tag, cfg in self.cfgs.items():
                if not keep:
                    env = ArmEnv(cfg)
                else:
                    if tag not in self.envs:
                        self.envs[tag] = ArmEnv(cfg)
                    env = self.envs[tag]
                r = play(env, policy, self.seconds)
                out.update({f"Eval/{tag}{k}": v for k, v in r.items() if k not in ("robots", "seconds")})
        return out


def load_arm_policy(path: str | Path, spreads: dict | None = None, device="cpu", dtype=torch.float32):
    """A .pt checkpoint or a .bin with 72 or 73 inputs -> (policy(obs (B,73)) -> (B,22), its own input count).
    A 72-input network gets the request appended with weight 0 (mbrl/grad/warm.py widen); `spreads` {column: spread}
    replaces normaliser spreads of the old columns."""
    from rl.common.export import NORMALIZER_EPS, actor_tensors, read_bin

    p = Path(path)
    T = lambda a: torch.as_tensor(a, dtype=dtype, device=device)  # noqa: E731
    if p.suffix == ".bin":
        mats = read_bin(p)
        layers = [(T(mats[f"actor.{i}.weight"]), T(mats[f"actor.{i}.bias"]).reshape(-1)) for i in (0, 2, 4, 6)]
        mean, std = T(mats["obs_normalizer._mean"]).reshape(-1), T(mats["obs_normalizer._std"]).reshape(-1)
    else:
        tensors, mean, std, _ = actor_tensors(p)
        ids = sorted({int(k.split(".")[1]) for k in tensors})
        layers = [(T(tensors[f"actor.{i}.weight"]), T(tensors[f"actor.{i}.bias"])) for i in ids]
        mean, std = T(mean), T(std)
    n_in = int(layers[0][0].shape[1])
    if n_in not in (C.S.OBS_DIM, C.OBS_DIM):
        raise ValueError(f"{p.name}: {n_in} inputs; A1 takes the stand's {C.S.OBS_DIM} or {C.OBS_DIM}")
    std = std.clone()
    for c, s in (spreads or {}).items():
        c = int(c)
        if not 0 <= c < C.S.OBS_DIM:
            raise ValueError(f"spread for column {c}: only the stand's columns 0..{C.S.OBS_DIM - 1}")
        std[c] = float(s)
    if n_in == C.S.OBS_DIM:                     # widen: the request with weight 0, mean 0, spread 1
        w0, b0 = layers[0]
        layers[0] = (torch.cat((w0, torch.zeros(w0.shape[0], 1, dtype=dtype, device=device)), 1), b0)
        mean = torch.cat((mean, T([0.0])))
        std = torch.cat((std, T([1.0])))

    def policy(obs):
        with torch.no_grad():
            x = (obs.to(dtype) - mean) / (std + NORMALIZER_EPS)
            for k, (w, b) in enumerate(layers):
                x = x @ w.T + b
                if k < len(layers) - 1:
                    x = torch.nn.functional.elu(x)
            return x.to(obs.dtype)

    return policy, n_in


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", required=True, help=".pt checkpoint or .bin, 72 (stand) or 73 (arm) inputs")
    ap.add_argument("--spreads", type=Path, default=None, help="S0's normaliser spreads (steps/A1_spreads.json)")
    ap.add_argument("--rule", choices=("A", "B"), default=None, help="the right shoulder pitch by a hand rule")
    ap.add_argument("-B", "--num-envs", type=int, default=128)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--seed", type=int, default=2026, help="the first scoring seed")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--seconds", type=float, default=60.0)
    ap.add_argument("--quiet", action="store_true", help="no pushes, no sensor noise, nominal gains, 20 ms delay")
    ap.add_argument("--json", type=Path, default=None, help="write the rows here")
    args = ap.parse_args()
    spreads = json.loads(args.spreads.read_text()) if args.spreads else None
    net, n_in = load_arm_policy(args.policy, spreads, args.device)
    rows = []
    for s in range(args.seeds):
        cfg = ArmConfig(num_envs=args.num_envs, device=args.device, dtype="float32", seed=args.seed + s,
                        schedule="score")
        env = ArmEnv(quiet(cfg) if args.quiet else cfg)
        if args.rule:
            rule = RulePolicy(net, args.rule, env.task, lambda: env.mem["ref"], n_in=C.OBS_DIM)
            act = lambda o: rule(o["policy"])  # noqa: E731
        else:
            act = lambda o: net(o["policy"])  # noqa: E731
        with torch.no_grad():
            r = play(env, act, args.seconds)
        rows.append({"seed": args.seed + s, **r})
        print(f"  seed {args.seed + s}: fell {100 * r['fell']:.1f} % (request off {100 * r['fell_request_off']:.1f} %), "
              f"raises {r['raises_completed']:.2f} of {r['requests']:.2f}, hold error {r['hold_error_deg']:.2f} deg, "
              f"hold action {r['hold_action']:+.3f}, {r['watts']:.1f} W (request off {r['watts_request_off']:.1f} W)",
              flush=True)
    mean = {k: sum(r[k] for r in rows) / len(rows) for k in rows[0] if k not in ("seed", "robots", "seconds")}
    name = Path(args.policy).name + (f" + rule {args.rule}" if args.rule else "")
    print(f"{name} on the pH plant ({args.seeds} x {args.num_envs} robots, {args.seconds:g} s"
          f"{', quiet' if args.quiet else ', pushes and noise'}): fell {100 * mean['fell']:.1f} %, raises "
          f"{mean['raises_completed']:.2f} of 10, hold error {mean['hold_error_deg']:.2f} deg, hold action "
          f"{mean['hold_action']:+.3f}, {mean['watts']:.1f} W")
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps({"policy": str(args.policy), "rule": args.rule, "quiet": args.quiet,
                                         "rows": rows, "mean": mean}, indent=1) + "\n")


if __name__ == "__main__":
    main()
