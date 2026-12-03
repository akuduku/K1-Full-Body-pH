r"""A video of an A1 policy for W&B, with the energy figure of the same episode.

One robot, the quiet world (no pushes, no sensor noise, nominal gains, 20 ms delay), on the C++ pH plant through the
firmware's command path; MuJoCo only draws (ph_k1/video.py).  12 s with two raises (request on 2-4.5 s and
8-10.5 s); while the request is on, an arrow from the right shoulder points where the arm should go (forward,
horizontal).

The figure (four panels, one axis each):
  (a) the Hamiltonian's tanks, each as its change since the start, and H_d = H + sum 1/2 kp (theta - target)^2
      (as rl/walk/hamiltonian.py);
  (b) the energy book of the whole robot: supplied, heat (coils, gearboxes, contacts), stored, not booked;
  (c) the right shoulder pitch: angle, the reference, the goal, the request;
  (d) the right shoulder's coil heat R i^2 at every 20 ms sample [W], against the hold's prediction
      R (holding torque / k)^2.  The C++ plant books energy per robot only; the shoulder's own book (supplied,
      copper, gearbox per joint) comes from the Python plant (Model Based RL mbrl/grad/arm_env.py, score.py).

    video = ArmVideo(ArmConfig(...), out_dir)
    result = video(policy, it)       # None (no renderer), the MP4's path, or (path, {"Energy/hamiltonian": png})
"""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from ph_k1.dynamics import forward_kinematics
from rl.common.harness import VideoMaker
from rl.kick.hamiltonian import LEDGER, TANKS

from . import contract as C
from .env import ArmConfig, ArmEnv, quiet

TWO_RAISES = dict(score_first_s=2.0, score_on_s=2.5, score_off_s=3.5)     # on 2-4.5 s and 8-10.5 s


class Recorder:
    """Robot b's energy and right shoulder after every policy step."""

    def __init__(self, env: ArmEnv, b: int = 0):
        self.env, self.b, self.rows = env, b, []
        mot = env.plant.motors
        self.R, self.L, self.k = (float(x[C.RSP]) for x in (mot.R, mot.L, mot.k))

    def capture(self, t: float) -> None:
        env, b, pl = self.env, self.b, self.env.plant
        tanks = pl.energy(rows=torch.tensor([b], device=env.device))
        target = env.contract.decode(env.actions)[b]
        i = float(pl.lam[b, C.RSP]) / self.L
        row = {f"H_{k}": float(tanks[k][0]) for k in TANKS if k in tanks}
        row.update({f"L_{k}": float(getattr(pl.ledger, k)[b]) for k in LEDGER})
        row.update(shaped=float(0.5 * (env.kp[b] * (pl.q[b, 7:] - target) ** 2).sum()), t=float(t),
                   step=int(env.episode_length_buf[b]), request=float(env.mem["request"][b]),
                   ref=float(env.mem["ref"][b]), rsp=float(pl.q[b, 7 + C.RSP]), rsp_copper_W=self.R * i * i)
        self.rows.append(row)

    def until_restart(self) -> list[int]:
        out = []
        for n, r in enumerate(self.rows):
            if out and r["step"] <= self.rows[out[-1]]["step"]:
                break
            out.append(n)
        return out


def figure(rec: Recorder, path: str | Path, title: str | None = None) -> Path | None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    BLUE, ORANGE, AQUA, YELLOW, VIOLET, RED = "#257de0", "#f47230", "#00b894", "#f2a600", "#6a4ce2", "#ec4647"
    GRID, INK, INK2 = "#e6e6e6", "#1f1f1f", "#6b6b6b"
    idx = rec.until_restart()
    if len(idx) < 5:
        return None
    rows = [rec.rows[i] for i in idx]
    t = np.array([r["t"] for r in rows])
    A = {k: np.array([r[k] for r in rows]) for k in rows[0] if k != "t"}
    d = lambda x: x - x[0]  # noqa: E731
    fell = len(idx) < len(rec.rows)
    on = A["request"] > 0.5

    fig, ax = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)
    a = ax[0, 0]
    a.plot(t, d(A["H_kinetic"]), color=ORANGE, lw=2, label="kinetic")
    a.plot(t, d(A["H_gravity"]), color=VIOLET, lw=2, label="gravity")
    a.plot(t, d(A["H_contact"] + A["H_stops"]), color=INK2, lw=2, label="contact + end stops")
    a.plot(t, d(A["H_coil"]), color=AQUA, lw=2, label="coils")
    a.plot(t, d(A["H_total"]), color=INK, lw=2.2, label="H (sum)")
    a.plot(t, d(A["H_total"] + A["shaped"]), color=INK, lw=1.6, ls=(0, (4, 3)),
           label=r"$H_d$ = H + $\sum \frac{1}{2}k_p(\theta-\theta^*)^2$")
    a.set_title("(a) the Hamiltonian's tanks, change since the start [J]", loc="left", fontsize=10, color=INK)
    b = ax[0, 1]
    heat = d(A["L_copper"]) + d(A["L_gearbox"]) + d(A["L_stops"]) + d(A["L_contact"])
    b.plot(t, d(A["L_supplied"]), color=AQUA, lw=2.2, label="electrical energy supplied")
    b.plot(t, d(A["L_copper"]), color=ORANGE, lw=2, label="heat in the coils")
    b.plot(t, d(A["L_gearbox"]), color=VIOLET, lw=2, label="heat in the gearboxes")
    b.plot(t, d(A["L_contact"]) + d(A["L_stops"]), color=INK2, lw=2, label="lost in contacts and end stops")
    b.plot(t, d(A["H_total"]), color=INK, lw=1.6, label="stored: change of H")
    b.plot(t, d(A["L_supplied"]) - heat - d(A["H_total"]), color=RED, lw=1.4, ls=(0, (1, 2)),
           label="not booked: the integrator's damping")
    b.set_title("(b) the whole robot's energy book since the start [J]", loc="left", fontsize=10, color=INK)
    c = ax[1, 0]
    c.plot(t, np.degrees(A["rsp"]), color=BLUE, lw=2, label="right shoulder pitch")
    c.plot(t, np.degrees(A["ref"]), color=ORANGE, lw=2, ls=(0, (4, 3)), label="reference")
    c.axhline(-90.0, color=INK2, lw=0.8)
    c.annotate("horizontal (goal)", (1.0, -90.0), xycoords=("axes fraction", "data"), xytext=(-3, 3),
               textcoords="offset points", ha="right", fontsize=8, color=INK2)
    c.set_title("(c) the right shoulder pitch [deg] (negative = forward, up)", loc="left", fontsize=10, color=INK)
    e = ax[1, 1]
    e.plot(t, A["rsp_copper_W"], color=ORANGE, lw=2, label="coil heat R i², every 20 ms")
    hold_W = rec.R * (1.549 / rec.k) ** 2
    e.axhline(hold_W, color=INK2, lw=0.8)
    e.annotate(f"holding horizontal, trunk upright: R (1.55 N·m / k)² = {hold_W:.1f} W", (1.0, hold_W),
               xycoords=("axes fraction", "data"), xytext=(-3, -11), textcoords="offset points", ha="right",
               fontsize=8, color=INK2)
    e.set_title("(d) the right shoulder motor's coil heat [W]", loc="left", fontsize=10, color=INK)
    for axis in ax.flat:
        for s, e_ in _spans(t, on):
            axis.axvspan(s, e_, color=BLUE, alpha=0.07, lw=0)
        axis.grid(True, color=GRID, lw=0.8)
        axis.set_axisbelow(True)
        for side in ("top", "right"):
            axis.spines[side].set_visible(False)
        axis.tick_params(colors=INK2, labelsize=8)
        axis.set_xlabel("time [s]; shaded: the request is on", fontsize=8, color=INK2)
        axis.legend(frameon=False, fontsize=8, loc="center right" if axis is c else "best")
        if fell:
            axis.axvline(t[-1], color=RED, lw=0.9)
            axis.annotate("fell", (t[-1], 0.02), xycoords=("data", "axes fraction"), fontsize=8, color=RED)
    if title:
        fig.suptitle(title, x=0.01, ha="left", fontsize=11, color=INK)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _spans(t, on):
    out, start = [], None
    for ti, o in zip(t, on):
        if o and start is None:
            start = ti
        if not o and start is not None:
            out.append((start, ti))
            start = None
    if start is not None:
        out.append((start, t[-1]))
    return out


class ArmVideo(VideoMaker):
    def __init__(self, cfg: ArmConfig, out_dir: Path, seconds: float = 12.0, hamiltonian: bool = True):
        params = replace(cfg.params, **TWO_RAISES)
        super().__init__(lambda: ArmEnv(quiet(cfg, num_envs=1, device="cpu", seed=cfg.seed + 11, schedule="score",
                                              params=params)),
                         seconds, cfg.policy_dt, Path(out_dir), "arm", prepare=self._prepare)
        self.hamiltonian, self.dt, self.t, self.ham = hamiltonian, cfg.policy_dt, 0.0, None
        self.shoulder_body = None

    def _prepare(self, env: ArmEnv, it: int) -> None:
        env.restart()
        self.t = 0.0
        self.ham = Recorder(env) if self.hamiltonian else None
        self.shoulder_body = env.model.body_names.index("Right_Arm_1")

    def on_step(self, env: ArmEnv, rec) -> None:
        self.t += self.dt
        arrow = None
        if float(env.mem["request"][0]) > 0.5:      # forward, horizontal, from the right shoulder, 0.25 m
            q = env.plant.q[:1].detach().to("cpu", torch.float64)
            kin = forward_kinematics(_cpu64(env), q)
            start = kin.pos[0, self.shoulder_body].numpy()
            w, x, y, z = (float(v) for v in q[0, 3:7])
            yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
            arrow = np.concatenate((start, start + 0.25 * np.array((math.cos(yaw), math.sin(yaw), 0.0))))
        rec.capture(arrow)
        if self.ham is not None:
            self.ham.capture(self.t)

    def on_end(self, env, path: Path, it: int):
        if self.ham is None:
            return path
        try:
            png = figure(self.ham, path.with_name(f"hamiltonian_{it:05d}.png"),
                         title=f"update {it}: one quiet episode on the pH plant, the right arm asked up at 2 s and 8 s")
        except Exception as exc:  # noqa: BLE001  (the figure must not cost the video)
            print(f"[video] energy figure failed: {type(exc).__name__}: {exc}", flush=True)
            png = None
        return (path, {"Energy/hamiltonian": png}) if png else path


_M64 = {}


def _cpu64(env):
    if "m" not in _M64:
        from ph_k1.model import load_k1
        _M64["m"] = load_k1(dtype=torch.float64, device="cpu")
    return _M64["m"]
