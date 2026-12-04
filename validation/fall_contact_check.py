r"""Does a falling K1 lie ON the floor in the pH plant?  (whole-body ground contact, ph_k1/model.py body_contacts)

    ~/Dokumente/Robotics/venv/bin/python validation/fall_contact_check.py [--tilt 30] [--seconds 3]

The robot starts with its soles on the floor, tilted forward, motors limp (0 V), and falls for a few seconds of 1 ms
plant steps (float64, CPU).  Checks:
  * body points touch: which bodies other than the feet had a contact point active at some step
  * on the floor: the lowest contact point at the end sinks only millimetres (the contact spring), not through
  * no energy is created: H(end) - H(start) - (supplied - dissipated) <= 0.  The 1 ms semi-implicit step removes some
    energy at impacts without booking it (numerical damping); the share of the released energy is printed.
    (First version demanded |residual| < 0.5 J; a fall gave -8.8 J, so that bar was wrong for impacts.)
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ph_k1.model import NJ, load_k1  # noqa: E402
from ph_k1.plant import K1PHPlant  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tilt", type=float, default=30.0, help="forward tilt at the start, degrees")
    ap.add_argument("--seconds", type=float, default=3.0)
    a = ap.parse_args()

    model = load_k1()
    pl = K1PHPlant(model=model, batch=1)
    half = math.radians(a.tilt) / 2
    pl.reset(base_quat=(math.cos(half), 0.0, math.sin(half), 0.0))
    E0 = pl.energy()["total"].item()
    sole, body = model.contact_is_sole, model.contact_body
    touched = torch.zeros(model.ncontact, dtype=torch.bool)
    volts = torch.zeros(1, NJ, dtype=pl.dtype)
    for _ in range(int(round(a.seconds / pl.h))):
        info = pl.step(volts)
        touched |= info.contact_active[0].cpu()

    kin = pl.kinematics()
    z = pl._sole_points(kin)[0, :, 2]
    led = pl.ledger
    res = pl.energy()["total"].item() - E0 - (led.supplied.item() - led.dissipated.item())
    names = model.body_names
    hit = sorted({names[int(body[i])] for i in range(model.ncontact) if touched[i] and not sole[i]})
    trunk_z = float(kin.pos[0, names.index("Trunk"), 2])
    fz = info.contact_force[0, :, 2]
    print(f"contact points: {model.ncontact} ({int(sole.sum())} sole, {int((~sole).sum())} on other bodies)")
    print(f"bodies other than the feet that touched the floor: {', '.join(hit) or 'none'}")
    print(f"lowest contact point at the end: {1000 * float(z.min()):.1f} mm   trunk origin height: {trunk_z:.3f} m")
    print(f"floor force at the end: {float(fz.sum()):.1f} N (weight {model.total_mass * 9.81:.1f} N), "
          f"{100 * float(fz[~sole].sum() / fz.sum().clamp_min(1e-9)):.0f} % through non-sole points")
    released = E0 - pl.energy()["total"].item()
    print(f"energy: {released:.1f} J released by the fall; not booked by the ledger: {res:.2f} J "
          f"({100 * -res / max(released, 1e-9):.0f} %, numerical damping of the step; must be <= 0)")
    ok = bool(hit) and float(z.min()) > -0.01 and res <= 1e-6
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
