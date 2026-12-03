r"""rsl-rl checkpoint -> the firmware's policy file format (EigenMLPHist .bin, 73 -> 22) for A1.

The byte format, the reader and the numpy forward pass are rl/common/export.py.  A1 has no firmware agent (deploying
it on the robot is a non-goal); the .bin exists so the run's deploy_<it>.bin files and scoring from a .bin work as
for stand and walk.

    python rl/arm/export.py logs/<run>/model_80.pt            # -> logs/<run>/deploy_80.bin
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:  # run as a script
    sys.path.insert(0, str(REPO))

from rl.arm import contract as C  # noqa: E402
from rl.common import export as E  # noqa: E402
from rl.common.export import actor_tensors, read_bin  # noqa: E402,F401  (re-exported)

AGENT = "arm (A1, no firmware agent)"


def check_shapes(tensors) -> None:
    E.check_shapes(tensors, C.OBS_DIM, C.NUM_ACTIONS, C.HIDDEN_DIMS, agent=AGENT)


def export_bin(checkpoint, out_path: str | Path, obs_dim: int = C.OBS_DIM) -> Path:
    return E.export_bin(checkpoint, out_path, obs_dim, C.NUM_ACTIONS, C.HIDDEN_DIMS, agent=AGENT)


def bin_policy(mats):
    """The firmware's forward pass (policy_mlp.cpp) in numpy: obs (n,73) -> actions (n,22)."""
    return E.bin_policy(mats, C.NORMALIZER_EPS)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint")
    ap.add_argument("out", nargs="?", default=None, help="default: deploy_<iteration>.bin next to the checkpoint")
    a = ap.parse_args()
    ck = Path(a.checkpoint)
    out = Path(a.out) if a.out else ck.with_name(ck.stem.replace("model", "deploy") + ".bin")
    print(f"wrote {export_bin(ck, out)}")


if __name__ == "__main__":
    main()
