r"""The hand rules as policies (the baselines of A1's score table).

    RulePolicy(stand_policy, "A" | "B", task)

The stand policy (72 inputs: the request is dropped) drives every joint; the right shoulder pitch's action is then
overwritten with the rule's target, (target - home) / action scale:

    rule A: target = the reference (the arm hangs about 21 deg low: the soft PD spring against gravity)
    rule B: target = the reference + holding torque(reference) / kp (holds horizontal at rest; S0: action -2.21)

The rules need the reference, which is not among the 73 inputs: they read it from the environment's task memory
(`ref_source()` -> (B,) tensor).  The start-policy row ("request ignored") is the widened network itself.
"""

from __future__ import annotations

import torch

from . import contract as C


class RulePolicy:
    def __init__(self, stand_policy, rule: str, task, ref_source, n_in: int = C.S.OBS_DIM):
        if rule not in ("A", "B"):
            raise ValueError(f"rule {rule!r}: A or B")
        self.stand, self.rule, self.task, self.ref_source, self.n_in = stand_policy, rule, task, ref_source, n_in

    @torch.no_grad()
    def __call__(self, obs: torch.Tensor) -> torch.Tensor:
        """obs (B, 73) -> actions (B, 22); the network sees its first n_in inputs (72: the request dropped)."""
        a = self.stand(obs[:, :self.n_in]).clone()
        ref = self.ref_source().to(device=a.device, dtype=self.task.dtype)
        a[:, C.RSP_ACTION] = self.task.rule_action(ref, self.rule).to(a.dtype)
        return a
