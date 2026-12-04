"""Style reward from the discriminator score.

Paper (AMP Eq. 7):  r_S = max(0, 1 - 0.25 * (D(phi) - 1)^2)
The offset, scale and clip bound the reward to [0, 1]; it is 1 when the
discriminator is certain the transition looks like the data (D = +1) and 0 for
D <= -1 (the LSGAN target for policy samples).

``variant="mimickit"``: r_S = -log(max(1 - sigmoid(D), 1e-4)) * scale
(MimicKit ``AMPAgent._calc_disc_rewards`` with ``disc_reward_scale``).
"""

from __future__ import annotations

import torch


@torch.no_grad()
def style_reward(d: torch.Tensor, variant: str = "paper", scale: float = 2.0) -> torch.Tensor:
  if variant == "paper":
    return torch.clamp(1.0 - 0.25 * (d - 1.0).pow(2), min=0.0)
  if variant == "mimickit":
    prob = torch.sigmoid(d)
    return -torch.log(torch.clamp(1.0 - prob, min=1e-4)) * scale
  raise ValueError(f"unknown variant {variant!r}")
