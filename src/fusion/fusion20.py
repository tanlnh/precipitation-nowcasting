"""Fusion16 with 14 environment channels at the bottleneck; each variant enables a subset."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import era5feat as EF
from . import model as FM

# Channels: 0–2 H, 3–5 climatology, 6–9 calendar, 10–12 age of H, 13 coverage
GROUPS = {
    "h3": [2, 12, 13],
    "h3l": [0, 1, 2, 10, 11, 12, 13],
    "cal": [6, 7, 8, 9, 13],
    "clim": [3, 4, 5, 13],
}
MASKS = {
    "none": [],
    "D": ["cal"],
    "D+C": ["cal", "clim"],
    "H3": ["h3"],
    "H3L": ["h3l"],
}


def mask_vector(name: str) -> torch.Tensor:
    """0/1 vector selecting the environment channels."""
    m = torch.zeros(EF.N20 + 1)
    for g in MASKS[name]:
        m[GROUPS[g]] = 1.0
    return m


class Fusion20(FM.Fusion16):
    """Same network body as Fusion16; disabled environment channels are multiplied by 0."""

    env_mask: torch.Tensor

    def __init__(self, M, cover, mask: str):
        super().__init__(M, cover, "R6-col")
        self.env = nn.Sequential(nn.Conv2d(EF.N20 + 1, FM.K_ENV, 1), nn.SiLU())
        self.register_buffer("env_mask", mask_vector(mask).reshape(1, -1, 1, 1))
        self.mask_name = mask

    def forward(self, low, c1, c2, g, age):
        x = torch.cat([self.s_low(low), self.s_c1(c1), self.s_c2(c2)], 1)
        B = len(g)
        proj = (g.reshape(B, EF.N20, 576) @ self.M.T).reshape(B, EF.N20, 20, 20)
        rain = torch.log1p(proj[:, : EF.RAIN20].clamp_min(0))
        env = torch.cat([rain, proj[:, EF.RAIN20 :], self.cover.expand(B, -1, -1, -1)], 1)
        env = env * self.env_mask
        skips = []
        for i, block in enumerate(self.enc):
            x = block(F.avg_pool2d(x, 2) if i else x)
            skips.append(x)
        x = self.mid(torch.cat([x, self.env(env)], 1))
        for block, skip in zip(self.dec, reversed(skips[:-1])):
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = block(torch.cat([x, skip], 1))
        out = F.interpolate(
            self.head(x).float(), scale_factor=2, mode="bilinear", align_corners=False
        )
        amount, logit_a, logit_b = out[:, 0:3], out[:, 3:6], out[:, 6:9]
        return F.softplus(amount), logit_a, logit_b
