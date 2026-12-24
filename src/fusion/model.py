"""Radar–ERA5 fusion U-Net, loss function and input preparation."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import contract

# Inputs enabled in each configuration; the architecture is the same
ARMS = {
    "R6-low": dict(col=False, era5=None),
    "R6-col": dict(col=True, era5=None),
    "R6-col+H": dict(col=True, era5="h3"),
    "R6-col+Hmean": dict(col=True, era5="hmean"),  # control: ERA5 hourly mean
}

W = (24, 32, 48, 64, 96)  # channels per level
STEM = 16  # channels per radar branch
K_ENV = 16  # ERA5 channels at the bottleneck
LEADS = 3  # number of lead hours
N_INPUT_SLOTS = 6

# Scale factors in the order of radar.FEATS; None: log1p (VIL)
COL_SCALE = [65.0, 65.0, 65.0, 15.0, None]


def gn(channels: int) -> nn.GroupNorm:
    """GroupNorm with 4 groups, or 1 group if the channel count is not divisible by 4."""
    return nn.GroupNorm(4 if channels % 4 == 0 else 1, channels)


class DC(nn.Module):
    """Two Conv 3×3, GroupNorm, SiLU layers."""

    def __init__(self, c_in: int, c_out: int):
        super().__init__()
        self.f = nn.Sequential(
            nn.Conv2d(c_in, c_out, 3, padding=1),
            gn(c_out),
            nn.SiLU(),
            nn.Conv2d(c_out, c_out, 3, padding=1),
            gn(c_out),
            nn.SiLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.f(x)


class Fusion16(nn.Module):
    """Five-level U-Net on the 2 km grid, with ERA5 fused at the 20 × 20 bottleneck.

    Attribute names are checkpoint keys and must not change.
    """

    M: torch.Tensor
    cover: torch.Tensor

    def __init__(self, M, cover, arm: str):
        super().__init__()
        self.cfg = ARMS[arm]
        self.register_buffer("M", torch.as_tensor(M, dtype=torch.float32))
        self.register_buffer(
            "cover", torch.as_tensor(cover, dtype=torch.float32).reshape(1, 1, 20, 20)
        )
        self.s_low, self.s_c1, self.s_c2 = DC(12, STEM), DC(36, STEM), DC(36, STEM)
        self.env = nn.Sequential(nn.Conv2d(3, K_ENV, 1), nn.SiLU())
        self.enc = nn.ModuleList([DC(3 * STEM, W[0])] + [DC(W[i - 1], W[i]) for i in range(1, 5)])
        self.mid = DC(W[4] + K_ENV, W[4])
        self.dec = nn.ModuleList([DC(W[i + 1] + W[i], W[i]) for i in range(3, -1, -1)])
        self.head = nn.Conv2d(W[0], 3 * LEADS, 1)
        assert self.head.bias is not None
        nn.init.zeros_(self.head.weight)
        # Start from a low rain probability
        nn.init.constant_(self.head.bias, -2.0)

    def forward(self, low, c1, c2, g, age):
        """Return rainfall (mm) and two logits a, b, each [B, 3, 640, 640]."""
        if not self.cfg["col"]:
            c1, c2 = torch.zeros_like(c1), torch.zeros_like(c2)
        x = torch.cat([self.s_low(low), self.s_c1(c1), self.s_c2(c2)], 1)

        era5_b20 = (g.reshape(len(g), 576) @ self.M.T).reshape(-1, 1, 20, 20)
        env = torch.cat(
            [
                torch.log1p(era5_b20.clamp_min(0)),
                self.cover.expand(len(g), -1, -1, -1),
                age.reshape(-1, 1, 1, 1).expand(-1, 1, 20, 20),
            ],
            1,
        )
        if self.cfg["era5"] is None:
            env = torch.zeros_like(env)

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


def probs(a: torch.Tensor, b: torch.Tensor):
    """P1 = σ(a), P5 = σ(a)·σ(b) and their logs; P5 ≤ P1 always holds."""
    log_p1 = F.logsigmoid(a)
    log_p5 = log_p1 + F.logsigmoid(b)
    return log_p1.exp(), log_p5.exp(), log_p1, log_p5


def bce_logp(log_p: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Binary cross-entropy computed from log probabilities."""
    log_1mp = torch.log1p(-log_p.exp().clamp(max=1 - 1e-6))
    return -(y * log_p + (1 - y) * log_1mp)


def labels(lab: torch.Tensor):
    """Convert 19 QPE slots to three-hour rainfall (mm) and a mask of 60-minute coverage."""
    ok = torch.isfinite(lab)
    z = torch.where(ok, lab, torch.zeros_like(lab))
    amounts, supports = [], []
    for k in range(LEADS):
        # Trapezoidal integration over the 7 slots of each hour
        sl = slice(6 * k, 6 * k + 7)
        seg_ok = ok[:, sl][:, :-1] & ok[:, sl][:, 1:]
        seg = 0.5 * (z[:, sl][:, :-1] + z[:, sl][:, 1:]) * (10 / 60)
        amounts.append(torch.where(seg_ok, seg, torch.zeros_like(seg)).sum(1))
        supports.append(seg_ok.all(1))
    return torch.stack(amounts, 1), torch.stack(supports, 1)


def loss_fn(out, A, S, region, scale):
    """Normalized MSE plus two BCE terms, averaged over hours; also returns each term."""
    amount, a, b = out
    _, _, log_p1, log_p5 = probs(a, b)
    mask = (S & region).float()
    den = mask.sum((0, 2, 3)).clamp_min(1)
    y1, y5 = (A >= 1).float(), (A >= 5).float()
    mse = (((amount - A) ** 2) * mask).sum((0, 2, 3)) / den / (scale**2)
    bce1 = (bce_logp(log_p1, y1) * mask).sum((0, 2, 3)) / den
    bce5 = (bce_logp(log_p5, y5) * mask).sum((0, 2, 3)) / den
    parts = dict(
        mse=mse.detach().cpu().tolist(),
        bce1=bce1.detach().cpu().tolist(),
        bce5=bce5.detach().cpu().tolist(),
    )
    return (mse + bce1 + bce5).mean(), parts


def to2km(q: torch.Tensor) -> torch.Tensor:
    """Aggregate QPE to the 2 km grid: 6 log1p(rain) channels and 6 coverage channels."""
    valid = torch.isfinite(q)
    z = torch.where(valid, q, torch.zeros_like(q))
    total = F.avg_pool2d(z, 2)
    cover = F.avg_pool2d(valid.float(), 2)
    return torch.cat([torch.log1p((total / cover.clamp_min(1e-6)).clamp_min(0)), cover], 1)


def col_in(c: torch.Tensor) -> torch.Tensor:
    """Normalize column features: 30 value channels and 6 validity channels."""
    valid = torch.isfinite(c)
    z = torch.where(valid, c, torch.zeros_like(c))
    parts = []
    for f in range(5):
        x = z[:, :, f]
        if COL_SCALE[f] is None:
            parts.append(torch.log1p(x.clamp_min(0)) / math.log1p(80.0))
        else:
            parts.append(x / COL_SCALE[f])
    return torch.cat(parts + [valid.all(2).float()], 1)


def model_inputs(qpe, col1, col2_crop, cd2_ok, era5_field, era5_age):
    """Convert raw tensors to the model inputs ``(low, c1, c2, g, age)``."""
    # If any of the six CD2 volumes is missing, drop CD2 entirely
    col2_crop = torch.where(
        cd2_ok.reshape(-1, 1, 1, 1, 1), col2_crop, torch.full_like(col2_crop, float("nan"))
    )
    n = contract.COL_N
    col2 = torch.full(
        (len(col2_crop), N_INPUT_SLOTS, 5, n, n), float("nan"), device=col2_crop.device
    )
    col2[..., contract.CD2_CROP, contract.CD2_CROP] = col2_crop
    return to2km(qpe), col_in(col1), col_in(col2), era5_field, era5_age
