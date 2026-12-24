"""ERA5 and calendar channels for the radar model: H fields, climatology, environment state."""

import argparse
import json
import time

import numpy as np
import pandas as pd

from . import era5
from . import months as M

# dpd: dew-point depression, t2m − d2m
ENV_VARS = ["tcwv", "log_cape", "kx", "u850", "v850", "u700", "v700", "w700", "dpd"]
CLIM_YEARS = range(2013, 2023)
ENV_DIR = M.ERA5_DIR
STATS = M.ERA5_DIR / "env_stats_2013_2022.json"
CLIM = M.ERA5_DIR / "clim_tp_2013_2022.npy"  # [month, UTC hour, 24, 24], mm
# Channels: 0–2 H, 3–5 climatology, 6–9 sin/cos of day and hour, 10–12 age of H
N20 = 13
RAIN20 = 6  # number of rainfall channels, placed first


def _env_from_channels(ch: dict) -> np.ndarray:
    """Stack the nine environment variables, [T, 9, 24, 24]."""
    out = []
    for v in ENV_VARS:
        out.append(ch["t2m"] - ch["d2m"] if v == "dpd" else ch[v])
    return np.stack(out, 1).astype(np.float32)


def build_env(tags) -> None:
    """Write environment variables by month, skipping existing files."""
    for tag in tags:
        out = ENV_DIR / f"env_{tag}.npz"
        if out.exists():
            continue
        hours, _, ch = era5.channels(tag)
        np.savez_compressed(out, hours=hours, X=_env_from_channels(ch))
        print("env", tag, flush=True)


def build_stats() -> None:
    """Mean and standard deviation of the environment variables, 2013–2022."""
    s, s2, n = np.zeros(len(ENV_VARS)), np.zeros(len(ENV_VARS)), 0
    for y in CLIM_YEARS:
        for m in range(1, 13):
            _, _, ch = era5.channels(f"{y}{m:02d}")
            X = _env_from_channels(ch).astype(np.float64)
            s += X.sum((0, 2, 3))
            s2 += (X**2).sum((0, 2, 3))
            n += X.shape[0] * X.shape[2] * X.shape[3]
        print("stats", y, flush=True)
    mean = s / n
    std = np.sqrt(np.maximum(s2 / n - mean**2, 1e-12))
    STATS.write_text(
        json.dumps(dict(vars=ENV_VARS, mean=mean.tolist(), std=std.tolist(), years=[2013, 2022]))
    )
    print(json.dumps(dict(zip(ENV_VARS, np.round(mean, 3).tolist()))))


def build_clim() -> None:
    """Rainfall climatology by month and UTC hour, 2013–2022."""
    acc = np.zeros((12, 24, 24, 24))
    cnt = np.zeros((12, 24))
    for y in CLIM_YEARS:
        for m in range(1, 13):
            hours, sl = era5.sl_month(f"{y}{m:02d}")
            hod = (hours // 3600) % 24
            for h in range(24):
                sel = hod == h
                acc[m - 1, h] += sl[sel, era5.TP].sum(0)
                cnt[m - 1, h] += sel.sum()
    np.save(CLIM, (acc / cnt[..., None, None]).astype(np.float32))
    print("clim saved", CLIM)


class _HourTable:
    """Look up fields by hour across the monthly files."""

    def __init__(self, prefix: str, key: str, months):
        hrs, arrs = [], []
        for ym in months:
            f = ENV_DIR / f"{prefix}_{ym}.npz"
            if f.exists():
                z = np.load(f)
                hrs.append(z["hours"].astype(np.int64))
                arrs.append(z[key])
        assert hrs, f"không có tệp {prefix}"
        self.hours = np.concatenate(hrs)
        order = np.argsort(self.hours)
        self.hours = self.hours[order]
        self.X = np.concatenate(arrs)[order]

    def get(self, keys: np.ndarray) -> np.ndarray:
        """Missing hours fall back to the next available hour."""
        idx = np.searchsorted(self.hours, keys)
        idx = np.clip(idx, 0, len(self.hours) - 1)
        return self.X[idx]


def _dt(seconds: np.ndarray) -> pd.Series:
    """Convert Unix seconds to a datetime Series."""
    return pd.Series(pd.to_datetime(np.asarray(seconds), unit="s"))


def _months_around(hours_s: np.ndarray) -> list[str]:
    """Months to load, including the 3 hours before the first time."""
    lo = pd.Timestamp(int(np.min(hours_s)) - 3 * 3600, unit="s")
    hi = pd.Timestamp(int(np.max(hours_s)), unit="s")
    return [p.strftime("%Y%m") for p in pd.period_range(lo, hi, freq="M")]


def inputs_for(era5_hour, spec: dict) -> np.ndarray:
    """Stack the channel groups enabled in ``spec``, in the order h3l, clim, env."""
    t = pd.to_datetime(pd.Series(era5_hour)).values.astype("datetime64[s]").astype(np.int64)
    months = _months_around(t)
    parts = []
    if spec.get("h3l"):
        tab = _HourTable("fields", "H", months)
        # The ERA5 branch forecasts 3 hours ahead, so hour k uses H issued at t + k − 3
        parts += [tab.get(t + (k - 3) * 3600)[:, None] for k in (1, 2, 3)]
    if spec.get("clim"):
        clim = np.load(CLIM)
        for k in (1, 2, 3):
            v = _dt(t + k * 3600).dt
            parts.append(clim[v.month.to_numpy() - 1, v.hour.to_numpy()][:, None])
    if spec.get("env"):
        st = json.loads(STATS.read_text())
        tab = _HourTable("env", "X", months)
        X = tab.get(t)
        X = (X - np.array(st["mean"])[None, :, None, None]) / np.array(st["std"])[
            None, :, None, None
        ]
        parts.append(X.astype(np.float32))
    return np.concatenate(parts, 1).astype(np.float32)


def n_rain(spec: dict) -> int:
    """Number of rainfall channels."""
    return 3 * bool(spec.get("h3l")) + 3 * bool(spec.get("clim"))


def n_channels(spec: dict) -> int:
    """Total number of channels."""
    return n_rain(spec) + len(ENV_VARS) * bool(spec.get("env"))


def inputs20(origins: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """Build the 13 channels for each issue time; return (X, flag for complete H fields)."""
    t_ns = pd.to_datetime(origins).values.astype("datetime64[s]").astype(np.int64)
    floor_h = t_ns // 3600 * 3600
    delta_h = (t_ns - floor_h) / 3600.0
    n = len(t_ns)
    months = _months_around(floor_h)
    hrs, Hs = [], []
    for ym in months:
        f = ENV_DIR / f"fields_{ym}.npz"
        if f.exists():
            z = np.load(f)
            hrs.append(z["hours"].astype(np.int64))
            Hs.append(z["H"])
    if not hrs:
        raise FileNotFoundError(f"không có trường H cho các tháng {months} (chạy months era5)")
    hours = np.concatenate(hrs)
    H = np.concatenate(Hs)
    pos = {int(h): i for i, h in enumerate(hours)}
    X = np.zeros((n, N20, 24, 24), np.float32)
    ok = np.ones(n, bool)
    for j, k in enumerate((-2, -1, 0)):
        idx = np.array([pos.get(int(h + k * 3600), -1) for h in floor_h])
        ok &= idx >= 0
        X[:, j] = H[np.maximum(idx, 0)]
        X[:, 10 + j] = (-k + delta_h)[:, None, None]
    clim = np.load(CLIM)
    for j, k in enumerate((1, 2, 3)):
        # Issue time off the hour: interpolate between two climatology hours
        v0 = _dt(floor_h + k * 3600).dt
        v1 = _dt(floor_h + (k + 1) * 3600).dt
        c0 = clim[v0.month.to_numpy() - 1, v0.hour.to_numpy()]
        c1 = clim[v1.month.to_numpy() - 1, v1.hour.to_numpy()]
        X[:, 3 + j] = (1 - delta_h)[:, None, None] * c0 + delta_h[:, None, None] * c1
    tt = _dt(t_ns).dt
    hour = tt.hour.to_numpy() + tt.minute.to_numpy() / 60
    doy = (tt.dayofyear.to_numpy() - 1 + hour / 24) / 365.25
    hod = hour / 24
    for j, v in enumerate(
        (
            np.sin(2 * np.pi * doy),
            np.cos(2 * np.pi * doy),
            np.sin(2 * np.pi * hod),
            np.cos(2 * np.pi * hod),
        )
    ):
        X[:, 6 + j] = v[:, None, None]
    return X, ok


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("env")
    e.add_argument("--months", nargs="+", required=True)
    sub.add_parser("stats")
    sub.add_parser("clim")
    a = ap.parse_args()
    t0 = time.time()
    if a.cmd == "env":
        tags = [t for s in a.months for t in (era5.month_tags(s) if "-" in s else [s])]
        build_env(tags)
    elif a.cmd == "stats":
        build_stats()
    else:
        build_clim()
    print(f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
