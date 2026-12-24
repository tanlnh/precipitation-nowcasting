"""ERA5 branch: inputs, two-stage inference and scoring of the +3 h rainfall forecast."""

import argparse
import calendar
import time
import types
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import xarray as xr

from . import paths

G24 = (slice(2, 26), slice(2, 26))  # cropped from the 28 × 29 source grid
G24_LAT = np.round(13.5 - 0.25 * np.arange(24), 4)
LAT20 = G24_LAT[2:22]  # latitudes of the G20 scoring domain
SL_SRC = ["t2m", "u10", "v10", "d2m", "tcwv", "msl", "sp", "tp"]  # variable name in the file
SL_CHANNELS = ["t2m", "u10", "v10", "d2m", "tcwv", "msl", "sp", "tp_mm"]
TP = SL_SRC.index("tp")
LEAD_H = 3  # hours
SEEDS = (17, 29, 43)
TIER1_TRAIN = [f"{y}{m:02d}" for y in range(2013, 2020) for m in range(1, 13)]

# Channel name → variable name in the file
EXTRA_SL = {
    "tcc": "tcc",
    "kx": "kx",
    "totalx": "totalx",
    "blh": "blh",
    "vimdf": "avg_vimdf",
    "u100": "u100",
    "v100": "v100",
    "tisr": "tisr",
}
LOG_SL = ("cape", "cin", "tciw", "tclw")  # log1p-transformed
PL_LEVELS = (700, 850, 925)  # hPa
W_LEVELS = (500, 700, 850, 925)  # hPa


def hours_in(year: int, month: int) -> int:
    """Number of hours in the month."""
    return calendar.monthrange(year, month)[1] * 24


def _utc_hour(unix_seconds: np.ndarray) -> np.ndarray:
    """UTC hour (0–23) from Unix seconds."""
    return (unix_seconds // 3600) % 24


def _hours_of(ds) -> np.ndarray:
    """Time axis in Unix seconds."""
    return ds.valid_time.values.astype("datetime64[s]").astype(np.int64)


@lru_cache(None)
def lsm() -> np.ndarray:
    """Land–sea mask on G24."""
    with xr.open_dataset(paths.ERA5_RAW / "temp/era5_static.nc") as ds:
        return ds.lsm.isel(valid_time=0).values[G24].astype(np.float32)


def sl_month(tag: str) -> tuple[np.ndarray, np.ndarray]:
    """Eight surface variables for one month, [T, 8, 24, 24]; rainfall converted from m to mm."""
    y, m = int(tag[:4]), int(tag[4:])
    with xr.open_dataset(paths.ERA5_RAW / str(y) / f"era5_{tag}.nc") as ds:
        assert ds.tp.attrs.get("units") == "m"
        sl = np.stack(
            [
                ds[v].transpose("valid_time", "latitude", "longitude").values[:, G24[0], G24[1]]
                for v in SL_SRC
            ],
            1,
        ).astype(np.float32)
        hours = _hours_of(ds)
    assert len(hours) == hours_in(y, m) and int((sl[:, TP] < -1e-7).sum()) == 0
    sl[:, TP] = np.maximum(sl[:, TP], 0) * 1000.0
    return hours, sl


def channels(tag: str) -> tuple[np.ndarray, np.ndarray, dict]:
    """All input channels of one month: hours, surface variables, ``{channel: [T, 24, 24]}``."""
    hours, sl = sl_month(tag)
    n = len(hours)
    ch: dict = {}

    with xr.open_dataset(paths.ERA5_RAW / tag[:4] / f"era5_{tag}.nc") as ds:

        def get(v):
            arr = ds[v].transpose("valid_time", "latitude", "longitude").values
            return arr[:, G24[0], G24[1]].astype(np.float64)

        for name, v in EXTRA_SL.items():
            ch[name] = get(v)
        for v in LOG_SL:
            a = get(v)
            if v == "cin":
                # CIN is undefined where there is no convection
                ch["cin_valid"] = np.isfinite(a).astype(np.float64)
                a = np.where(np.isfinite(a), a, 0.0)
            ch[f"log_{v}"] = np.log1p(np.maximum(a, 0.0))

    for i, c in enumerate(SL_CHANNELS):
        ch[c] = sl[:, i]
    ch["lsm"] = np.broadcast_to(lsm(), (n, 24, 24))

    with xr.open_dataset(paths.ERA5_RAW / f"arco_pl/era5_arco_pl_{tag}.nc") as ds:
        assert np.array_equal(_hours_of(ds)[:n], hours)
        assert ds.pressure_level.values.astype(int).tolist() == list(PL_LEVELS)
        for v in "qtuv":
            a = (
                ds[v]
                .isel(valid_time=slice(0, n))
                .transpose("valid_time", "pressure_level", "latitude", "longitude")
                .values
            )
            for k, p in enumerate(PL_LEVELS):
                ch[f"{v}{p}"] = a[:, k, G24[0], G24[1]].astype(np.float32)

    with xr.open_dataset(paths.ERA5_RAW / f"arco_w/era5_arco_w_{tag}.nc") as ds:
        assert np.array_equal(_hours_of(ds)[:n], hours)
        a = (
            ds.w.isel(valid_time=slice(0, n))
            .sel(pressure_level=[float(p) for p in W_LEVELS])
            .transpose("valid_time", "pressure_level", "latitude", "longitude")
            .values
        )
        for k, p in enumerate(W_LEVELS):
            ch[f"w{p}"] = a[:, k, G24[0], G24[1]].astype(np.float32)

    for k, v in ch.items():
        assert np.isfinite(v).all(), f"{tag} {k} không hữu hạn"
    return hours, sl, ch


class DoubleConv(nn.Module):
    """Two Conv 3×3, BatchNorm, ReLU layers."""

    def __init__(self, c_in: int, c_out: int):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(c_in, c_out, 3, padding=1),
            nn.BatchNorm2d(c_out),
            nn.ReLU(),
            nn.Conv2d(c_out, c_out, 3, padding=1),
            nn.BatchNorm2d(c_out),
            nn.ReLU(),
        )

    def forward(self, x):
        return self.layers(x)


class UNetRain(nn.Module):
    """Four-level U-Net predicting rainfall (mm) on G24."""

    def __init__(self, n_channels: int):
        super().__init__()
        w = [16, 32, 64, 128]
        self.down = nn.ModuleList(
            [DoubleConv(n_channels, w[0])] + [DoubleConv(w[i - 1], w[i]) for i in range(1, 4)]
        )
        self.up = nn.ModuleList([DoubleConv(w[i + 1] + w[i], w[i]) for i in [2, 1, 0]])
        self.head = nn.Conv2d(16, 1, 1)

    def forward(self, x):
        skips = []
        for i, block in enumerate(self.down):
            x = block(F.max_pool2d(x, 2) if i else x)
            skips.append(x)
        for block, skip in zip(self.up, reversed(skips[:-1])):
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = block(torch.cat([x, skip], 1))
        return F.softplus(self.head(x))[:, 0]


# Channel name → ClimaX variable name
LONG = {
    "t2m": "2m_temperature",
    "u10": "10m_u_component_of_wind",
    "v10": "10m_v_component_of_wind",
    "lsm": "land_sea_mask",
    "q": "specific_humidity",
    "t": "temperature",
    "u": "u_component_of_wind",
    "v": "v_component_of_wind",
}


def climax_name(channel: str) -> str:
    """``t2m`` → ``2m_temperature``, ``q850`` → ``specific_humidity_850``."""
    return LONG[channel] if channel in LONG else f"{LONG[channel[0]]}_{channel[1:]}"


def _var_ids(module, variables, device):
    """Replacement for ClimaX ``get_var_ids``, which fails under ``inference_mode``."""
    with torch.inference_mode(False):
        return torch.tensor([module.var_map[v] for v in variables], device=device, dtype=torch.long)


class ClimaXRain(nn.Module):
    """ClimaX with a single rainfall output channel (mm) on G24."""

    def __init__(self, names):
        super().__init__()
        import yaml
        from climax.arch import ClimaX

        config = yaml.safe_load(paths.CLIMAX_VOCAB.read_text())
        vocab = list(config["model"]["net"]["init_args"]["default_vars"])
        self.names = list(names)
        self.net = ClimaX(
            vocab,
            img_size=[24, 24],
            patch_size=4,
            embed_dim=1024,
            depth=8,
            decoder_depth=2,
            num_heads=16,
            drop_path=0.1,
            drop_rate=0.1,
            parallel_patch_embed=False,
        )
        self.net.get_var_ids = types.MethodType(_var_ids, self.net)  # type: ignore[method-assign]
        self.net.head[-1] = nn.Linear(1024, 16)  # 4 × 4 cells per patch

    def forward(self, x):
        # 3 hours, divided by 100 following the ClimaX convention
        lead = torch.full((len(x),), 0.03, dtype=x.dtype, device=x.device)
        tokens = self.net.forward_encoder(x, lead, self.names)
        patch = self.net.head(tokens)
        field = patch.reshape(len(x), 6, 6, 4, 4, 1).permute(0, 5, 1, 3, 2, 4)
        field = field.reshape(len(x), 1, 24, 24)
        return F.softplus(field)[:, 0]


class CnnHead(nn.Module):
    """CNN head combining the U-Net mean with the ClimaX mean."""

    def __init__(self, c_in: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(c_in, 16, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 16, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 1, 1),
        )

    def forward(self, x):
        return F.softplus(self.net(x))[:, 0]


def tier1(arm: str, seed: int, dev):
    """Load a stage-1 model, its input channel names and normalization statistics."""
    ck = torch.load(
        paths.ARTIFACTS / f"era5/{arm}_s{seed}.pt", map_location="cpu", weights_only=False
    )
    meta = ck["meta"]
    chans = meta.get("input_channels") or list(meta["norm"])
    if arm == "c16":
        model = ClimaXRain([climax_name(c) for c in chans])
    else:
        model = UNetRain(len(chans))
    model.load_state_dict(ck["model"])
    return model.to(dev).eval(), chans, meta["norm"]


def infer(ch: dict, n: int, dev=None, bs: int = 64):
    """Run both stages over ``n`` hours: family means, members, CNN heads and H."""
    # Enable TF32 as in training; without it ClimaX deviates by about 3e-3 mm
    old = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    try:
        return _infer(ch, n, dev, bs)
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = old


def _infer(ch, n, dev, bs):
    dev = dev or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    preds, single = {}, {}

    # Stage 1: two model families with three seeds each
    for arm in ("unetall_w", "c16"):
        per_seed = []
        for s in SEEDS:
            model, chans, stats = tier1(arm, s, dev)
            out = []
            for i in range(0, n, bs):
                X = np.stack(
                    [
                        (np.asarray(ch[c][i : i + bs], np.float64) - stats[c]["mean"])
                        / stats[c]["std"]
                        for c in chans
                    ],
                    1,
                ).astype(np.float32)
                with torch.no_grad():
                    out.append(model(torch.from_numpy(X).to(dev)).float().cpu())
            per_seed.append(torch.cat(out).numpy())
            single[f"{arm}_s{s}"] = per_seed[-1]
            del model
            if dev.type == "cuda":
                torch.cuda.empty_cache()
        preds[arm] = np.mean(per_seed, 0)

    # Stage 2: three CNN heads
    X2 = torch.from_numpy(np.stack([preds["unetall_w"], preds["c16"]], 1).astype(np.float32))
    X2 = X2.to(dev)
    heads = {}
    for s in SEEDS:
        head = CnnHead(2).to(dev)
        ck = torch.load(
            paths.ARTIFACTS / f"era5/head_s{s}.pt", map_location="cpu", weights_only=False
        )
        head.load_state_dict(ck["model"])
        head.eval()
        with torch.no_grad():
            heads[s] = torch.cat([head(X2[i : i + 512]).cpu() for i in range(0, n, 512)]).numpy()
    return preds, single, heads, np.mean([heads[s] for s in SEEDS], 0)


def month_tags(spec: str) -> list[str]:
    """``"202301-202306"`` → ``["202301", ..., "202306"]``."""
    lo, hi = spec.split("-")
    months = pd.period_range(f"{lo[:4]}-{lo[4:]}", f"{hi[:4]}-{hi[4:]}", freq="M")
    return [str(p) for p in months.strftime("%Y%m")]  # type: ignore[attr-defined]


def build(tags: list[str], end=None):
    """Concatenate the inputs of consecutive months, dropping hours after ``end``."""
    all_hours, all_sl, all_ch = [], [], {}
    for t in tags:
        hours, sl, ch = channels(t)
        all_hours.append(hours)
        all_sl.append(sl)
        for k, v in ch.items():
            all_ch.setdefault(k, []).append(np.asarray(v))
    hours = np.concatenate(all_hours)
    sl = np.concatenate(all_sl)
    ch = {k: np.concatenate(v) for k, v in all_ch.items()}
    assert (np.diff(hours) == 3600).all(), "giờ không liên tục"
    if end is not None:
        keep = hours <= np.datetime64(end, "s").astype(np.int64)
        hours, sl = hours[keep], sl[keep]
        ch = {k: v[keep] for k, v in ch.items()}
    return hours, sl, ch


def fields(tags: list[str], out=None, end=None):
    """Generate field H and the mean of each model family; write to ``out`` if given."""
    hours, sl, ch = build(tags, end)
    preds, single, heads, H = infer(ch, len(hours))
    res = dict(
        hours=hours,
        H=H.astype(np.float32),
        E_ens=preds["unetall_w"].astype(np.float32),
        C16_ens=preds["c16"].astype(np.float32),
    )
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out, **res)
    return res, sl, single, heads


@lru_cache(None)
def train_refs():
    """Per-cell 99th percentile and climatology by UTC hour over the training set."""
    tp, hour = [], []
    for t in TIER1_TRAIN:
        h, sl = sl_month(t)
        tp.append(sl[:, TP, 2:22, 2:22])
        hour.append(_utc_hour(h))
    tp = np.concatenate(tp)
    hour = np.concatenate(hour)
    p99 = np.quantile(tp[3:], 0.99, axis=0)
    clim = np.stack([tp[hour == h].mean(0) for h in range(24)]).astype(np.float64)
    return p99, clim


def wmse(P: np.ndarray, Y: np.ndarray) -> float:
    """MSE weighted by cos(latitude)."""
    w = np.broadcast_to(np.cos(np.deg2rad(LAT20))[:, None], Y.shape[-2:]).reshape(1, -1)
    e = (P.reshape(len(P), -1) - Y.reshape(len(Y), -1)) ** 2
    return float((e * w).sum() / (w.sum() * len(P)))


def _csi(hit, union) -> float:
    """CSI from the intersection and union masks."""
    return float(hit.sum() / max(union.sum(), 1))


def score_one(name: str, Pg, Yg, p99, period: str) -> dict:
    """Metrics of one forecast over one period."""
    tail = Yg >= p99
    return dict(
        model=name,
        period=period,
        n=len(Yg),
        wmse=wmse(Pg, Yg),
        csi_1mm=_csi((Yg >= 1) & (Pg >= 1), (Yg >= 1) | (Pg >= 1)),
        csi_p99=_csi((Yg >= p99) & (Pg >= p99), (Yg >= p99) | (Pg >= p99)),
        bias_mm=float((Pg - Yg).mean()),
        tail_bias_mm=float((Pg[tail] - Yg[tail]).mean()) if tail.any() else np.nan,
    )


def score(tags, res, sl, single, heads) -> pd.DataFrame:
    """Score every model and reference forecast, over the whole period and by month."""
    hours = res["hours"]
    p99, clim = train_refs()
    origin = hours[:-LEAD_H]
    Y = sl[LEAD_H:, TP, 2:22, 2:22].astype(np.float64)
    target_hour = _utc_hour(hours[LEAD_H:])
    month = pd.to_datetime(origin, unit="s").strftime("%Y%m").values

    models = {f"H-ens+C16_s{s}": heads[s] for s in SEEDS}
    models.update(
        {
            "H-ens+C16 (trường Fusion)": res["H"],
            "E-ens": res["E_ens"],
            "C16-ens": res["C16_ens"],
            **single,
        }
    )
    baselines = {
        "dry": np.zeros_like(Y),
        "persistence tp(t)": sl[:-LEAD_H, TP, 2:22, 2:22].astype(np.float64),
        "climatology giờ UTC": clim[target_hour],
    }
    periods = {"all": np.ones(len(origin), bool), **{t: month == t for t in tags}}
    if any(t.endswith(("05", "06")) for t in tags):
        periods["05-06"] = np.isin([m[-2:] for m in month], ["05", "06"])

    rows = []
    for period, mask in periods.items():
        if not mask.any():
            continue
        for name, P in models.items():
            Pg = P[:-LEAD_H][mask][:, 2:22, 2:22].astype(np.float64)
            rows.append(score_one(name, Pg, Y[mask], p99, period))
        for name, P in baselines.items():
            rows.append(score_one(name, P[mask], Y[mask], p99, period))
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--months", required=True, help="YYYYMM-YYYYMM")
    ap.add_argument("--tag", required=True, help="tên thư mục con trong results/era5/")
    ap.add_argument("--end", help="giờ cuối (ISO) — ví dụ 2025-08-25T23:00")
    ap.add_argument("--score", action="store_true", help="chấm WMSE G20 + baseline")
    a = ap.parse_args()

    tags = month_tags(a.months)
    out = paths.WORK / "era5" / a.tag
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    res, sl, single, heads = fields(tags, out / "fields.npz", a.end)
    print(
        f"{len(res['hours'])} giờ, H TB {res['H'].mean():.4f} mm, {time.time() - t0:.0f} s",
        flush=True,
    )
    if a.score:
        R = score(tags, res, sl, single, heads)
        R.to_csv(out / "scores.csv", index=False)
        print(R[R.period.isin(["all", "05-06"])].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
