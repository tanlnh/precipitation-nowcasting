"""Read Sigmet volumes, sample them onto grids, compute QPE and column features."""

from datetime import datetime
from functools import lru_cache

import numpy as np
import pandas as pd

from . import contract, inventory

N, DX = 640, 1000.0  # R640 grid, m
KA = 4 / 3 * 6371000.0  # effective Earth radius, m
ANT = 35.0  # antenna height, m
DBT_UNKNOWN = 20.0  # dBZ; DBZ2 masked and DBT2 below this threshold: no echo
MAX_DAZ_DEG = 1.0  # maximum azimuth offset between ray and cell

STATE_OUTSIDE = 0  # no ray passes through
STATE_ECHO = 1  # echo present
STATE_NO_ECHO = 2  # no echo
STATE_UNKNOWN = 4  # undetermined

FEATS = ["CMAX", "Z_6p5km", "Z_8km", "ET30", "VIL"]


def volumes(day_lo: int, day_hi: int, year: int = 2025, month: int = 8) -> tuple[dict, dict]:
    """CD1 and CD2 volumes for each 10-minute slot, as ``{slot: {path, generated}}``."""
    cd1: dict = {}
    cd2: dict = {}
    for header in inventory.headers(year, month):
        start = datetime.fromisoformat(header["start"])
        if start.year != year or start.month != month or not (day_lo <= start.day <= day_hi):
            continue
        slot = pd.Timestamp(start.replace(minute=start.minute // 10 * 10, second=0, microsecond=0))
        generated = pd.Timestamp(header["generated"])
        if header["mode"] == "CD1":
            # Several volumes in one slot: keep the one that started first
            if slot not in cd1 or start < cd1[slot]["start"]:
                cd1[slot] = dict(path=header["path"], start=start, generated=generated)
        elif header["mode"] == "CD2" and slot not in cd2:
            cd2[slot] = dict(path=header["path"], generated=generated)
    return cd1, cd2


def _pyart_read(path: str):
    """Read the DBZ2 and DBT2 fields."""
    import pyart

    return pyart.io.read_sigmet(
        str(inventory.resolve(path)), file_field_names=True, include_fields=["DBZ2", "DBT2"]
    )


def read_ppi(path: str) -> dict:
    """First sweep, at the lowest elevation."""
    radar = _pyart_read(path)
    sweep = radar.get_slice(0)
    return dict(
        az=radar.azimuth["data"][sweep].astype(np.float64),
        el=radar.elevation["data"][sweep].astype(np.float64),
        t=radar.time["data"][sweep].astype(np.float64),
        rng=radar.range["data"].astype(np.float64),
        dbz=radar.fields["DBZ2"]["data"][sweep],
        dbt=radar.fields["DBT2"]["data"][sweep],
        fixed=float(radar.fixed_angle["data"][0]),
        nsweeps=int(radar.nsweeps),
    )


def read_volume(path: str) -> list[dict]:
    """All sweeps of the volume, by increasing elevation."""
    radar = _pyart_read(path)
    sweeps = []
    for k in range(radar.nsweeps):
        sl = radar.get_slice(k)
        sweeps.append(
            dict(
                fixed=float(radar.fixed_angle["data"][k]),
                az=radar.azimuth["data"][sl].astype(np.float64),
                el=radar.elevation["data"][sl].astype(np.float64),
                rng=radar.range["data"].astype(np.float64),
                dbz=radar.fields["DBZ2"]["data"][sl],
                dbt=radar.fields["DBT2"]["data"][sl],
            )
        )
    return sorted(sweeps, key=lambda s: s["fixed"])


def _nearest_ray_and_gate(sweep: dict, target_az: np.ndarray, ground: np.ndarray):
    """Nearest ray, azimuth offset, nearest gate and slant range of each cell."""
    order = np.argsort(sweep["az"])
    az_sorted = sweep["az"][order]
    # Wrap around 0/360°
    az_ext = np.r_[az_sorted[-1] - 360, az_sorted, az_sorted[0] + 360]
    ray_ext = np.r_[order[-1], order, order[0]]
    k = np.clip(np.searchsorted(az_ext, target_az), 1, len(az_ext) - 1)
    pick = np.where(np.abs(target_az - az_ext[k - 1]) <= np.abs(az_ext[k] - target_az), k - 1, k)
    ray = ray_ext[pick]
    d_az = np.abs((az_ext[pick] - target_az + 180) % 360 - 180)

    # Slant range from the 4/3 Earth radius model
    elev = np.deg2rad(sweep["el"][ray])
    theta = ground / KA
    slant = KA * np.sin(theta) / np.cos(elev + theta)
    r0, dr = sweep["rng"][0], sweep["rng"][1] - sweep["rng"][0]
    gate = np.rint((slant - r0) / dr).astype(np.int64)
    return ray, d_az, gate, slant


def _classify(geom, dbz_masked, dbt_masked, dbt_value, strict: bool = False):
    """Split gates into three groups: echo, no echo, undetermined."""
    observed = geom & ~dbz_masked
    dbt_says_dry = dbt_masked if strict else (dbt_masked | (dbt_value < DBT_UNKNOWN))
    no_echo = geom & dbz_masked & dbt_says_dry
    unknown = geom & dbz_masked & ~no_echo
    return observed, no_echo, unknown


@lru_cache(None)
def target_geometry() -> tuple[np.ndarray, np.ndarray]:
    """Azimuth (degrees) and ground range (m) of the R640 cells."""
    axis = (np.arange(N) - (N - 1) / 2) * DX
    xx, yy = np.meshgrid(axis, axis[::-1])
    return (np.rad2deg(np.arctan2(xx, yy)) % 360).astype(np.float64), np.hypot(xx, yy)


def grid_ppi(ppi: dict, strict: bool = False) -> dict:
    """Sample the lowest sweep onto R640."""
    target_az, ground = target_geometry()
    ray, d_az, gate, slant = _nearest_ray_and_gate(ppi, target_az, ground)
    r0, dr = ppi["rng"][0], ppi["rng"][1] - ppi["rng"][0]
    n_gates = len(ppi["rng"])
    gate_clipped = gate.clip(0, n_gates - 1)
    geom = (
        (d_az <= MAX_DAZ_DEG)
        & (gate >= 0)
        & (gate < n_gates)
        & (np.abs(slant - (r0 + gate_clipped * dr)) <= dr / 2 + 1e-6)
    )
    gate = gate_clipped

    dbz, dbt = ppi["dbz"], ppi["dbt"]
    dbz_value = dbz.filled(np.nan)[ray, gate]
    dbz_masked = np.ma.getmaskarray(dbz)[ray, gate]
    dbt_value = dbt.filled(np.nan)[ray, gate]
    dbt_masked = np.ma.getmaskarray(dbt)[ray, gate]
    observed, no_echo, unknown = _classify(geom, dbz_masked, dbt_masked, dbt_value, strict)

    state = np.zeros(target_az.shape, np.uint8)
    state[observed] = STATE_ECHO
    state[no_echo] = STATE_NO_ECHO
    state[unknown] = STATE_UNKNOWN
    return dict(
        dbz=np.where(observed, dbz_value, np.nan).astype(np.float32),
        state=state,
        ray_t=np.where(geom, np.rint(ppi["t"][ray]), -1).astype(np.int16),  # s from volume start
        d_az=d_az.astype(np.float32),
    )


def qpe(dbz: np.ndarray, state: np.ndarray, f10: bool = False) -> np.ndarray:
    """Rain rate (mm/h) from Marshall–Palmer, Z = 200 R^1.6.

    ``f10`` sets echoes below 10 dBZ to 0 mm/h.
    """
    z = np.where(state == STATE_ECHO, dbz, np.nan).astype(np.float64)
    if f10:
        z = np.where(z < 10, -np.inf, z)
    rate = np.where(np.isfinite(z), (10 ** (z / 10) / 200.0) ** (1 / 1.6), 0.0)
    rate = np.where(state == STATE_ECHO, np.where(np.isneginf(z), 0.0, rate), rate)
    rate = np.where(state == STATE_NO_ECHO, 0.0, rate)
    # Unobserved cells stay NaN rather than 0 mm/h
    rate = np.where((state == STATE_OUTSIDE) | (state == STATE_UNKNOWN), np.nan, rate)
    return rate.astype(np.float32)


def qpe_r640(path: str) -> np.ndarray:
    """Low-level QPE of one CD1 volume, [640, 640]."""
    g = grid_ppi(read_ppi(path))
    return qpe(g["dbz"], g["state"]).astype(np.float16)


def grid2km(n: int = contract.COL_N, off: int = 0, size: int | None = None):
    """Azimuth (degrees) and ground range (m) of the 2 km grid."""
    size = size or n
    axis = (np.arange(n) - (n - 1) / 2) * 2000.0
    axis = axis[off : off + size]
    xx, yy = np.meshgrid(axis, axis[::-1])
    return (np.rad2deg(np.arctan2(xx, yy)) % 360), np.hypot(xx, yy)


def sample_sweep(sweep: dict, target_az: np.ndarray, ground: np.ndarray):
    """Sample one sweep: dBZ (no echo = 0, missing = NaN) and state."""
    ray, d_az, gate, _ = _nearest_ray_and_gate(sweep, target_az, ground)
    n_gates = len(sweep["rng"])
    geom = (d_az <= MAX_DAZ_DEG) & (gate >= 0) & (gate < n_gates)
    gate = gate.clip(0, n_gates - 1)

    dbz_masked = np.ma.getmaskarray(sweep["dbz"])[ray, gate]
    dbz_value = sweep["dbz"].filled(np.nan)[ray, gate]
    dbt_masked = np.ma.getmaskarray(sweep["dbt"])[ray, gate]
    dbt_value = sweep["dbt"].filled(np.nan)[ray, gate]
    observed, no_echo, unknown = _classify(geom, dbz_masked, dbt_masked, dbt_value)

    state = np.zeros(target_az.shape, np.uint8)
    state[observed] = STATE_ECHO
    state[no_echo] = STATE_NO_ECHO
    state[unknown] = STATE_UNKNOWN
    value = np.full(target_az.shape, np.nan)
    value[observed] = np.clip(dbz_value[observed], 0, 75)
    value[no_echo] = 0.0
    return value, state


def beam_h(ground: np.ndarray, el_deg: float) -> np.ndarray:
    """Beam-centre height above sea level (m)."""
    elev = np.deg2rad(el_deg)
    theta = ground / KA
    slant = KA * np.sin(theta) / np.cos(elev + theta)
    return np.sqrt(slant**2 + KA**2 + 2 * slant * KA * np.sin(elev)) - KA + ANT


def column(sweeps: list[dict], target_az: np.ndarray, ground: np.ndarray):
    """Column features from all sweeps and the state of the lowest sweep."""
    refl = np.stack([sample_sweep(s, target_az, ground)[0] for s in sweeps])
    height = np.stack([beam_h(ground, s["fixed"]) for s in sweeps])
    sampled = np.isfinite(refl)
    any_sample = sampled.any(0)
    out = {}

    out["CMAX"] = np.where(any_sample, np.nanmax(np.where(sampled, refl, -np.inf), 0), np.nan)

    # Linear interpolation between the two sweeps bracketing height h0
    for name, h0 in (("Z_6p5km", 6500.0), ("Z_8km", 8000.0)):
        z = np.full(target_az.shape, np.nan)
        for k in range(len(sweeps) - 1):
            sel = (height[k] <= h0) & (h0 < height[k + 1]) & sampled[k] & sampled[k + 1]
            w = (h0 - height[k][sel]) / (height[k + 1][sel] - height[k][sel])
            z[sel] = (1 - w) * refl[k][sel] + w * refl[k + 1][sel]
        out[name] = z

    # Greatest height with echo ≥ 30 dBZ (km)
    hit = sampled & (np.nan_to_num(refl) >= 30)
    out["ET30"] = np.where(any_sample, np.max(np.where(hit, height, 0), 0) / 1000.0, np.nan)
    # Topmost sweep still ≥ 30 dBZ: the true top may lie above the scanned volume
    top = np.full(target_az.shape, -1)
    for k in range(len(sweeps)):
        top[sampled[k]] = k
    top_refl = np.take_along_axis(np.nan_to_num(refl), np.maximum(top, 0)[None], 0)[0]
    out["ET30_top_not_seen"] = ((top >= 0) & (top_refl >= 30)).astype(np.uint8)

    # VIL after Greene–Clark, Z capped at 56 dBZ
    z_linear = np.where(
        sampled & (np.nan_to_num(refl) > 0), 10 ** (np.minimum(np.nan_to_num(refl), 56) / 10), 0.0
    )
    vil = np.zeros(target_az.shape)
    partial = np.zeros(target_az.shape, bool)
    for k in range(len(sweeps) - 1):
        both = sampled[k] & sampled[k + 1]
        layer = (
            3.44e-6 * ((z_linear[k] + z_linear[k + 1]) / 2) ** (4 / 7) * (height[k + 1] - height[k])
        )
        vil += np.where(both, layer, 0.0)
        partial |= ~both
    out["VIL"] = np.where(any_sample, vil, np.nan)
    out["VIL_partial"] = (partial & any_sample).astype(np.uint8)

    state_lowest = sample_sweep(sweeps[0], target_az, ground)[1]
    return out, state_lowest


# CD2 covers only the central part of the 2 km grid
_AZ_CD1, _GROUND_CD1 = grid2km()
_AZ_CD2 = _AZ_CD1[contract.CD2_CROP, contract.CD2_CROP]
_GROUND_CD2 = _GROUND_CD1[contract.CD2_CROP, contract.CD2_CROP]


def column_features(path: str, mode: str) -> np.ndarray:
    """Column features in the order of ``FEATS``, [5, h, w]."""
    geometry = (_AZ_CD1, _GROUND_CD1) if mode == "CD1" else (_AZ_CD2, _GROUND_CD2)
    features, _ = column(read_volume(path), *geometry)
    return np.stack([features[f] for f in FEATS]).astype(np.float16)
