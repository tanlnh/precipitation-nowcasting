"""Shared geometry: R640 radar grid, B20 bottleneck grid, G24 ERA5 grid and evaluation domain."""

from functools import lru_cache

import numpy as np

RADAR_LAT, RADAR_LON = 10.659610088914633, 106.72833329066634
CRS_AEQD = f"+proj=aeqd +lat_0={RADAR_LAT} +lon_0={RADAR_LON} +datum=WGS84 +units=m +no_defs"
RANGE_KM = 299.4  # CD1 range

# R640: 640 × 640 cells of 1 km, centred on the radar, row 0 to the north
N = 640
DX = 1.0  # km
POOL = 32  # R640 cells along one side of a B20 cell
N_B20 = N // POOL

# G24: 24 × 24 cells of 0.25°, cell-centre coordinates
G24_LAT = np.round(13.5 - 0.25 * np.arange(24), 4)
G24_LON = np.round(103.75 + 0.25 * np.arange(24), 4)

REGION_RADIUS_KM = 200.0
EXCLUDED_AZIMUTH = (188.0, 243.0)  # azimuths blocked at low elevation

COL_N = 320  # cells per side of the 2 km grid
CD2_CROP = slice(100, 220)  # part of the 2 km grid within CD2 range (120 km)


def _centered_axis_km(n: int, step_km: float) -> np.ndarray:
    """Cell-centre coordinates (km), origin at the radar."""
    return (np.arange(n) - (n - 1) / 2) * step_km


def build() -> tuple[dict, dict]:
    """Build the R640 grid and the G24 → B20 projection matrix."""
    from pyproj import CRS, Transformer

    axis = _centered_axis_km(N, DX)
    xx, yy = np.meshgrid(axis, axis[::-1])
    to_lonlat = Transformer.from_crs(CRS(CRS_AEQD), CRS("EPSG:4326"), always_xy=True)
    lon, lat = to_lonlat.transform(xx * 1000, yy * 1000)

    dist = np.hypot(xx, yy)
    in_range = dist <= RANGE_KM

    # Beam-centre height at 0.5° (km), 4/3 Earth radius model
    earth_eff = 4 / 3 * 6371.0
    elev = np.deg2rad(0.5)
    beam = np.sqrt(dist**2 + earth_eff**2 + 2 * dist * earth_eff * np.sin(elev)) - earth_eff + 0.0

    # G24 cell containing each R640 cell centre, −1 if outside
    row = np.floor((G24_LAT[0] + 0.125 - lat) / 0.25).astype(int)
    col = np.floor((lon - (G24_LON[0] - 0.125)) / 0.25).astype(int)
    inside = (row >= 0) & (row < 24) & (col >= 0) & (col < 24)
    g24_row = np.where(inside, row, -1)
    g24_col = np.where(inside, col, -1)

    grid = dict(
        x_km=axis,
        y_km=axis[::-1],
        lat=lat.astype(np.float32),
        lon=lon.astype(np.float32),
        dist_km=dist.astype(np.float32),
        beam_h05_km=beam.astype(np.float32),
        in_range=in_range,
        g24_row=g24_row.astype(np.int8),
        g24_col=g24_col.astype(np.int8),
        crs=CRS_AEQD,
    )

    # M[B20 cell, G24 cell]: area weights, each row sums to 1
    M = np.zeros((N_B20 * N_B20, 576))
    cover_b20 = np.zeros((N_B20, N_B20))
    cover_radar = np.zeros((N_B20, N_B20))
    for i in range(N_B20):
        for j in range(N_B20):
            block = (slice(i * POOL, (i + 1) * POOL), slice(j * POOL, (j + 1) * POOL))
            ok = inside[block]
            cover_b20[i, j] = ok.mean()
            cover_radar[i, j] = in_range[block].mean()
            if ok.any():
                g24_index = (g24_row[block][ok] * 24 + g24_col[block][ok]).ravel()
                M[i * N_B20 + j] = np.bincount(g24_index, minlength=576) / ok.sum()
    projection = dict(M=M.astype(np.float32), cover_b20=cover_b20, cover_radar_b20=cover_radar)
    return grid, projection


@lru_cache(None)
def _built() -> tuple[dict, dict]:
    return build()


def grid() -> dict:
    """R640 grid, built only once."""
    return _built()[0]


def b20() -> dict:
    """Projection matrix M [400, 576] and the coverage of each B20 cell."""
    return _built()[1]


@lru_cache(None)
def region_mask() -> np.ndarray:
    """Evaluation domain: 200 km radius, excluding azimuths 188–243°."""
    dist = grid()["dist_km"]
    axis = np.arange(N) - 319.5
    xx, yy = np.meshgrid(axis, axis[::-1])
    azimuth = np.rad2deg(np.arctan2(xx, yy)) % 360
    lo, hi = EXCLUDED_AZIMUTH
    return (dist <= REGION_RADIUS_KM) & ~((azimuth >= lo) & (azimuth <= hi))


def main() -> None:
    region = region_mask()
    share = region.sum() / (np.pi * REGION_RADIUS_KM**2)
    print(
        f"R640: {N} × {N} ô {DX:g} km; miền đánh giá "
        f"{int(region.sum()):,} ô ({share:.1%} đĩa 200 km)"
    )
    print(
        f"M: {b20()['M'].shape}, tổng mỗi hàng "
        f"{b20()['M'].sum(1).min():.4f}–{b20()['M'].sum(1).max():.4f}"
    )


if __name__ == "__main__":
    main()
