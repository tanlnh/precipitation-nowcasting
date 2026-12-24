"""Locate Sigmet radar files and build a monthly header index."""

import argparse
import json
import os
import re
from datetime import datetime, timedelta
from functools import lru_cache
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

from . import paths

NRD = paths.RAW / "nrd"
INDEX_DIR = paths.RAW.parent / "interim/nrd_index"
_NAME = re.compile(r"^NHB(\d{2})(\d{2})(\d{2})(\d{6})\.RAW\w+$")


@lru_cache(None)
def month_dirs() -> dict:
    """Map (year, month) → directory; accepts names such as ``08`` and ``… T08``."""
    out = {}
    if not NRD.exists():
        return out
    for ydir in sorted(p for p in NRD.iterdir() if p.is_dir() and p.name.isdigit()):
        for mdir in sorted(p for p in ydir.iterdir() if p.is_dir()):
            m = re.search(r"T(\d{2})$", mdir.name) or re.fullmatch(r"(\d{2})", mdir.name)
            if m:
                out.setdefault((int(ydir.name), int(m.group(1))), mdir)
    return out


def resolve(path: str | os.PathLike) -> Path:
    """Find files on disk by name, regardless of how directories are named."""
    p = paths.PROJ / path
    if p.exists():
        return p
    m = _NAME.match(Path(path).name)
    if m:
        yy, mm, dd = int(m.group(1)), int(m.group(2)), m.group(3)
        mdir = month_dirs().get((2000 + yy, mm))
        if mdir is not None:
            q = mdir / dd / Path(path).name
            if q.exists():
                return q
    raise FileNotFoundError(f"không tìm thấy volume radar {path}")


def month_files(year: int, month: int) -> list[Path]:
    """All radar files of one month."""
    mdir = month_dirs().get((year, month))
    return sorted(mdir.glob("*/NHB*.RAW*")) if mdir is not None else []


def _stamp(t) -> datetime:
    """Convert a Sigmet timestamp to a naive datetime."""
    # Only the lowest 10 bits hold milliseconds
    return datetime(t["year"], t["month"], t["day"]) + timedelta(
        seconds=t["seconds"], milliseconds=t["milliseconds"] & 1023
    )


def _header(p: Path):
    """Read one volume header; return (index row, error)."""
    from pyart.io._sigmetfile import SigmetFile

    try:
        s = SigmetFile(str(p))
        ic = s.ingest_header["ingest_configuration"]
        pc = s.product_hdr["product_configuration"]
        tc = s.ingest_header["task_configuration"]
        pe = s.product_hdr["product_end"]
        row = dict(
            path=str(p.relative_to(paths.PROJ)),
            mode=pc["task_name"].decode().strip(),
            start=_stamp(ic["volume_scan_start_time"]).isoformat(),
            generated=_stamp(pc["generation_time"]).isoformat(),
            sweeps=ic["number_sweeps_completed"],
            size=p.stat().st_size,
            site_height=ic["height_site"],
            tower_height=ic["height_radar"],
            altitude_cm=ic["altitude_radar"],
            ground_height=pe["ground_height"],
            fields=s.data_type_names,
            range_info={
                k: v for k, v in tc["task_range_info"].items() if not k.startswith("spare")
            },
        )
        s.close()
        return row, None
    except Exception as e:
        # Record corrupt files instead of aborting the whole month
        return None, [str(p), type(e).__name__, str(e)]


def build_index(year: int, month: int, workers: int = 24) -> Path:
    """Read every volume header of the month and write ``headers_YYYYMM.json``."""
    files = month_files(year, month)
    out = INDEX_DIR / f"headers_{year}{month:02d}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    with Pool(workers) as pool:
        res = pool.map(_header, files, chunksize=32)
    rows = sorted((r for r, _ in res if r), key=lambda r: (r["start"], r["path"]))
    errors = [e for _, e in res if e]
    out.write_text(json.dumps(dict(rows=rows, errors=errors)))
    print(
        f"{year}-{month:02d}: {len(files)} file, {len(rows)} header, {len(errors)} lỗi", flush=True
    )
    return out


@lru_cache(None)
def headers(year: int, month: int) -> tuple:
    """Index rows of one month."""
    src = INDEX_DIR / f"headers_{year}{month:02d}.json"
    if not src.exists():
        raise SystemExit(f"chưa có chỉ mục {src} — chạy python -m src.fusion.inventory --months …")
    return tuple(json.loads(src.read_text())["rows"])


def summary(year: int, month: int) -> dict:
    """Number of volumes, number of days and scan configuration for each mode."""
    rows = headers(year, month)
    D = pd.DataFrame(list(rows))
    if D.empty:
        return dict(month=f"{year}{month:02d}", n=0)
    D["start"] = pd.to_datetime(D.start, format="ISO8601")
    D["lag_s"] = (pd.to_datetime(D.generated, format="ISO8601") - D.start).dt.total_seconds()
    out: dict = dict(month=f"{year}{month:02d}", n=len(D), days=int(D.start.dt.day.nunique()))
    for mode, x in D.groupby("mode"):
        rng = x.range_info.map(lambda r: (r["last_bin_range"], r["step_output_bins"]))
        out[str(mode)] = dict(
            n=len(x),
            sweeps=x.sweeps.value_counts().to_dict(),
            range=rng.value_counts().to_dict(),
            lag_s_median=float(x.lag_s.median()),
        )
    return out


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--months", nargs="*", default=[], help="YYYYMM-YYYYMM (lặp được)")
    ap.add_argument("--workers", type=int, default=24)
    a = ap.parse_args()
    for spec in a.months:
        lo, hi = spec.split("-") if "-" in spec else (spec, spec)
        for p in pd.period_range(f"{lo[:4]}-{lo[4:]}", f"{hi[:4]}-{hi[4:]}", freq="M"):
            build_index(p.year, p.month, a.workers)


if __name__ == "__main__":
    main()
