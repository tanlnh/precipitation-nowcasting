"""Build, compress and read the monthly radar cache."""

import argparse
import json
import os
import shutil
import threading
import time
from collections import OrderedDict
from datetime import datetime
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from . import paths, radar

INPUT_OFFSETS_MIN = (60, 50, 40, 30, 20, 10)  # minutes before the issue time
LABEL_OFFSETS_MIN = range(0, 181, 10)  # minutes after the issue time
LAST_ORIGIN_HOUR, LAST_ORIGIN_MINUTE = 20, 50  # keeps labels from running into the next day
ARRAYS = ("qpe", "col1", "col2")
ZCHUNK = 8  # slots per compressed chunk


# Worker functions must live at module level to be picklable
def _qpe(job):
    i, path = job
    return i, radar.qpe_r640(path)


def _col(job):
    i, path, mode = job
    return i, mode, radar.column_features(path, mode)


def build(day_lo: int, day_hi: int, out, year: int = 2025, month: int = 8, workers=None) -> dict:
    """Build the cache for days ``day_lo`` to ``day_hi`` and write ``build.json``."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    workers = workers or min(24, os.cpu_count() or 1)

    cd1, cd2 = radar.volumes(day_lo, day_hi, year, month)
    slots = pd.DataFrame(
        [dict(slot=s, path=v["path"], generated=v["generated"]) for s, v in sorted(cd1.items())]
    )
    n = len(slots)
    slot_index = {s: i for i, s in enumerate(slots.slot)}
    cd2 = {s: v for s, v in cd2.items() if s in slot_index}

    t0 = time.time()
    # Write straight to disk to avoid holding a whole month in RAM
    Q = np.lib.format.open_memmap(out / "qpe.npy", "w+", np.float16, (n, 640, 640))
    C1 = np.lib.format.open_memmap(out / "col1.npy", "w+", np.float16, (n, 5, 320, 320))
    C1[:] = np.nan
    C2 = np.lib.format.open_memmap(out / "col2.npy", "w+", np.float16, (n, 5, 120, 120))
    C2[:] = np.nan
    with Pool(workers) as pool:
        for i, q in pool.imap_unordered(_qpe, list(enumerate(slots.path)), chunksize=4):
            Q[i] = q
        jobs = [(i, p, "CD1") for i, p in enumerate(slots.path)]
        jobs += [(slot_index[s], v["path"], "CD2") for s, v in cd2.items()]
        for i, mode, arr in pool.imap_unordered(_col, jobs, chunksize=4):
            (C1 if mode == "CD1" else C2)[i] = arr
    Q.flush()
    C1.flush()
    C2.flush()

    slots["has_cd2"] = slots.slot.map(lambda s: s in cd2)
    slots["cd2_generated"] = slots.slot.map(lambda s: cd2[s]["generated"] if s in cd2 else pd.NaT)
    slots.to_csv(out / "slots.csv", index=False)

    origins = _origin_table(slots, slot_index, day_lo, day_hi, year, month)
    origins.to_csv(out / "origins.csv", index=False)

    usable_round = origins.usable & origins.round_hour
    info = dict(
        year=year,
        month=month,
        days=[day_lo, day_hi],
        n_slot_cd1=n,
        n_slot_cd2=len(cd2),
        build_s=round(time.time() - t0, 1),
        usable_round=int(usable_round.sum()),
        usable_10min=int(origins.usable.sum()),
        cd2_ok_round=float(origins[usable_round].cd2_ok.mean()) if usable_round.any() else None,
    )
    (out / "build.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info), flush=True)
    return info


def _origin_table(slots, slot_index, day_lo, day_hi, year, month) -> pd.DataFrame:
    """All issue times at 10-minute steps, with validity flags and slot indices."""
    gen_cd1 = dict(zip(slots.slot, slots.generated))
    gen_cd2 = dict(zip(slots.slot, slots.cd2_generated))
    rows = []
    first = datetime(year, month, day_lo)
    last = datetime(year, month, day_hi, LAST_ORIGIN_HOUR, LAST_ORIGIN_MINUTE)
    for t in pd.date_range(first, last, freq="10min"):
        ins = [t - pd.Timedelta(minutes=m) for m in INPUT_OFFSETS_MIN]
        labs = [t + pd.Timedelta(minutes=m) for m in LABEL_OFFSETS_MIN]
        # Use only volumes already released before time t
        cd1_ok = all(s in slot_index and gen_cd1[s] < t for s in ins)
        cd2_ok = all(s in slot_index and pd.notna(gen_cd2.get(s)) and gen_cd2[s] < t for s in ins)
        labels_ok = all(s in slot_index for s in labs)
        inside = all(
            s.year == year and s.month == month and day_lo <= s.day <= day_hi for s in ins + labs
        )
        rows.append(
            dict(
                origin=t,
                inside=inside,
                round_hour=t.minute == 0,
                cd1_ok=cd1_ok,
                cd2_ok=cd2_ok,
                labels_ok=labels_ok,
                in_idx=json.dumps([slot_index.get(s, -1) for s in ins]),
                lab_idx=json.dumps([slot_index.get(s, -1) for s in labs]),
                era5_hour=t.floor("h"),
                era5_age=(t - t.floor("h")).seconds / 3600,  # hours
            )
        )
    origins = pd.DataFrame(rows)
    origins["usable"] = origins.cd1_ok & origins.labels_ok & origins.inside
    return origins


class ZArray:
    """Read a compressed zarr array like a numpy array.

    Axis 0 accepts an integer, slice, index list or boolean mask; the other axes accept only
    integers and slices. The result is always a copy. Safe to read from multiple threads.
    """

    def __init__(self, path, lru_chunks: int = 4):
        import zarr

        self.z = zarr.open_array(str(path), mode="r")
        check_chunks(Path(path), self.z)
        self.shape, self.dtype = self.z.shape, self.z.dtype
        self.ndim, self.k = len(self.shape), self.z.chunks[0]
        self._lru: OrderedDict = OrderedDict()
        self._max = lru_chunks
        self._lock = threading.Lock()

    def __len__(self) -> int:
        return self.shape[0]

    def _chunk(self, c: int, keep: bool) -> np.ndarray:
        """Decompress chunk ``c``; ``keep`` retains it in the LRU cache."""
        with self._lock:
            hit = self._lru.get(c)
            if hit is not None:
                self._lru.move_to_end(c)
                return hit
        blk = self.z[c * self.k : (c + 1) * self.k]
        blk.setflags(write=False)
        if keep:
            with self._lock:
                self._lru[c] = blk
                while len(self._lru) > self._max:
                    self._lru.popitem(last=False)
        return blk

    def _index(self, key) -> np.ndarray:
        """Convert an axis-0 key to an array of non-negative indices."""
        n = self.shape[0]
        if isinstance(key, slice):
            return np.arange(n, dtype=np.int64)[key]
        if isinstance(key, list) and not key:
            return np.zeros(0, np.int64)
        a = np.asarray(key)
        if a.ndim != 1:
            raise IndexError(f"ZArray chỉ nhận chỉ số 1 chiều trên trục 0 (nhận {a.ndim} chiều)")
        if a.dtype == np.bool_:
            if a.shape != (n,):
                raise IndexError(f"mặt nạ bool dài {a.shape[0]}, cần {n}")
            return np.flatnonzero(a).astype(np.int64)
        if not np.issubdtype(a.dtype, np.integer):
            raise IndexError(f"chỉ số phải là số nguyên (nhận {a.dtype})")
        if a.size == 0:
            return np.zeros(0, np.int64)
        # Check before casting: a large uint64 would wrap to a negative number
        if a.dtype.kind == "u" and int(a.max()) >= n:
            raise IndexError(f"slot ngoài [0, {n})")
        idx = a.astype(np.int64)
        idx = np.where(idx < 0, idx + n, idx)
        if idx.min() < 0 or idx.max() >= n:
            raise IndexError(f"slot ngoài [0, {n})")
        return idx

    def __getitem__(self, key):
        rest = ()
        if isinstance(key, tuple):
            key, rest = key[0], key[1:]
            if len(rest) > self.ndim - 1 or not all(
                isinstance(r, (slice, int, np.integer)) and not isinstance(r, (bool, np.bool_))
                for r in rest
            ):
                raise IndexError("trục sau chỉ nhận số nguyên / slice")
        if isinstance(key, (bool, np.bool_)):
            raise IndexError("không nhận chỉ số bool vô hướng")
        n = self.shape[0]
        if isinstance(key, (int, np.integer)):
            i = int(key) + (n if int(key) < 0 else 0)
            if not 0 <= i < n:
                raise IndexError(f"slot {key} ngoài [0, {n})")
            out = self._chunk(i // self.k, keep=True)[i % self.k]
            # Copy so that cached chunks are never exposed
            return np.array(out[rest] if rest else out)
        idx = self._index(key)
        out = np.empty((idx.size,) + tuple(self.shape[1:]), self.dtype)
        cidx = idx // self.k
        for c in np.unique(cidx):
            m = cidx == c
            out[m] = self._chunk(int(c), keep=False)[idx[m] - int(c) * self.k]
        return np.array(out[(slice(None), *rest)]) if rest else out


def check_chunks(p: Path, z) -> None:
    """Raise if the chunk layout is wrong or chunk files are missing or unexpected."""
    if tuple(z.chunks) != (ZCHUNK, *z.shape[1:]):
        raise RuntimeError(f"{p}: khối {z.chunks}, cần {(ZCHUNK, *z.shape[1:])}")
    want = {".".join([str(i)] + ["0"] * (z.ndim - 1)) for i in range(-(-z.shape[0] // ZCHUNK))}
    have = {f.name for f in p.iterdir()} - {".zarray", ".zattrs"}
    if have != want:
        miss, extra = sorted(want - have), sorted(have - want)
        raise RuntimeError(
            f"{p}: thiếu {len(miss)} khối {miss[:3]}, thừa {len(extra)} tệp {extra[:3]}"
        )


def _du(p: Path) -> int:
    """Directory size in bytes."""
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file())


def _same_bits(z, a, step: int) -> None:
    """Raise if the compressed copy differs from the source."""
    if tuple(z.shape) != tuple(a.shape) or z.dtype != a.dtype:
        raise RuntimeError(f"bản nén {z.shape} {z.dtype} khác nguồn {a.shape} {a.dtype}")
    for i in range(0, len(a), step):
        # Compare as uint16 so that NaN and ±0 must match as well
        got, ref = z[i : i + step], np.asarray(a[i : i + step])
        if not np.array_equal(got.view(np.uint16), ref.view(np.uint16)):
            raise RuntimeError(f"bản nén lệch ở slot {i}")


def _check_meta(d: Path) -> int:
    """Check ``build.json``, ``slots.csv`` and ``origins.csv``; return the number of slots."""
    for f in ("slots.csv", "origins.csv", "build.json"):
        if not (d / f).exists():
            raise RuntimeError(f"{d}: thiếu {f}")
    b = json.loads((d / "build.json").read_text())
    if d.name != f"{b['year']}{b['month']:02d}":
        raise RuntimeError(f"{d}: build.json ghi {b['year']}-{b['month']:02d}")
    n = int(b["n_slot_cd1"])
    p = pd.Period(f"{b['year']}-{b['month']:02d}", freq="M")
    lo, hi = p.start_time, p.end_time
    s = pd.read_csv(d / "slots.csv", parse_dates=["slot", "generated", "cd2_generated"])
    if (
        len(s) != n
        or not (s.slot.diff().dropna() > pd.Timedelta(0)).all()
        or s.slot.min() < lo
        or s.slot.max() > hi
    ):
        raise RuntimeError(
            f"{d}: slots.csv {len(s)} dòng (cần {n}) / không tăng nghiêm ngặt / ngoài tháng"
        )
    o = pd.read_csv(d / "origins.csv", parse_dates=["origin", "era5_hour"])
    if (
        o.origin.min() < lo
        or o.origin.max() > hi
        or not (o.era5_hour == o.origin.dt.floor("h")).all()
    ):
        raise RuntimeError(f"{d}: origins.csv ngoài tháng / era5_hour ≠ ⌊origin⌋")
    if not o.origin.is_unique:
        raise RuntimeError(f"{d}: origin trùng")
    u = o[o.usable.astype(bool)]
    t = u.origin.to_numpy("datetime64[ns]")[:, None]
    slot = s.slot.to_numpy("datetime64[ns]")
    for col, off in (("in_idx", [-m for m in INPUT_OFFSETS_MIN]), ("lab_idx", LABEL_OFFSETS_MIN)):
        idx = np.array([json.loads(x) for x in u[col]], np.int64).reshape(len(u), len(off))
        if idx.size and (idx.min() < 0 or idx.max() >= n):
            raise RuntimeError(f"{d}: {col} ngoài [0, {n})")
        want = t + np.array(off, "timedelta64[m]").astype("timedelta64[ns]")[None]
        # Slot indices must point to the right times
        if idx.size and not (slot[idx] == want).all():
            raise RuntimeError(
                f"{d}: {col} không trỏ đúng thời điểm t{'+' if col == 'lab_idx' else '−'}Δ"
            )
        if col == "in_idx" and idx.size:
            gen = s.generated.to_numpy("datetime64[ns]")[idx]
            if not (gen < t).all():
                raise RuntimeError(f"{d}: volume đầu vào phát hành sau origin")
            c2 = u.cd2_ok.astype(bool).to_numpy()
            g2 = s.cd2_generated.to_numpy("datetime64[ns]")[idx[c2]]
            # Comparisons with NaT are always false, so missing volumes are rejected too
            if c2.any() and not (g2 < t[c2]).all():
                raise RuntimeError(f"{d}: CD2 đầu vào phát hành sau origin / thiếu khi cd2_ok")
    return n


def audit(d, mode: str = "verify", allow_npy: bool = False) -> dict:
    """Check a compressed cache; raise ``RuntimeError`` on failure.

    ``inspect`` checks the structure only, ``create`` decompresses everything and writes
    ``manifest.json``, ``verify`` compares SHA-256 against the manifest. ``allow_npy`` permits
    leftover source ``.npy`` files.
    """
    import hashlib

    import zarr

    if mode not in ("inspect", "create", "verify"):
        raise ValueError(mode)
    d = Path(d)
    n = _check_meta(d)
    want = {"qpe": (n, 640, 640), "col1": (n, 5, 320, 320), "col2": (n, 5, 120, 120)}
    sha = {}
    for name in ARRAYS:
        p = d / f"{name}.zarr"
        if not (p / ".zarray").exists():
            raise RuntimeError(f"{d}: thiếu {name}.zarr/.zarray")
        z = zarr.open_array(str(p), mode="r")
        if z.shape != want[name] or z.dtype != np.float16:
            raise RuntimeError(
                f"{d}/{name}: shape {z.shape} dtype {z.dtype}, cần {want[name]} float16"
            )
        check_chunks(p, z)
        if mode == "create":
            # Trial read to make sure every chunk decompresses
            for i in range(0, n, ZCHUNK * 32):
                if z[i : i + ZCHUNK * 32].shape[0] != min(ZCHUNK * 32, n - i):
                    raise RuntimeError(f"{d}/{name}: đọc thiếu ở slot {i}")
        if mode != "inspect":
            for f in sorted(p.iterdir()):
                sha[f"{name}.zarr/{f.name}"] = hashlib.sha256(f.read_bytes()).hexdigest()
    if mode == "inspect":
        return dict(n_slot=n, mode=mode)
    for f in ("slots.csv", "origins.csv", "build.json"):
        sha[f] = hashlib.sha256((d / f).read_bytes()).hexdigest()
    man = d / "manifest.json"
    if mode == "verify":
        if not man.exists():
            raise RuntimeError(f"{d}: thiếu manifest.json (chạy audit mode='create')")
        npy = [f"{a}.npy" for a in ARRAYS if (d / f"{a}.npy").exists()]
        if npy and not allow_npy:
            raise RuntimeError(f"{d}: còn {npy} — Cache sẽ đọc .npy thay vì bản đã kiểm")
        old = json.loads(man.read_text())["sha256"]
        bad = sorted(k for k in set(old) | set(sha) if old.get(k) != sha.get(k))
        if bad:
            raise RuntimeError(f"{d}: {len(bad)} tệp lệch manifest, ví dụ {bad[:3]}")
    else:
        if man.exists():
            raise RuntimeError(f"{d}: đã có manifest.json (dùng mode='verify')")
        tmp = d / f"manifest.json.part{os.getpid()}"
        tmp.write_text(
            json.dumps(dict(n_slot=n, n_files=len(sha), sha256=sha), indent=0, sort_keys=True)
        )
        tmp.rename(man)
    return dict(n_slot=n, n_files=len(sha), mode=mode)


def compress(d, level: int = 3, remove: bool = True) -> dict:
    """Compress three ``.npy`` arrays to ``.zarr``; delete the source after a bitwise check.

    Can be resumed after an interruption. Do not run two processes on the same directory.
    """
    import zarr
    from numcodecs import Blosc

    d = Path(d)
    info, t0 = {}, time.time()
    step = ZCHUNK * 32
    for name in ARRAYS:
        src, dst = d / f"{name}.npy", d / f"{name}.zarr"
        if not src.exists():
            if not dst.exists():
                raise RuntimeError(f"{d}: thiếu cả {name}.npy và {name}.zarr")
            continue
        a = np.load(src, mmap_mode="r")
        if a.dtype != np.float16:
            raise RuntimeError(f"{src}: dtype {a.dtype}, cần float16")
        if not dst.exists():
            tmp = d / f"{name}.zarr.part{os.getpid()}"
            shutil.rmtree(tmp, ignore_errors=True)
            z = zarr.open_array(
                str(tmp),
                mode="w",
                shape=a.shape,
                dtype=a.dtype,
                chunks=(ZCHUNK, *a.shape[1:]),
                compressor=Blosc(cname="zstd", clevel=level, shuffle=Blosc.BITSHUFFLE),
                fill_value=None,
            )
            for i in range(0, len(a), step):
                z[i : i + step] = a[i : i + step]
            tmp.rename(dst)
        z = zarr.open_array(str(dst), mode="r")
        check_chunks(dst, z)
        _same_bits(z, a, step)
        del a
        info[name] = dict(
            npy_mb=round(src.stat().st_size / 1e6, 1), zarr_mb=round(_du(dst) / 1e6, 1)
        )
    has_man = (d / "manifest.json").exists()
    info["audit"] = audit(d, "verify", allow_npy=True) if has_man else audit(d, "create")
    if remove:
        for name in ARRAYS:
            (d / f"{name}.npy").unlink(missing_ok=True)
    info["seconds"] = round(time.time() - t0, 1)
    tmp = d / f"compress.json.part{os.getpid()}"
    tmp.write_text(json.dumps(info, indent=1, sort_keys=True))
    tmp.rename(d / "compress.json")
    return info


class Cache:
    """Cache of one month; reads ``.npy`` if present, otherwise ``.zarr``."""

    def __init__(self, d):
        d = Path(d)
        self.dir = d
        for name in ARRAYS:
            npy = d / f"{name}.npy"
            setattr(
                self,
                name,
                np.load(npy, mmap_mode="r") if npy.exists() else ZArray(d / f"{name}.zarr"),
            )
        self.origins_all = pd.read_csv(d / "origins.csv", parse_dates=["origin", "era5_hour"])

    def origins(self, round_only: bool = True) -> pd.DataFrame:
        """Valid issue times; whole hours only by default."""
        usable = self.origins_all.loc[self.origins_all["usable"]]
        if round_only:
            usable = usable.loc[usable["round_hour"]]
        return usable.reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--days", type=int, nargs=2, required=True, metavar=("FROM", "TO"))
    ap.add_argument("--tag", required=True, help="tên thư mục con trong results/cache/")
    ap.add_argument("--year", type=int, default=2025)
    ap.add_argument("--month", type=int, default=8)
    ap.add_argument("--workers", type=int, help="số tiến trình (mặc định min(24, số lõi))")
    a = ap.parse_args()
    day_lo, day_hi = a.days
    build(day_lo, day_hi, paths.WORK / "cache" / a.tag, a.year, a.month, a.workers)


if __name__ == "__main__":
    main()
