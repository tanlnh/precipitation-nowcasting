"""Multi-month training and scoring of the radar model.

Subcommands: era5, clim, hmean, extrap, fit, eval.
"""

import argparse
import concurrent.futures as cf
import json
import math
import multiprocessing as mp
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import contract, paths
from . import evaluate as E
from . import model as FM
from . import train as T
from .cache import Cache

WORK = paths.WORK
CACHE = WORK / "cache"
ERA5_DIR = WORK / "era5"
RUNS = WORK / "runs"
EVAL = WORK / "eval"
CLIM = WORK / "climatology_trainw.npz"
HMEAN = WORK / "hmean24_trainw.npy"
EXTRAP_DIR = WORK / "extrap"

ROLES = dict(
    TRAIN_W=["202405", "202406", "202407", "202408"],
    TRAIN_D=["202401", "202402", "202403", "202404"],
    VAL=["202409"],
    TEST=["202410", "202411"],
    TEST_DRY=["202412", "202501", "202502", "202503"],
)
# 03/2024 is reserved for dry-season validation
TRAIN20 = ["202401", "202402", "202404", "202405", "202406", "202407", "202408"]

VARIANTS = {
    "N-col": dict(base="R6-col", train=ROLES["TRAIN_W"]),
    "N-low": dict(base="R6-low", train=ROLES["TRAIN_W"]),
    # Main model
    "N-col-long": dict(base="R6-col", train=ROLES["TRAIN_W"], steps=14400),
    "N-col+dry-long": dict(base="R6-col", train=ROLES["TRAIN_W"] + ROLES["TRAIN_D"], steps=14400),
    "N-col+dry": dict(base="R6-col", train=ROLES["TRAIN_W"] + ROLES["TRAIN_D"]),
    "N-col+H": dict(base="R6-col+H", train=ROLES["TRAIN_W"], needs_era5=True),
    # Seven-month group, using the fusion20 channel layout
    **{
        f"F-col{suffix}": dict(
            base="R6-col+H", train=TRAIN20, steps=21600, f20=mask, needs_era5=True
        )
        for suffix, mask in (
            ("", "none"),
            ("+D", "D"),
            ("+D+C", "D+C"),
            ("+H3", "H3"),
            ("+H3L", "H3L"),
        )
    },
    "N-col+Hmean": dict(base="R6-col+Hmean", train=ROLES["TRAIN_W"], needs_era5=True),
}
STEPS = 7200  # default number of steps
LABEL_SCALE_MM = (0.950844, 0.95592403, 0.96150213)  # MSE scale for each hour
GROUP_DAYS = 4  # days loaded into RAM at a time
READ_THREADS = 6
CHUNK = 4  # issue times scored together, limited by RAM


def era5_fields(months: list[str]) -> None:
    """Generate field H for each month, skipping months already done."""
    from . import era5

    ERA5_DIR.mkdir(parents=True, exist_ok=True)
    for ym in months:
        out = ERA5_DIR / f"fields_{ym}.npz"
        if out.exists():
            continue
        t0 = time.time()
        res, *_ = era5.fields([ym], out)
        print(
            f"ERA5 {ym}: {len(res['hours'])} giờ, H TB {res['H'].mean():.4f}, "
            f"{time.time() - t0:.0f}s"
        )


def era5_lookup(hours_dt, months=None, required: bool = True) -> np.ndarray:
    """Field H by hour; ``required=False`` fills missing values with 0."""
    hrs = pd.to_datetime(pd.Series(hours_dt))
    months = months or sorted(set(hrs.dt.strftime("%Y%m")))
    table = {}
    for ym in months:
        f = ERA5_DIR / f"fields_{ym}.npz"
        if not f.exists():
            if required:
                raise FileNotFoundError(f)
            continue
        z = np.load(f)
        for h, H in zip(z["hours"], z["H"]):
            table[int(h)] = H
    keys = hrs.values.astype("datetime64[s]").astype(np.int64)
    zero = np.zeros((24, 24), np.float32)
    return np.stack([table.get(int(k), zero if not required else None) for k in keys]).astype(
        np.float32
    )


def fast_climatology(C: Cache) -> dict:
    """Equivalent to ``evaluate.climatology``, but reads each slot only once."""
    origins = C.origins(round_only=False)
    region = contract.region_mask()
    sums = {k: np.zeros((3, 24, 20, 20)) for k in ("amount", "p1", "p5")}
    count = np.zeros((3, 24, 20, 20))
    lab = np.array([json.loads(x) for x in origins.lab_idx])
    assert (np.diff(lab, axis=1) == 1).all(), "slot nhãn phải liên tiếp"
    first = lab[:, 0]
    need_lo, need_hi = int(first.min()), int(first.max()) + 18
    segs: dict[int, tuple] = {}  # j → trapezoid segment between slots j and j + 1
    prev = None

    def block_sum(x):
        return x.reshape(20, 32, 20, 32).sum((1, 3))

    order = np.argsort(first)
    by_first: dict[int, list[int]] = {}
    for i in order:
        by_first.setdefault(int(first[i]), []).append(int(i))
    hours0 = origins.origin.dt.hour.values
    for j in range(need_lo, need_hi + 1):
        q = C.qpe[j].astype(np.float32)
        ok = np.isfinite(q)
        z = np.where(ok, q, np.float32(0))
        if prev is not None:
            pz, pok = prev
            segs[j - 1] = (np.float32(0.5) * (pz + z) * np.float32(10 / 60), pok & ok)
        prev = (z, ok)
        # The label starting at slot s0 now has all 18 segments
        s0 = j - 18
        for i in by_first.get(s0, []):
            for k in range(3):
                amt = np.zeros((640, 640), np.float32)
                sup = np.ones((640, 640), bool)
                for t in range(6 * k, 6 * k + 6):
                    seg, sok = segs[s0 + t]
                    amt += np.where(sok, seg, np.float32(0))
                    sup &= sok
                m = sup & region
                h = (hours0[i] + k) % 24
                a = np.where(m, amt, 0)
                count[k, h] += block_sum(m.astype(np.float64))
                sums["amount"][k, h] += block_sum(a.astype(np.float64))
                sums["p1"][k, h] += block_sum(((a >= 1) & m).astype(np.float64))
                sums["p5"][k, h] += block_sum(((a >= 5) & m).astype(np.float64))
        segs.pop(j - 19, None)
    out: dict[str, np.ndarray] = {
        k: (v / np.maximum(count, 1)).astype(np.float32) for k, v in sums.items()
    }
    out["count"] = count
    return out


def hmean_trainw() -> None:
    """Mean of field H by UTC hour over the ``TRAIN_W`` months."""
    H, hours = [], []
    for ym in ROLES["TRAIN_W"]:
        z = np.load(ERA5_DIR / f"fields_{ym}.npz")
        H.append(z["H"])
        hours.append(z["hours"])
    H = np.concatenate(H)
    hod = (np.concatenate(hours) // 3600) % 24
    np.save(HMEAN, np.stack([H[hod == h].mean(0) for h in range(24)]).astype(np.float32))
    print("saved", HMEAN)


def climatology_trainw() -> None:
    """Climatology and mean of field H over the ``TRAIN_W`` months."""
    acc, count = None, None
    for ym in ROLES["TRAIN_W"]:
        c = fast_climatology(Cache(CACHE / ym))
        n = c["count"]
        part = {k: c[k].astype(np.float64) * n for k in ("amount", "p1", "p5")}
        if acc is None:
            acc, count = part, n.copy()
        else:
            acc = {k: acc[k] + part[k] for k in acc}
            count = count + n
        print("clim", ym, flush=True)
    assert acc is not None and count is not None
    out = {k: (v / np.maximum(count, 1)).astype(np.float32) for k, v in acc.items()}
    out["count"] = count
    np.savez(CLIM, **out)
    if not all((ERA5_DIR / f"fields_{ym}.npz").exists() for ym in ROLES["TRAIN_W"]):
        print("saved", CLIM, "(chưa có trường ERA5 TRAIN_W ⇒ bỏ qua Hmean)")
        return

    H, hours = [], []
    for ym in ROLES["TRAIN_W"]:
        z = np.load(ERA5_DIR / f"fields_{ym}.npz")
        H.append(z["H"])
        hours.append(z["hours"])
    H = np.concatenate(H)
    hod = (np.concatenate(hours) // 3600) % 24
    np.save(HMEAN, np.stack([H[hod == h].mean(0) for h in range(24)]).astype(np.float32))
    print("saved", CLIM, HMEAN)


class Group(T.Pack):
    """Data for a group of days, with the same interface as ``train.Pack``."""

    def __init__(self, **arrays):
        # Arrays already exist, so Pack.__init__ is not called
        self.__dict__.update(arrays)
        self.n = len(self.in_idx)


class MonthOrigins:
    """Issue times of one month with their ERA5 fields."""

    def __init__(self, ym: str, use_era5: bool, hmean24: np.ndarray | None, days=None, f20=False):
        self.ym = ym
        self.C = Cache(CACHE / ym)
        org = self.C.origins(round_only=False)
        if days is not None:
            lo, hi = days
            org = org[org.origin.dt.day.between(lo, hi)].reset_index(drop=True)
        X20 = None
        if f20:
            from . import era5feat

            # Drop issue times without ERA5 fields
            X20, ok = era5feat.inputs20(org.origin)
            org, X20 = org.loc[ok].reset_index(drop=True), X20[ok]
        self.in_idx = np.array([json.loads(x) for x in org.in_idx], np.int64)
        self.lab_idx = np.array([json.loads(x) for x in org.lab_idx], np.int64)
        self.cd2_ok = org.cd2_ok.values.astype(bool)
        self.day = org.origin.dt.day.values
        self.age = org.era5_age.values.astype(np.float32)
        n = len(org)
        if X20 is not None:
            self.h3 = X20.astype(np.float16)
        else:
            self.h3 = (
                era5_lookup(org.era5_hour.values) if use_era5 else np.zeros((n, 24, 24), np.float32)
            )
        hod = org.era5_hour.dt.hour.values
        self.hmean = hmean24[hod] if hmean24 is not None else np.zeros((n, 24, 24), np.float32)

    def days(self) -> list[int]:
        """Days with valid issue times."""
        return sorted(set(self.day.tolist()))

    def plan(self, days):
        """Issue times, slots to read and the index map for ``days``."""
        ids = np.flatnonzero(np.isin(self.day, days))
        need = np.unique(np.r_[self.in_idx[ids].ravel(), self.lab_idx[ids].ravel()])
        remap = np.full(int(need.max()) + 1, -1, np.int64)
        remap[need] = np.arange(len(need))
        return ids, need, remap


class GpuGroup:
    """A group of days preloaded on the GPU."""

    def __init__(self, G: Group, dev, base: str):
        def up(x):
            return torch.from_numpy(np.ascontiguousarray(x)).to(dev)

        self.dev = dev
        self.qpe1, self.col1, self.col2 = up(G.qpe1), up(G.col1), up(G.col2)
        self.in_idx, self.lab_idx = up(G.in_idx), up(G.lab_idx)
        self.cd2_ok = up(G.cd2_ok)
        src = G.hmean if FM.ARMS[base]["era5"] == "hmean" else G.h3
        self.g = up(src.astype(np.float32))
        self.age = up(G.age.astype(np.float32))

    def batch(self, ids):
        """Same result as ``train.Pack.batch``."""
        i = torch.from_numpy(np.asarray(ids)).to(self.dev)
        ii, ll = self.in_idx[i], self.lab_idx[i]
        qpe, lab = self.qpe1[ii].float(), self.qpe1[ll].float()
        col1, col2_crop = self.col1[ii].float(), self.col2[ii].float()
        x = FM.model_inputs(qpe, col1, col2_crop, self.cd2_ok[i], self.g[i], self.age[i])
        return (*x, lab)


def load_group(months: list[MonthOrigins], units) -> Group:
    """Load several (month, day) pairs into one ``Group``."""
    by_month: dict[int, list[int]] = {}
    for mi, d in units:
        by_month.setdefault(mi, []).append(d)
    plans = [(months[mi], *months[mi].plan(days)) for mi, days in by_month.items()]
    n_slot = sum(len(need) for _, _, need, _ in plans)
    m0 = plans[0][0].C
    arr = {
        "qpe1": np.empty((n_slot,) + m0.qpe.shape[1:], m0.qpe.dtype),
        "col1": np.empty((n_slot,) + m0.col1.shape[1:], m0.col1.dtype),
        "col2": np.empty((n_slot,) + m0.col2.shape[1:], m0.col2.dtype),
    }
    per_origin = {k: [] for k in ("in_idx", "lab_idx", "cd2_ok", "h3", "hmean", "age")}
    offset = 0
    for m, ids, need, remap in plans:
        sl = slice(offset, offset + len(need))

        def read(a, m=m, need=need, sl=sl):
            blk = need[a : a + 32]
            dst = slice(sl.start + a, sl.start + a + len(blk))
            arr["qpe1"][dst] = m.C.qpe[blk]
            arr["col1"][dst] = m.C.col1[blk]
            arr["col2"][dst] = m.C.col2[blk]

        with cf.ThreadPoolExecutor(READ_THREADS) as ex:
            list(ex.map(read, range(0, len(need), 32)))
        per_origin["in_idx"].append(remap[m.in_idx[ids]] + offset)
        per_origin["lab_idx"].append(remap[m.lab_idx[ids]] + offset)
        for k in ("cd2_ok", "h3", "hmean", "age"):
            per_origin[k].append(getattr(m, k)[ids])
        offset += len(need)
    arr.update({k: np.concatenate(v) for k, v in per_origin.items()})
    return Group(**arr)


def fit(
    arm: str,
    seed: int,
    out=RUNS,
    steps: int = STEPS,
    batch: int = 8,
    group_days: int = GROUP_DAYS,
    max_steps=None,
):
    """Train one variant with one seed; write the checkpoint and ``done.json``."""
    spec = VARIANTS[arm]
    base = spec["base"]
    # A variant-specific step count takes precedence
    if steps == STEPS and spec.get("steps"):
        steps = spec["steps"]
    lr0 = spec.get("lr", T.LR)
    host = os.uname().nodename
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = dev.type == "cuda"
    era5_mode = FM.ARMS[base]["era5"]
    hmean24 = np.load(HMEAN) if era5_mode == "hmean" else None
    months = [
        MonthOrigins(
            ym,
            era5_mode == "h3" and not spec.get("f20"),
            hmean24,
            spec.get("days"),
            f20=bool(spec.get("f20")),
        )
        for ym in spec["train"]
    ]
    units = [(mi, d) for mi, m in enumerate(months) for d in m.days()]
    n_origin = sum(len(m.day) for m in months)

    proj = contract.b20()
    region = torch.from_numpy(contract.region_mask()).to(dev)[None, None]
    scale = torch.as_tensor(
        LABEL_SCALE_MM,
        dtype=torch.float32,
        device=dev,
    )
    torch.manual_seed(seed)
    np.random.seed(seed)
    if spec.get("f20"):
        from .fusion20 import Fusion20

        model = Fusion20(proj["M"], proj["cover_b20"], spec["f20"]).to(dev)
    else:
        model = FM.Fusion16(proj["M"], proj["cover_b20"], base).to(dev)
    if spec.get("init"):
        model.load_state_dict(
            torch.load(spec["init"], map_location=dev, weights_only=False)["model"]
        )
    opt = torch.optim.AdamW(model.parameters(), lr=lr0, weight_decay=T.WEIGHT_DECAY)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    out_dir = Path(out) / f"{arm}_s{seed}"
    if (out_dir / "done.json").exists():
        raise SystemExit(f"{out_dir} đã huấn luyện xong — không ghi đè")
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    def log(msg):
        print(f"{time.strftime('%H:%M:%S')} [{host}] [{arm} s{seed}] {msg}", flush=True)

    log(f"{len(months)} tháng, {len(units)} ngày, {n_origin} origin, {steps} step, lr {lr0}")

    def group_stream():
        ep = 0
        while True:
            ep += 1
            order = rng.permutation(len(units))
            for j in range(0, len(order), group_days):
                yield ep, [units[k] for k in order[j : j + group_days]]

    stream = group_stream()
    # Preload the next group of days in a separate thread
    loader = cf.ThreadPoolExecutor(1)
    ep, units_next = next(stream)
    fut_group = loader.submit(load_group, months, units_next)
    step, t0, acc, hist = 0, time.time(), [], []
    total = steps
    while step < total and (not max_steps or step < max_steps):
        G = fut_group.result()
        cur_ep = ep
        ep, units_next = next(stream)
        fut_group = loader.submit(load_group, months, units_next)
        order = rng.permutation(G.n)
        chunks = [np.sort(order[j : j + batch]) for j in range(0, G.n, batch)]
        chunks = [c for c in chunks if len(c) >= 2]
        model.train()
        GG = GpuGroup(G, dev, base)
        del G
        for ids in chunks:
            for grp in opt.param_groups:
                grp["lr"] = lr0 * 0.5 * (1 + math.cos(math.pi * min(step, total) / total))
            low, c1, c2, g, age, lab = GG.batch(ids)
            A, S = FM.labels(lab)
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                o = model(low, c1, c2, g, age)
            loss, parts = FM.loss_fn(o, A, S, region, scale)
            assert torch.isfinite(loss), "loss không hữu hạn"
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            step += 1
            acc.append([float(loss)] + parts["mse"] + parts["bce1"] + parts["bce5"])
            if step % 400 == 0 or step == total:
                m = np.mean(acc, 0).tolist()
                hist.append(
                    dict(
                        step=step,
                        epoch=cur_ep,
                        loss=m[0],
                        mse=m[1:4],
                        bce1=m[4:7],
                        bce5=m[7:10],
                        sec=time.time() - t0,
                    )
                )
                log(
                    f"step {step}/{total} ep {cur_ep} loss {m[0]:.4f} bce1 "
                    f"{np.round(m[4:7], 3).tolist()} {time.time() - t0:.0f}s"
                )
                acc = []
            if step % 1200 == 0 or step == total:
                torch.save(
                    dict(
                        model=model.state_dict(),
                        step=step,
                        arm=base,
                        arm18=arm,
                        seed=seed,
                        hist=hist,
                    ),
                    out_dir / "last.pt",
                )
            if step >= total or (max_steps and step >= max_steps):
                break
        del GG
    loader.shutdown(cancel_futures=True)
    torch.save(
        dict(model=model.state_dict(), step=step, arm=base, arm18=arm, seed=seed, hist=hist),
        out_dir / "last.pt",
    )
    # On early stop, done.json is not written so that scoring skips this model
    if step < total:
        log(f"DỪNG ở step {step}/{total} (không ghi done.json)")
        return
    summary = dict(
        arm=arm,
        base=base,
        seed=seed,
        steps=step,
        complete=True,
        train_months=spec["train"],
        n_origin=n_origin,
        lr=lr0,
        hist=hist,
        train_seconds=time.time() - t0,
        host=host,
    )
    (out_dir / "done.json").write_text(json.dumps(summary, indent=1))
    log(f"XONG {time.time() - t0:.0f}s")


def _complete(run_dir: Path) -> bool:
    """True if the training run completed all its steps."""
    f = run_dir / "done.json"
    if not f.exists():
        return False
    d = json.loads(f.read_text())
    arm = run_dir.name.rsplit("_s", 1)[0]
    return bool(d.get("complete")) and d.get("steps") == VARIANTS.get(arm, {}).get("steps", STEPS)


def model_groups(which: list[str], with_era5: bool = False, seeds=None) -> dict:
    """Ensembles ready for scoring, keyed by variant name."""
    groups = {}
    for arm in VARIANTS:
        if VARIANTS[arm].get("needs_era5") and not with_era5:
            continue
        if arm in which or "N" in which:
            ck = sorted(
                str(p / "last.pt")
                for p in RUNS.glob(f"{arm}_s*")
                if _complete(p) and (seeds is None or int(p.name.rsplit("_s", 1)[1]) in seeds)
            )
            if ck and (seeds is None or len(ck) == len(seeds)):
                groups[arm] = dict(base=VARIANTS[arm]["base"], ckpts=ck, hmean=str(HMEAN))
                if VARIANTS[arm].get("f20"):
                    groups[arm]["f20"] = VARIANTS[arm]["f20"]
    return groups


def _cheap_baselines(C, Ov, clim, h3, use_era5=True):
    """Reference forecasts that need no motion estimate."""
    G = contract.grid()
    g24_row, g24_col = G["g24_row"].astype(int), G["g24_col"].astype(int)
    n = len(Ov)
    names = ("dry", "persistence", "climatology") + (("era5_H3",) if use_era5 else ())
    P = {k: np.zeros((n, 3, 640, 640), np.float16) for k in names}
    inside = g24_row >= 0
    for i, (origin, in_idx) in enumerate(zip(Ov["origin"], Ov["in_idx"])):
        last = C.qpe[json.loads(in_idx)[-1]].astype(np.float32)
        P["persistence"][i] = np.where(np.isfinite(last), last, 0)[None]
        for k in range(3):
            P["climatology"][i, k] = E.b20_to_r640(clim["amount"][k, (origin.hour + k) % 24])
        if use_era5:
            era5 = np.zeros((640, 640), np.float32)
            era5[inside] = h3[i][g24_row[inside], g24_col[inside]]
            P["era5_H3"][i] = era5[None]
    return P


def extrap_path(ym: str, day: int) -> Path:
    """Extrapolation forecast file of one day."""
    return EXTRAP_DIR / ym / f"day{day:02d}.npy"


def _extrap_day(job):
    """Extrapolation forecasts for the whole hours of one day."""
    ym, day = job
    out = extrap_path(ym, day)
    if out.exists():
        return day
    C = Cache(CACHE / ym)
    Ov = C.origins()
    Ov = Ov.loc[Ov.origin.dt.day == day].reset_index(drop=True)
    if not len(Ov):
        return day
    clim = dict(np.load(CLIM))
    P, motion = E.baselines(C, Ov, clim, np.zeros((len(Ov), 24, 24), np.float32))
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(str(out) + ".part.npy", P["extrapolation"])
    Path(str(out) + ".part.npy").rename(out)
    motion.to_csv(out.with_suffix(".motion.csv"), index=False)
    return day


def extrap_month(ym: str, workers: int = 8) -> None:
    """Extrapolation forecasts for a whole month, parallel over days."""
    days = sorted(Cache(CACHE / ym).origins().origin.dt.day.unique().tolist())
    ctx = mp.get_context("spawn")
    t0 = time.time()
    with ctx.Pool(workers) as pool:
        for d in pool.imap_unordered(_extrap_day, [(ym, d) for d in days]):
            print(f"  extrap {ym} ngày {d}: {time.time() - t0:.0f}s", flush=True)


def score_many(models: dict, A, S, Ov, clim) -> list[dict]:
    """Same result as ``evaluate.score_rows``; observation terms computed once for all models."""
    from scipy.ndimage import uniform_filter

    region = contract.region_mask()
    dist = contract.grid()["dist_km"]
    out = {name: [] for name in models}
    for i in range(len(A)):
        origin = Ov.origin[i]
        for k in range(3):
            v = S[i, k] & region
            if not v.any():
                continue
            a = A[i, k][v]
            h = (origin.hour + k) % 24
            clim1 = E.b20_to_r640(clim["p1"][k, h])[v]
            clim5 = E.b20_to_r640(clim["p5"][k, h])[v]
            y1, y5 = (a >= 1).astype(np.float32), (a >= 5).astype(np.float32)
            bs1_ref = float(((clim1 - y1) ** 2).sum())
            bs5_ref = float(((clim5 - y5) ** 2).sum())
            obs_field = np.where(v, A[i, k], 0)
            vf = v.astype(np.float64)
            fss_obs = {}
            for w in E.FSS_WINDOWS:
                frac_valid = uniform_filter(vf, w, mode="constant")
                ok = frac_valid >= 0.5
                for thr in E.FSS_THRESHOLDS:
                    bo = ((obs_field >= thr) & v).astype(np.float64)
                    po = uniform_filter(bo, w, mode="constant")[ok] / frac_valid[ok]
                    fss_obs[(thr, w)] = (frac_valid, ok, po)
            dv = dist[v]
            bands = [((dv >= lo) & (dv < hi)) for lo, hi in E.BANDS]
            for name, (amt, p1, p5, full) in models.items():
                f = amt[i, k].astype(np.float32)[v]
                d = f - a
                q1 = (
                    p1[i, k].astype(np.float32)[v]
                    if p1 is not None
                    else (f >= 1).astype(np.float32)
                )
                q5 = (
                    p5[i, k].astype(np.float32)[v]
                    if p5 is not None
                    else (f >= 5).astype(np.float32)
                )
                r = dict(
                    model=name,
                    origin=str(origin),
                    day=origin.day,
                    hour=origin.hour,
                    lead=k + 1,
                    n=int(v.sum()),
                    sse=float((d * d).sum()),
                    sae=float(np.abs(d).sum()),
                    sb=float(d.sum()),
                    bs1=float(((q1 - y1) ** 2).sum()),
                    bs1_ref=bs1_ref,
                    bs5=float(((q5 - y5) ** 2).sum()),
                    bs5_ref=bs5_ref,
                    ev1=int(y1.sum()),
                    ev5=int(y5.sum()),
                )
                for t in E.CSI_THRESHOLDS:
                    r[f"h{t}"] = int(((f >= t) & (a >= t)).sum())
                    r[f"u{t}"] = int(((f >= t) | (a >= t)).sum())
                if full:
                    fcst_field = np.where(v, amt[i, k].astype(np.float32), 0)
                    for thr in E.FSS_THRESHOLDS:
                        bf = ((fcst_field >= thr) & v).astype(np.float64)
                        for w in E.FSS_WINDOWS:
                            frac_valid, ok, po = fss_obs[(thr, w)]
                            pf = uniform_filter(bf, w, mode="constant")[ok] / frac_valid[ok]
                            r[f"fss{thr}_{w}_n"] = float(((pf - po) ** 2).sum())
                            r[f"fss{thr}_{w}_d"] = float((pf**2 + po**2).sum())
                    rel = np.clip((q1 * E.N_REL_BINS).astype(int), 0, E.N_REL_BINS - 1)
                    for b in range(E.N_REL_BINS):
                        r[f"rel_n{b}"] = int((rel == b).sum())
                        r[f"rel_y{b}"] = float(y1[rel == b].sum())
                        r[f"rel_p{b}"] = float(q1[rel == b].sum())
                    for (lo, _), mb in zip(E.BANDS, bands):
                        r[f"sse_{lo}"] = float((d[mb] ** 2).sum())
                        r[f"n_{lo}"] = int(mb.sum())
                        r[f"bs1_{lo}"] = float(((q1[mb] - y1[mb]) ** 2).sum())
                        r[f"bs1ref_{lo}"] = float(((clim1[mb] - y1[mb]) ** 2).sum())
                out[name].append(r)
    return [r for name in models for r in out[name]]


def _eval_days(job):
    """Predict and score one block of days."""
    ym, days, groups, extrap, use_era5, r20 = job
    torch.set_num_threads(2)
    C = Cache(CACHE / ym)
    Ov_all = C.origins()
    Ov_all = Ov_all[Ov_all.origin.dt.day.isin(days)].reset_index(drop=True)
    X20_all = None
    if (r20 or any(g.get("f20") for g in groups.values())) and len(Ov_all):
        from . import era5feat

        # Drop issue times without ERA5 for every model to keep comparisons paired
        X20_all, ok20 = era5feat.inputs20(Ov_all.origin)
        Ov_all, X20_all = Ov_all.loc[ok20].reset_index(drop=True), X20_all[ok20]
    if not len(Ov_all):
        return []
    clim = dict(np.load(CLIM))
    proj = contract.b20()
    nets = {}
    for g in groups.values():
        for ck in g["ckpts"]:
            if g.get("f20"):
                from .fusion20 import Fusion20

                net = Fusion20(proj["M"], proj["cover_b20"], g["f20"]).to(E.DEV)
            else:
                net = FM.Fusion16(proj["M"], proj["cover_b20"], g["base"]).to(E.DEV)
            net.load_state_dict(torch.load(ck, map_location=E.DEV, weights_only=False)["model"])
            nets[ck] = net.eval()
    ex_day, ex_orig = {}, {}
    if extrap:
        for d in days:
            if extrap_path(ym, d).exists():
                ex_day[d] = np.load(extrap_path(ym, d), mmap_mode="r")
                ex_orig[d] = pd.read_csv(
                    extrap_path(ym, d).with_suffix(".motion.csv")
                ).origin.values
    rows = []
    for c0 in range(0, len(Ov_all), CHUNK):
        Ov = Ov_all.iloc[c0 : c0 + CHUNK].reset_index(drop=True)
        A, S = E.labels_for(C, Ov, bs=4)
        h3 = era5_lookup(Ov.era5_hour.values, required=use_era5)
        age = Ov.era5_age.values
        P = _cheap_baselines(C, Ov, clim, h3, use_era5)
        if extrap:
            ex = np.zeros((len(Ov), 3, 640, 640), np.float16)
            for i, o in enumerate(Ov.origin):
                d = o.day
                if d in ex_day:
                    # Match by issue time, not by position in the file
                    hit = np.flatnonzero(pd.to_datetime(ex_orig[d]) == o)
                    assert len(hit) == 1, f"ngoại suy: không khớp đúng một origin {o}"
                    ex[i] = ex_day[d][int(hit[0])]
                else:
                    Pi, _ = E.baselines(C, Ov.iloc[i : i + 1].reset_index(drop=True), clim, h3[[i]])
                    ex[i] = Pi["extrapolation"][0]
            P["extrapolation"] = ex
        todo: dict[str, tuple] = {name: (amt, None, None, True) for name, amt in P.items()}
        hours = Ov.origin.dt.hour.values
        cp1 = E.b20_to_r640(np.stack([clim["p1"][k, (hours + k) % 24] for k in range(3)], 1))
        cp5 = E.b20_to_r640(np.stack([clim["p5"][k, (hours + k) % 24] for k in range(3)], 1))
        todo["climatology_prob"] = (P["climatology"], cp1, cp5, True)
        for name, g in groups.items():
            if FM.ARMS[g["base"]]["era5"] == "hmean":
                hmean = np.load(g["hmean"])[Ov.era5_hour.dt.hour.values]
            else:
                hmean = np.zeros((len(Ov), 24, 24), np.float32)
            acc = None
            for ck in g["ckpts"]:
                src = h3
                if g.get("f20"):
                    assert X20_all is not None
                    src = X20_all[c0 : c0 + CHUNK]
                amt, p1, p5 = E.predict(nets[ck], g["base"], C, Ov, src, hmean, age, bs=2)
                tag = (
                    Path(ck).parent.name.split("_")[-1]
                    if "runs" in ck
                    else Path(ck).stem.split("_")[-1]
                )
                if g.get("members", True):
                    rows += score_many({f"{name}_{tag}": (amt, p1, p5, False)}, A, S, Ov, clim)
                mem = [x.astype(np.float32) for x in (amt, p1, p5)]
                acc = mem if acc is None else [a + b for a, b in zip(acc, mem)]
            assert acc is not None
            ens = [x / len(g["ckpts"]) for x in acc]
            ens_name = f"{name}_ens{len(g['ckpts'])}"
            todo[ens_name] = (ens[0], ens[1], ens[2], True)
            if g.get("sample_dir"):
                f = Path(g["sample_dir"]) / f"{ens_name}_{ym}_{days[0]:02d}_{c0:03d}.npz"
                _save_samples(f, ens, A, S, Ov)
            if g.get("calib"):
                p1c, p5c = apply_calib(json.loads(Path(g["calib"]).read_text()), ens[1], ens[2])
                todo[ens_name + "_iso"] = (ens[0], p1c, p5c, True)
        rows += score_many(todo, A, S, Ov, clim)
        del todo, P, A, S
    return rows


def _save_samples(path: Path, ens, A, S, Ov, per: int = 4000, seed: int = 0) -> None:
    """Randomly sample valid cells to fit the probability calibration maps."""
    o0 = Ov.origin.iloc[0]
    rng = np.random.default_rng(seed + int(o0.day) * 100 + int(o0.hour))
    region = contract.region_mask()
    out = {k: [] for k in ("p1", "p5", "a", "lead", "day", "w")}
    for i in range(len(Ov)):
        for k in range(3):
            idx = np.flatnonzero((S[i, k] & region).ravel())
            if not len(idx):
                continue
            pick = rng.choice(idx, min(per, len(idx)), replace=False)
            out["p1"].append(ens[1][i, k].ravel()[pick].astype(np.float32))
            out["p5"].append(ens[2][i, k].ravel()[pick].astype(np.float32))
            out["a"].append(A[i, k].ravel()[pick].astype(np.float32))
            out["lead"].append(np.full(len(pick), k + 1, np.int8))
            out["day"].append(np.full(len(pick), Ov.origin.dt.day.iloc[i], np.int8))
            out["w"].append(np.full(len(pick), len(idx) / len(pick), np.float32))
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {k: np.concatenate(v) for k, v in out.items()}
    np.savez_compressed(path, **arrays)  # pyright: ignore[reportArgumentType]


def apply_calib(cal: dict, p1: np.ndarray, p5: np.ndarray):
    """Isotonic calibration for each hour, keeping P5 ≤ P1."""
    q1, q5 = np.empty_like(p1), np.empty_like(p5)
    for k in range(3):
        c1, c5 = cal["p1"][str(k + 1)], cal["p5"][str(k + 1)]
        q1[:, k] = np.interp(p1[:, k], c1["x"], c1["y"])
        q5[:, k] = np.interp(p5[:, k], c5["x"], c5["y"])
    return q1, np.minimum(q5, q1)


def eval_month(
    ym: str,
    which: list[str],
    tag: str,
    workers: int = 6,
    extrap: bool = False,
    days_per_job: int = 1,
    use_era5: bool | None = None,
    seeds=None,
    sample: bool = False,
    calib: dict | None = None,
    only=None,
    groups_override: dict | None = None,
    r20: bool = False,
):
    """Score one month; write ``rows.csv``, ``summary.csv`` and ``models.json``."""
    if use_era5 is None:
        use_era5 = (ERA5_DIR / f"fields_{ym}.npz").exists()
    groups = model_groups(which, with_era5=use_era5, seeds=seeds)
    if groups_override is not None:
        groups = {k: dict(v) for k, v in groups_override.items()}
    if only is not None:
        groups = {k: v for k, v in groups.items() if k in only}
    out = EVAL / tag / ym
    out.mkdir(parents=True, exist_ok=True)
    for name, g in groups.items():
        if sample:
            g["sample_dir"] = str(out / "samples")
        if calib and name in calib:
            g["calib"] = str(calib[name])
    days = sorted(Cache(CACHE / ym).origins().origin.dt.day.unique().tolist())
    jobs = [
        (ym, days[i : i + days_per_job], groups, extrap, use_era5, r20)
        for i in range(0, len(days), days_per_job)
    ]
    t0 = time.time()
    rows = []
    ctx = mp.get_context("spawn")
    with ctx.Pool(workers) as pool:
        for r in pool.imap_unordered(_eval_days, jobs):
            rows += r
            print(f"  {ym}: {len(rows)} dòng, {time.time() - t0:.0f}s", flush=True)
    D = pd.DataFrame(rows)
    D.to_csv(out / "rows.csv", index=False)
    Sm = E.summarize(D)
    Sm.to_csv(out / "summary.csv", index=False)
    (out / "models.json").write_text(json.dumps(groups, indent=1))
    print(f"{ym} [{tag}]: {D.origin.nunique()} origin, {time.time() - t0:.0f}s", flush=True)
    return D, Sm


def show(Sm: pd.DataFrame) -> str:
    """Summary table without individual ensemble members."""
    cols = ["model", "lead", "bss1", "bss5", "fss1_21", "mse", "bias", "csi1"]
    keep = ~Sm.model.str.contains(r"_s\d+$")
    return Sm.loc[keep, cols].round(4).to_string(index=False)


def bootstrap(R: pd.DataFrame, pairs, B: int = 5000, block_days: int = 1, seed: int = 20261209):
    """Paired day-block 95% confidence interval; ``lead = 0`` is the three-hour mean."""
    R = R.copy()
    R["origin"] = pd.to_datetime(R.origin)
    d0 = R.origin.min().normalize()
    R["block"] = ((R.origin - d0).dt.days // block_days).astype(int)
    blocks = np.array(sorted(R.block.unique()))
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(blocks), size=(B, len(blocks)))
    cols = ["bs1", "bs1_ref", "fss1_21_n", "fss1_21_d"]

    def sums(m, lead):
        x = R[(R.model == m) & (R.lead == lead)]
        return x.groupby("block")[cols].sum().reindex(blocks).fillna(0.0).to_numpy()

    def score(arr, num, den):
        with np.errstate(divide="ignore", invalid="ignore"):
            return 1 - arr[..., num] / arr[..., den]

    out = []
    for a, b, label in pairs:
        if not ((R.model == a).any() and (R.model == b).any()):
            continue
        ka = R[R.model == a].set_index(["origin", "lead"]).n.sort_index()
        kb = R[R.model == b].set_index(["origin", "lead"]).n.sort_index()
        assert ka.index.equals(kb.index) and (ka.values == kb.values).all(), f"{a} vs {b}: phủ khác"
        per_metric = {}
        for lead in (1, 2, 3):
            sa, sb = sums(a, lead), sums(b, lead)
            ta, tb = sa[draws].sum(1), sb[draws].sum(1)
            for num, den, metric in ((0, 1, "bss1"), (2, 3, "fss1_21")):
                point = score(sa.sum(0), num, den) - score(sb.sum(0), num, den)
                d = score(ta, num, den) - score(tb, num, den)
                per_metric.setdefault(metric, []).append((point, d))
                out.append(_ci(lead, metric, label, a, b, point, d, len(blocks), block_days))
        for metric, items in per_metric.items():
            point = float(np.mean([p for p, _ in items]))
            d = np.mean([dd for _, dd in items], 0)
            out.append(_ci(0, metric, label, a, b, point, d, len(blocks), block_days))
    return pd.DataFrame(out)


def _ci(lead, metric, label, a, b, point, d, n_blocks, block_days) -> dict:
    """One result row from the bootstrap resamples."""
    d = d[np.isfinite(d)]
    return dict(
        lead=lead,
        metric=metric,
        pair=label,
        a=a,
        b=b,
        delta=float(point),
        lo=float(np.quantile(d, 0.025)),
        hi=float(np.quantile(d, 0.975)),
        p_le0=float((d <= 0).mean()),
        n_draws=len(d),
        blocks=n_blocks,
        block_days=block_days,
    )


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("era5")
    p.add_argument("--months", nargs="+", required=True)
    sub.add_parser("clim")
    sub.add_parser("hmean")
    x = sub.add_parser("extrap", help="tính trước dự báo ngoại suy (chỉ đầu vào)")
    x.add_argument("--months", nargs="+", required=True)
    x.add_argument("--workers", type=int, default=8)
    f = sub.add_parser("fit")
    f.add_argument("--arm", choices=list(VARIANTS), required=True)
    f.add_argument("--seed", type=int, required=True)
    f.add_argument("--steps", type=int, default=STEPS)
    f.add_argument("--out", default=str(RUNS))
    f.add_argument("--group-days", type=int, default=GROUP_DAYS)
    f.add_argument("--max-steps", type=int)
    e = sub.add_parser("eval")
    e.add_argument("--month", required=True)
    e.add_argument(
        "--models",
        nargs="+",
        default=["N"],
        help="tên phiên bản, hoặc N = mọi phiên bản đã huấn luyện",
    )
    e.add_argument("--tag", required=True)
    e.add_argument("--workers", type=int, default=6)
    e.add_argument("--extrap", action="store_true")
    e.add_argument(
        "--seeds", type=int, nargs="*", help="chỉ dùng các seed này cho arm N (ghép seed)"
    )
    e.add_argument("--sample", action="store_true", help="lưu mẫu ô để fit hiệu chỉnh")
    a = ap.parse_args()
    if a.cmd == "era5":
        from .era5 import month_tags

        months = [t for spec in a.months for t in (month_tags(spec) if "-" in spec else [spec])]
        era5_fields(months)
    elif a.cmd == "clim":
        climatology_trainw()
    elif a.cmd == "hmean":
        hmean_trainw()
    elif a.cmd == "extrap":
        for ym in a.months:
            extrap_month(ym, a.workers)
    elif a.cmd == "fit":
        fit(a.arm, a.seed, a.out, a.steps, group_days=a.group_days, max_steps=a.max_steps)
    else:
        seeds = tuple(a.seeds) if a.seeds else None
        _, Sm = eval_month(
            a.month, a.models, a.tag, a.workers, a.extrap, seeds=seeds, sample=a.sample
        )
        print(show(Sm))


if __name__ == "__main__":
    main()
