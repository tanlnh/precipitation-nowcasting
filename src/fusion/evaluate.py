"""Labels, reference forecasts, metrics and radar model prediction."""

import json

import numpy as np
import pandas as pd
import torch
from scipy.ndimage import uniform_filter

from . import contract
from . import model as FM
from .cache import Cache

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BANDS = [(0, 20), (20, 100), (100, 150), (150, 200)]  # km
CSI_THRESHOLDS = (1, 5, 10)  # mm
FSS_THRESHOLDS = (1, 5)  # mm
FSS_WINDOWS = (5, 21, 51)  # km
N_REL_BINS = 10


def b20_to_r640(b: np.ndarray) -> np.ndarray:
    """Expand each B20 cell into a block of 32 × 32 cells."""
    return np.repeat(np.repeat(b, contract.POOL, -2), contract.POOL, -1)


def _stack_slots(arr, slot_lists) -> np.ndarray:
    """Gather the slots of each issue time, [origin, slot, ...]."""
    return np.stack([np.stack([arr[j] for j in slots]) for slots in slot_lists]).astype(np.float32)


def labels_for(C: Cache, Ov: pd.DataFrame, bs: int = 16):
    """Three-hour rainfall (mm) and mask of fully observed cells, [n, 3, 640, 640]."""
    amounts, supports = [], []
    for a in range(0, len(Ov), bs):
        slot_lists = [json.loads(x) for x in Ov.lab_idx[a : a + bs]]
        lab = torch.from_numpy(_stack_slots(C.qpe, slot_lists)).to(DEV)
        A, S = FM.labels(lab)
        amounts.append(A.cpu().numpy().astype(np.float32))
        supports.append(S.cpu().numpy())
    return np.concatenate(amounts), np.concatenate(supports)


def climatology(C: Cache, bs: int = 16) -> dict:
    """Climatology by lead hour, UTC hour and 32 km block, from all issue times."""
    origins = C.origins(round_only=False)
    region = torch.from_numpy(contract.region_mask()).to(DEV)
    sums = {k: np.zeros((3, 24, 20, 20)) for k in ("amount", "p1", "p5")}
    count = np.zeros((3, 24, 20, 20))

    def block_sum(x):
        return x.reshape(x.shape[0], 20, 32, 20, 32).sum((2, 4))

    for a in range(0, len(origins), bs):
        sub = origins.iloc[a : a + bs]
        slot_lists = [json.loads(x) for x in sub.lab_idx]
        lab = torch.from_numpy(_stack_slots(C.qpe, slot_lists)).to(DEV)
        A, S = FM.labels(lab)
        mask = (S & region).cpu().numpy()
        A = A.cpu().numpy()
        hours = (sub.origin.dt.hour.values[:, None] + np.arange(3)[None, :]) % 24
        for k in range(3):
            for h in np.unique(hours[:, k]):
                sel = hours[:, k] == h
                m = mask[sel, k]
                amount = np.where(m, A[sel, k], 0)
                count[k, h] += block_sum(m.astype(np.float64)).sum(0)
                sums["amount"][k, h] += block_sum(amount).sum(0)
                sums["p1"][k, h] += block_sum(((amount >= 1) & m).astype(np.float64)).sum(0)
                sums["p5"][k, h] += block_sum(((amount >= 5) & m).astype(np.float64)).sum(0)
    out: dict[str, np.ndarray] = {
        k: (v / np.maximum(count, 1)).astype(np.float32) for k, v in sums.items()
    }
    out["count"] = count
    return out


# Motion estimated on 4 km blocks: coarse search ±3 blocks, then ±1 block refinement
B4 = 160
FLOOR = 0.1  # mm/h, floor applied before the log
MIN_OVERLAP = 2000  # blocks
MIN_WET = 10  # blocks with rain ≥ 1 mm/h
COARSE = np.arange(-3, 4)
FINE = np.round(np.arange(-1, 1.0001, 0.1), 10)


def block_mean(r: np.ndarray, k: int) -> np.ndarray:
    """k × k block mean; NaN if fewer than half of the cells are valid."""
    valid = np.isfinite(r)
    nb = 640 // k
    total = np.where(valid, r, 0).reshape(nb, k, nb, k).sum((1, 3))
    count = valid.reshape(nb, k, nb, k).sum((1, 3))
    return np.where(count >= k * k / 2, total / np.maximum(count, 1), np.nan)


def shift_bilinear(field, valid, dx: float, dy: float, n: int):
    """Shift a field by (dx, dy) cells bilinearly; return the field and its valid mask."""
    rows, cols = np.mgrid[0:n, 0:n]
    src_r = rows - dy
    src_c = cols - dx
    inside = (src_r >= 0) & (src_r <= n - 1) & (src_c >= 0) & (src_c <= n - 1)
    r0 = np.clip(np.floor(src_r), 0, n - 2).astype(int)
    c0 = np.clip(np.floor(src_c), 0, n - 2).astype(int)
    fr = src_r - r0
    fc = src_c - c0
    out = np.zeros((n, n))
    ok = inside.copy()
    filled = np.where(valid, field, 0.0)
    for d_row, w_row in ((0, 1 - fr), (1, fr)):
        for d_col, w_col in ((0, 1 - fc), (1, fc)):
            w = w_row * w_col
            rr = np.clip(r0 + d_row, 0, n - 1)
            cc = np.clip(c0 + d_col, 0, n - 1)
            out += w * filled[rr, cc]
            ok &= ~((w > 1e-12) & ~valid[rr, cc])
    return np.where(ok, out, np.nan), ok


def estimate_motion(ra: np.ndarray, rb: np.ndarray):
    """Shift between two frames that best matches log10(rain); None if overlap is too small."""
    va, vb = np.isfinite(ra), np.isfinite(rb)
    log_a = np.log10(np.maximum(np.where(va, ra, FLOOR), FLOOR))
    log_b = np.log10(np.maximum(np.where(vb, rb, FLOOR), FLOOR))
    wet_a = (va & (np.nan_to_num(ra) >= 1)).astype(float)
    wet_b = vb & (np.nan_to_num(rb) >= 1)

    def cost(dx, dy):
        shifted, ok = shift_bilinear(log_a, va, dx, dy, B4)
        m = ok & vb
        n = int(m.sum())
        if n < MIN_OVERLAP:
            return np.inf, n, 0
        wet_shifted, _ = shift_bilinear(wet_a, va, dx, dy, B4)
        wet = min(int((wet_b & m).sum()), int(((np.nan_to_num(wet_shifted) >= 0.5) & m).sum()))
        return float(np.mean((shifted[m] - log_b[m]) ** 2)), n, wet

    best = (np.inf, None, 0, 0)
    for dy in COARSE:
        for dx in COARSE:
            c, n, w = cost(float(dx), float(dy))
            if c < best[0]:
                best = (c, (float(dx), float(dy)), n, w)
    if best[1] is None:
        return None
    cx, cy = best[1]
    for ddy in FINE:
        for ddx in FINE:
            c, n, w = cost(cx + ddx, cy + ddy)
            if c < best[0]:
                best = (c, (cx + ddx, cy + ddy), n, w)
    _, (dx, dy), n, w = best
    return dict(dx=dx, dy=dy, overlap=n, wet=w, ok=w >= MIN_WET)


def _velocity(frames) -> tuple[float, float, bool]:
    """Velocity (km/s) from the last four frames, weighted by overlap area."""
    blocks = [block_mean(x, 4) for x in frames[-4:]]
    pairs = [estimate_motion(blocks[k], blocks[k + 1]) for k in range(3)]
    accepted = [p for p in pairs if p and p["ok"]]
    if not accepted:
        return 0.0, 0.0, False
    w = np.array([p["overlap"] for p in accepted], float)
    # 4 km blocks per 10 minutes → km/s
    vx = float(np.sum(w * np.array([p["dx"] for p in accepted])) / w.sum()) * 4 / 600.0
    vy = float(np.sum(w * np.array([p["dy"] for p in accepted])) / w.sum()) * 4 / 600.0
    return vx, vy, True


def h3_for(Ov: pd.DataFrame, fz) -> np.ndarray:
    """Field H at the ERA5 hour assigned to each issue time."""
    hour_index = {int(h): k for k, h in enumerate(fz["hours"])}
    era5_hours = Ov.era5_hour.values.astype("datetime64[s]")
    return fz["H"][[hour_index[int(np.datetime64(x, "s").astype(np.int64))] for x in era5_hours]]


def baselines(C: Cache, Ov: pd.DataFrame, clim: dict, h3: np.ndarray):
    """Rainfall of the reference forecasts and the velocity table."""
    G = contract.grid()
    g24_row, g24_col = G["g24_row"].astype(int), G["g24_col"].astype(int)
    n = len(Ov)
    names = ("dry", "persistence", "extrapolation", "climatology", "era5_H3")
    P = {k: np.zeros((n, 3, 640, 640), np.float16) for k in names}
    motion = []
    for i, (origin, in_idx) in enumerate(zip(Ov["origin"], Ov["in_idx"])):
        frames = [C.qpe[j].astype(np.float32) for j in json.loads(in_idx)]
        last = frames[-1]

        P["persistence"][i] = np.where(np.isfinite(last), last, 0)[None]

        vx, vy, found = _velocity(frames)
        motion.append(
            dict(origin=str(origin), vx_kmh=vx * 3600, vy_kmh=vy * 3600, fallback_zero=not found)
        )
        for k in range(3):
            # The last frame is 10 minutes before the issue time
            taus = range((60 * k + 10) * 60, (60 * k + 71) * 60, 600)
            moved = [
                shift_bilinear(last, np.isfinite(last), vx * tau, vy * tau, 640)[0] for tau in taus
            ]
            ok = [np.isfinite(f) for f in moved]
            z = [np.nan_to_num(f) for f in moved]
            P["extrapolation"][i, k] = sum(
                0.5 * (z[j] + z[j + 1]) * (10 / 60) * (ok[j] & ok[j + 1]) for j in range(6)
            )
            P["climatology"][i, k] = b20_to_r640(clim["amount"][k, (origin.hour + k) % 24])

        era5 = np.zeros((640, 640), np.float32)
        inside = g24_row >= 0
        era5[inside] = h3[i][g24_row[inside], g24_col[inside]]
        P["era5_H3"][i] = era5[None]
    return P, pd.DataFrame(motion)


def fss_terms(f, o, valid, thr: float, win: int) -> tuple[float, float]:
    """FSS numerator and denominator."""
    bf = ((f >= thr) & valid).astype(np.float64)
    bo = ((o >= thr) & valid).astype(np.float64)
    v = valid.astype(np.float64)
    frac_valid = uniform_filter(v, win, mode="constant")
    ok = frac_valid >= 0.5
    pf = uniform_filter(bf, win, mode="constant")[ok] / frac_valid[ok]
    po = uniform_filter(bo, win, mode="constant")[ok] / frac_valid[ok]
    return float(((pf - po) ** 2).sum()), float((pf**2 + po**2).sum())


def score_rows(name, amt, p1, p5, A, S, Ov, clim, full: bool = True) -> list[dict]:
    """Error sums for each issue time and lead hour.

    Without ``p1`` or ``p5``, 0/1 probabilities derived from the rainfall amount are used.
    """
    region = contract.region_mask()
    dist = contract.grid()["dist_km"]
    rows = []
    for i in range(len(A)):
        origin = Ov.origin[i]
        for k in range(3):
            v = S[i, k] & region
            if not v.any():
                continue
            a = A[i, k][v]
            f = amt[i, k].astype(np.float32)[v]
            d = f - a
            h = (origin.hour + k) % 24
            clim1 = b20_to_r640(clim["p1"][k, h])[v]
            clim5 = b20_to_r640(clim["p5"][k, h])[v]
            y1, y5 = (a >= 1).astype(np.float32), (a >= 5).astype(np.float32)
            q1 = p1[i, k].astype(np.float32)[v] if p1 is not None else (f >= 1).astype(np.float32)
            q5 = p5[i, k].astype(np.float32)[v] if p5 is not None else (f >= 5).astype(np.float32)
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
                bs1_ref=float(((clim1 - y1) ** 2).sum()),
                bs5=float(((q5 - y5) ** 2).sum()),
                bs5_ref=float(((clim5 - y5) ** 2).sum()),
                ev1=int(y1.sum()),
                ev5=int(y5.sum()),
            )
            for t in CSI_THRESHOLDS:
                r[f"h{t}"] = int(((f >= t) & (a >= t)).sum())
                r[f"u{t}"] = int(((f >= t) | (a >= t)).sum())
            if full:
                fcst_field = np.where(v, amt[i, k].astype(np.float32), 0)
                obs_field = np.where(v, A[i, k], 0)
                for thr in FSS_THRESHOLDS:
                    for w in FSS_WINDOWS:
                        num, den = fss_terms(fcst_field, obs_field, v, thr, w)
                        r[f"fss{thr}_{w}_n"] = num
                        r[f"fss{thr}_{w}_d"] = den
                rel = np.clip((q1 * N_REL_BINS).astype(int), 0, N_REL_BINS - 1)
                for b in range(N_REL_BINS):
                    r[f"rel_n{b}"] = int((rel == b).sum())
                    r[f"rel_y{b}"] = float(y1[rel == b].sum())
                    r[f"rel_p{b}"] = float(q1[rel == b].sum())
                for lo, hi in BANDS:
                    mb = (dist[v] >= lo) & (dist[v] < hi)
                    r[f"sse_{lo}"] = float((d[mb] ** 2).sum())
                    r[f"n_{lo}"] = int(mb.sum())
                    r[f"bs1_{lo}"] = float(((q1[mb] - y1[mb]) ** 2).sum())
                    r[f"bs1ref_{lo}"] = float(((clim1[mb] - y1[mb]) ** 2).sum())
            rows.append(r)
    return rows


def summarize(D: pd.DataFrame) -> pd.DataFrame:
    """Aggregate by model and lead hour: sum numerators and denominators before dividing."""
    out = []
    for (m, k), x in D.groupby(["model", "lead"]):  # pyright: ignore[reportGeneralTypeIssues]
        n = x.n.sum()
        r = dict(
            model=m,
            lead=k,
            n=int(n),
            mse=x.sse.sum() / n,
            mae=x.sae.sum() / n,
            bias=x.sb.sum() / n,
            bs1=x.bs1.sum() / n,
            bss1=1 - x.bs1.sum() / x.bs1_ref.sum() if x.bs1_ref.sum() > 0 else np.nan,
            bss5=1 - x.bs5.sum() / x.bs5_ref.sum() if x.bs5_ref.sum() > 0 else np.nan,
            ev1=int(x.ev1.sum()),
            ev5=int(x.ev5.sum()),
        )
        for t in CSI_THRESHOLDS:
            r[f"csi{t}"] = x[f"h{t}"].sum() / max(x[f"u{t}"].sum(), 1)
        if "fss1_21_n" in x:
            for thr in FSS_THRESHOLDS:
                for w in FSS_WINDOWS:
                    num = x[f"fss{thr}_{w}_n"].sum()
                    r[f"fss{thr}_{w}"] = 1 - num / max(x[f"fss{thr}_{w}_d"].sum(), 1e-12)
        out.append(r)
    return pd.DataFrame(out)


def inputs(C: Cache, Ov: pd.DataFrame, ids, era5_src, age):
    """Model inputs for issue times ``ids``."""
    slot_lists = [json.loads(Ov.in_idx[i]) for i in ids]
    qpe = torch.from_numpy(_stack_slots(C.qpe, slot_lists)).to(DEV)
    col1 = torch.from_numpy(_stack_slots(C.col1, slot_lists)).to(DEV)
    col2_crop = torch.from_numpy(_stack_slots(C.col2, slot_lists)).to(DEV)
    cd2_ok = torch.from_numpy(Ov.cd2_ok.values[ids].astype(bool)).to(DEV)
    g = torch.from_numpy(era5_src[ids].astype(np.float32)).to(DEV)
    era5_age = torch.from_numpy(age[ids].astype(np.float32)).to(DEV)
    return FM.model_inputs(qpe, col1, col2_crop, cd2_ok, g, era5_age)


def predict(model, arm: str, C: Cache, Ov: pd.DataFrame, h3, hmean, age, bs: int = 4, edit=None):
    """Predict amount, P(≥1 mm), P(≥5 mm); ``edit`` modifies the inputs beforehand."""
    n = len(Ov)
    amt = np.zeros((n, 3, 640, 640), np.float16)
    p1 = np.zeros_like(amt)
    p5 = np.zeros_like(amt)
    era5_src = hmean if FM.ARMS[arm]["era5"] == "hmean" else h3
    with torch.no_grad():
        for a in range(0, n, bs):
            ids = list(range(a, min(a + bs, n)))
            x = inputs(C, Ov, ids, era5_src, age)
            if edit is not None:
                x = edit(x, ids)
            with torch.autocast("cuda", dtype=torch.float16, enabled=DEV.type == "cuda"):
                amount, logit_a, logit_b = model(*x)
            prob1, prob5, _, _ = FM.probs(logit_a.float(), logit_b.float())
            amt[ids] = amount.float().cpu().numpy()
            p1[ids] = prob1.cpu().numpy()
            p5[ids] = prob5.cpu().numpy()
    return amt, p1, p5
