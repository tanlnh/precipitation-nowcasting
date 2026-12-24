"""Optimization constants and the ``Pack`` class that assembles batches."""

from pathlib import Path

import numpy as np
import torch

from . import model as FM

LR = 1e-3
WEIGHT_DECAY = 0.01


class Pack:
    """Training data loaded into RAM."""

    def __init__(self, path):
        p = Path(path)

        def load(name):
            return np.load(p / f"{name}.npy")

        self.qpe1 = load("qpe1")  # [slot, 640, 640], mm/h
        self.col1 = load("col1")  # [slot, 5, 320, 320]
        self.col2 = load("col2")  # [slot, 5, 120, 120]
        self.in_idx = load("in_idx")  # [origin, 6]
        self.lab_idx = load("lab_idx")  # [origin, 19]
        self.cd2_ok = load("cd2_ok")
        self.h3 = load("h3")  # [origin, 24, 24], mm
        self.hmean = load("hmean")  # [origin, 24, 24], mm
        self.age = load("age")  # hours
        self.region = load("region")
        self.M = load("M")
        self.cover = load("cover")
        self.scale = load("scale")
        self.n = len(self.in_idx)

    def raw(self, ids):
        """Raw arrays on the CPU: input QPE, label QPE, CD1 columns, CD2 columns."""
        ii, ll = self.in_idx[ids], self.lab_idx[ids]
        arrays = (self.qpe1[ii], self.qpe1[ll], self.col1[ii], self.col2[ii])
        if torch.cuda.is_available():
            return [torch.from_numpy(x).pin_memory() for x in arrays]
        return [torch.from_numpy(x) for x in arrays]

    def batch(self, ids, dev, arm: str, raw=None):
        """Model inputs and label QPE of one batch, on device ``dev``."""
        raw = raw if raw is not None else self.raw(ids)
        qpe, lab, col1, col2_crop = [x.to(dev, non_blocking=True).float() for x in raw]
        cd2_ok = torch.from_numpy(self.cd2_ok[ids]).to(dev)
        era5_src = self.h3 if FM.ARMS[arm]["era5"] != "hmean" else self.hmean
        g = torch.from_numpy(era5_src[ids].astype(np.float32)).to(dev)
        age = torch.from_numpy(self.age[ids].astype(np.float32)).to(dev)
        return (*FM.model_inputs(qpe, col1, col2_crop, cd2_ok, g, age), lab)
