"""Chronological windows and vectorised batch construction."""
from __future__ import annotations
import numpy as np
import torch


def split_bounds(panel, split):
    si, T = panel.split_idx, panel.T
    return {"train": (0, si["val_start"]), "val": (si["val_start"], si["cal_start"]),
            "cal": (si["cal_start"], si["test_start"]), "test": (si["test_start"], T)}[split]


def make_windows(panel, split, in_len, horizon, stride):
    """Window = (series, t) where t is the first forecast day. The ENTIRE target range
    [t, t+H) lies inside the split; inputs may reach back into earlier splits (no leakage)."""
    lo, hi = split_bounds(panel, split)
    ts = np.arange(max(lo, in_len), hi - horizon + 1, stride)
    S = panel.n_series
    return np.stack([np.repeat(np.arange(S), len(ts)), np.tile(ts, S)], 1).astype(np.int64)


def make_batch(panel, windows, cov, in_len, horizon, rel=None):
    """cov: [S,T,C] standardised covariates (clean or degraded; NaN allowed).
    Unknown-future channels are zeroed/masked over the forecast horizon so there is no leakage."""
    s, t = windows[:, 0], windows[:, 1]
    L, H = in_len, horizon
    full = t[:, None] + np.arange(-L, H)[None, :]
    sidx = s[:, None]
    c = cov[sidx, full].copy()
    mask = (~np.isnan(c)).astype(np.float32)
    c = np.nan_to_num(c, nan=0.0)
    unk = ~panel.known_future
    c[:, L:, unk] = 0.0; mask[:, L:, unk] = 0.0
    out = {
        "y_past": torch.from_numpy(panel.y_scaled[sidx, full[:, :L]]).float(),
        "target": torch.from_numpy(panel.y_scaled[sidx, full[:, L:]]).float(),
        "cov": torch.from_numpy(c).float(),
        "cov_mask": torch.from_numpy(mask).float(),
        "cal": torch.from_numpy(panel.cal[full]).float(),
    }
    if rel is not None:                       # reliability indicators [B,L+H,C,3]
        r = rel[sidx, full].copy()
        r[:, L:, unk, :] = 0.0                # unknown-future channels carry nothing over the horizon
        out["rel"] = torch.from_numpy(r).float()
    return out


def iter_batches(n, batch_size, shuffle, rng=None):
    idx = np.arange(n)
    if shuffle:
        (rng or np.random.default_rng()).shuffle(idx)
    for i in range(0, n, batch_size):
        yield idx[i:i + batch_size]
