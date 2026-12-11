"""Degradation simulator for unreliable covariates (Phase 3, Step 5).

Operates on STANDARDISED covariates cov [S,T,C] (NaN = missing). Every scenario is
deterministic given (seed, scenario name), so every model is evaluated on exactly the
same corrupted data -> fair comparison. Sales history itself is never corrupted.
"""
from __future__ import annotations
import zlib
import numpy as np

ORDER = ["delay", "noise", "outliers", "missing", "block"]   # NaNs are applied last


def impute(cov):  # standardised space: 0 == training mean
    return np.nan_to_num(cov, nan=0.0)


def _delay(cov, days):
    out = np.empty_like(cov)
    out[:, days:] = cov[:, :-days]
    out[:, :days] = cov[:, :1]
    return out


def _noise(cov, sigma, rng):
    return cov + rng.normal(0.0, sigma, cov.shape).astype(cov.dtype)


def _outliers(cov, rate, magnitude, rng):
    hit = rng.random(cov.shape) < rate
    sign = rng.choice([-1.0, 1.0], cov.shape).astype(cov.dtype)
    return np.where(hit, cov + sign * magnitude, cov)


def _missing(cov, rate, rng):
    out = cov.copy(); out[rng.random(cov.shape) < rate] = np.nan
    return out


def _block(cov, length, coverage, rng):
    out = cov.copy(); S, T, C = out.shape
    n_blocks = max(1, int(round(coverage * T / length)))
    for s in range(S):
        for c in range(C):
            for st in rng.integers(0, T - length + 1, n_blocks):
                out[s, st:st + length, c] = np.nan
    return out


def apply_scenario(cov, ops, seed, name=""):
    """Return a degraded copy of cov. `ops` is the list from config['degradation']['scenarios']."""
    rng = np.random.default_rng(seed + zlib.crc32(name.encode()) % 100000)
    out = cov.copy()
    for op in sorted(ops, key=lambda o: ORDER.index(o["type"])):
        k = op["type"]
        if k == "delay": out = _delay(out, int(op["days"]))
        elif k == "noise": out = _noise(out, op["sigma"], rng)
        elif k == "outliers": out = _outliers(out, op["rate"], op["magnitude"], rng)
        elif k == "missing": out = _missing(out, op["rate"], rng)
        elif k == "block": out = _block(out, int(op["length"]), op["coverage"], rng)
        else: raise ValueError(f"unknown degradation type: {k}")
    return out


def build_degraded_sets(cov_clean, cfg, names=None):
    dc = cfg["degradation"]
    names = names or list(dc["scenarios"].keys())
    return {n: apply_scenario(cov_clean, dc["scenarios"][n], dc["seed"], n) for n in names}


def missing_rate(cov):
    return float(np.isnan(cov).mean())


# ---- Phase 4B additions -----------------------------------------------------------------
def scenario_lag(ops):
    """Known publication lag (days) of a scenario - used as feed metadata for freshness."""
    return max([int(o["days"]) for o in ops if o["type"] == "delay"] or [0])


def sample_train_ops(rng):
    """Random degradation for training-time augmentation. Fresh random types/severities every
    epoch (never the 13 fixed evaluation realisations). Returns (ops, lag)."""
    n = int(rng.choice([0, 1, 2, 3], p=[0.15, 0.40, 0.30, 0.15]))
    ops = []
    for k in map(str, rng.choice(["missing", "delay", "noise", "block", "outliers"], n, replace=False)):
        if k == "missing": ops.append({"type": k, "rate": float(rng.uniform(0.05, 0.6))})
        elif k == "delay": ops.append({"type": k, "days": int(rng.integers(1, 8))})
        elif k == "noise": ops.append({"type": k, "sigma": float(rng.uniform(0.1, 1.0))})
        elif k == "block": ops.append({"type": k, "length": int(rng.choice([7, 14])), "coverage": float(rng.uniform(0.05, 0.3))})
        else: ops.append({"type": k, "rate": float(rng.uniform(0.005, 0.04)), "magnitude": float(rng.uniform(3, 6))})
    return ops, scenario_lag(ops)
