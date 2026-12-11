"""Forecast metrics on the ORIGINAL unit-sales scale (pooled over all windows/horizons)."""
import numpy as np
EPS = 1e-8

def mae(y, p): return float(np.mean(np.abs(y - p)))
def rmse(y, p): return float(np.sqrt(np.mean((y - p) ** 2)))
def wape(y, p): return float(np.abs(y - p).sum() / max(np.abs(y).sum(), EPS))
def smape(y, p):
    den = np.abs(y) + np.abs(p)
    return float(np.mean(np.where(den < EPS, 0.0, 2 * np.abs(y - p) / np.maximum(den, EPS))) * 100)
def rmsle(y, p): return float(np.sqrt(np.mean((np.log1p(np.clip(p, 0, None)) - np.log1p(y)) ** 2)))

def compute_all(y, p):
    return {"MAE": mae(y, p), "RMSE": rmse(y, p), "WAPE": wape(y, p),
            "sMAPE": smape(y, p), "RMSLE": rmsle(y, p)}

def pinball_loss(y, q_pred, quantiles):
    """y [N,H], q_pred [N,H,Q] -> mean pinball loss (used for probabilistic baselines)."""
    q = np.asarray(quantiles)[None, None, :]
    e = y[..., None] - q_pred
    return float(np.mean(np.maximum(q * e, (q - 1) * e)))

def interval_coverage(y, lo, hi):
    return float(np.mean((y >= lo) & (y <= hi)))


def interval_width(lo, hi):
    return float(np.mean(hi - lo))

def interval_score(y, lo, hi, alpha=0.2):
    """Winkler/interval score for a (1-alpha) interval; lower is better (Gap 3)."""
    s = (hi - lo) + (2 / alpha) * np.maximum(lo - y, 0) + (2 / alpha) * np.maximum(y - hi, 0)
    return float(np.mean(s))
