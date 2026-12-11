"""Observable reliability indicators (Phase 4B). Everything here is computed ONLY from the
(possibly degraded) covariate array, causally (value at day t uses days <= t), plus an
optional publication-lag `lag` that stands in for feed metadata.

Returns [S,T,C,3] = (availability, freshness, consistency), each in [0,1]:
  availability : 1 if observed, 0 if missing (NaN)
  freshness    : exp(-age/tau_f), age = days since last observed value (+ known feed lag)
  consistency  : 1/(1+relu(z-z0)), z = |x_t - trailing mean| / sqrt(trailing var + 0.25)
                 (trailing window = previous `win` observed days) -> flags abnormal spikes
ASSUMPTION to state in the paper: a delayed feed's publication lag is known metadata;
a delay cannot be detected from the values alone."""
from __future__ import annotations
import numpy as np


def reliability_features(cov, lag=0, tau_f=7.0, win=28, z0=3.0, max_age=30, min_hist=5):
    S, T, C = cov.shape
    obs = ~np.isnan(cov)
    x = np.where(obs, cov, 0.0).astype(np.float64)
    ar = np.arange(T)[None, :, None]
    last = np.maximum.accumulate(np.where(obs, ar, -1), axis=1)
    age = np.where(last < 0, max_age, np.minimum(ar - last, max_age)) + lag
    fresh = np.exp(-age / tau_f)

    def cs(v):
        P = np.zeros((S, T + 1, C)); P[:, 1:] = np.cumsum(v, axis=1); return P
    P1, P0, P2 = cs(x * obs), cs(obs.astype(np.float64)), cs(x * x * obs)
    lo = np.maximum(np.arange(T) - win, 0)
    n = P0[:, :T] - P0[:, lo]
    mu = (P1[:, :T] - P1[:, lo]) / np.maximum(n, 1)
    var = np.maximum((P2[:, :T] - P2[:, lo]) / np.maximum(n, 1) - mu ** 2, 0)
    z = np.abs(x - mu) / np.sqrt(var + 0.25)
    cons = np.where(obs & (n >= min_hist), 1.0 / (1.0 + np.maximum(z - z0, 0)), 1.0)
    return np.stack([obs.astype(np.float64), fresh, cons], -1).astype(np.float32)
