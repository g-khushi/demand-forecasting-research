"""Calendar features and tabular (LightGBM) features. No leakage: every feature for a
window with forecast origin t uses only data at indices < t, plus covariates that are
declared known-future (panel.known_future) at the target day."""
from __future__ import annotations
import numpy as np
import pandas as pd

COV_NAMES = ["onpromotion", "oil", "transactions"]
CAL_NAMES = ["dow_sin", "dow_cos", "dom_sin", "dom_cos", "month_sin", "month_cos",
             "is_payday", "is_national_holiday"]


def national_holiday_dates(holidays: pd.DataFrame) -> pd.DatetimeIndex:
    """Dates that are genuinely celebrated national holidays (handles 'transferred')."""
    m = ((holidays["locale"] == "National")
         & (~holidays["transferred"].astype(bool))
         & holidays["type"].isin(["Holiday", "Transfer", "Additional", "Bridge"]))
    return pd.DatetimeIndex(holidays.loc[m, "date"].unique())


def calendar_features(dates, national_holidays) -> np.ndarray:
    d = pd.DatetimeIndex(dates)
    ang = lambda x, p: 2 * np.pi * x / p
    f = [np.sin(ang(d.dayofweek, 7)), np.cos(ang(d.dayofweek, 7)),
         np.sin(ang(d.day, 31)), np.cos(ang(d.day, 31)),
         np.sin(ang(d.month, 12)), np.cos(ang(d.month, 12)),
         ((d.day == 15) | d.is_month_end).astype(float),   # public-sector payday effect
         d.isin(national_holidays).astype(float)]
    return np.stack(f, 1).astype(np.float32)


def _gather(arr, s, idx):  # arr [S,T] ; s [N] ; idx [N,k]
    return arr[s[:, None], idx]


def lgbm_features(panel, windows: np.ndarray, cov: np.ndarray, horizon: int):
    """Stacked direct multi-horizon design matrix. Rows are ordered horizon-major, so
    predictions reshape as (H, N).T . Returns X (DataFrame), y (np.ndarray or None)."""
    s, t = windows[:, 0], windows[:, 1]
    N = len(s)
    y = panel.y_scaled
    cov = np.nan_to_num(cov, nan=0.0)            # identical imputation for every model
    kf = panel.known_future
    base = {}
    for k in (1, 2, 3, 7, 14, 21, 28):
        base[f"lag{k}"] = y[s, t - k]
    for w in (7, 14, 28):
        base[f"rm{w}"] = _gather(y, s, t[:, None] - np.arange(1, w + 1)).mean(1)
    base["rstd28"] = _gather(y, s, t[:, None] - np.arange(1, 29)).std(1)
    for c, name in enumerate(COV_NAMES):
        base[f"{name}_last"] = cov[s, t - 1, c]
        base[f"{name}_rm7"] = cov[s[:, None], t[:, None] - np.arange(1, 8), c].mean(1)
    base["store"] = panel.meta["store_nbr"].values[s]
    base["family"] = panel.meta["family_code"].values[s]

    blocks, targets = [], []
    for h in range(horizon):
        f = dict(base)
        f["h"] = np.full(N, h)
        m1 = int(np.ceil((h + 1) / 7))
        f["seas1"] = y[s, t + h - 7 * m1]        # same weekday, most recent observed
        f["seas2"] = y[s, t + h - 7 * (m1 + 1)]
        for c, name in enumerate(COV_NAMES):
            if kf[c]:
                f[f"{name}_target"] = cov[s, t + h, c]
        cal = panel.cal[t + h]
        for j, cn in enumerate(panel.cal_names):
            f[f"cal_{cn}"] = cal[:, j]
        blocks.append(pd.DataFrame(f))
        targets.append(y[s, t + h])
    X = pd.concat(blocks, ignore_index=True)
    X["store"] = X["store"].astype("category")
    X["family"] = X["family"].astype("category")
    return X, np.concatenate(targets)
