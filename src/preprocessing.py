"""Load raw Favorita CSVs -> clean, merge, scale -> Panel (model-ready arrays)."""
from __future__ import annotations
import json, os, warnings
from dataclasses import dataclass
import numpy as np
import pandas as pd
from .feature_engineering import (COV_NAMES, CAL_NAMES, calendar_features,
                                  national_holiday_dates)

LOG_CHANNELS = [0, 2]   # onpromotion and transactions are counts -> log1p


@dataclass
class Panel:
    sales: np.ndarray        # [S,T] raw unit sales
    y_scaled: np.ndarray     # [S,T] standardised log1p(sales)
    y_mean: np.ndarray       # [S]
    y_std: np.ndarray        # [S]
    cov_raw: np.ndarray      # [S,T,C] raw, NaN = natively missing
    cov_scaled: np.ndarray   # [S,T,C] standardised (train stats), NaN preserved
    cal: np.ndarray          # [T,K]
    dates: np.ndarray        # datetime64[D] [T]
    meta: pd.DataFrame
    split_idx: dict          # val_start / cal_start / test_start
    cal_names: list
    known_future: np.ndarray # bool [C]

    @property
    def n_series(self): return self.sales.shape[0]
    @property
    def T(self): return self.sales.shape[1]

    def inverse_y(self, pred_sc, s_idx):
        """standardised-log prediction [N,H] (or [N,H,Q]) -> unit sales."""
        mu, sd = self.y_mean[s_idx], self.y_std[s_idx]
        shape = (-1,) + (1,) * (pred_sc.ndim - 1)
        return np.clip(np.expm1(pred_sc * sd.reshape(shape) + mu.reshape(shape)), 0, None)

    def save(self, out_dir):
        os.makedirs(out_dir, exist_ok=True)
        np.savez_compressed(os.path.join(out_dir, "panel.npz"), sales=self.sales,
                            y_scaled=self.y_scaled, y_mean=self.y_mean, y_std=self.y_std,
                            cov_raw=self.cov_raw, cov_scaled=self.cov_scaled, cal=self.cal,
                            dates=self.dates.astype(str), known_future=self.known_future)
        self.meta.to_csv(os.path.join(out_dir, "series_meta.csv"), index=False)
        with open(os.path.join(out_dir, "panel_info.json"), "w") as f:
            json.dump({"split_idx": self.split_idx, "cal_names": self.cal_names}, f, indent=2)

    @staticmethod
    def load(in_dir):
        z = np.load(os.path.join(in_dir, "panel.npz"))
        info = json.load(open(os.path.join(in_dir, "panel_info.json")))
        meta = pd.read_csv(os.path.join(in_dir, "series_meta.csv"))
        return Panel(z["sales"], z["y_scaled"], z["y_mean"], z["y_std"], z["cov_raw"],
                     z["cov_scaled"], z["cal"], z["dates"].astype("datetime64[D]"), meta,
                     info["split_idx"], info["cal_names"], z["known_future"])


def load_raw(raw_dir):
    p = lambda f: os.path.join(raw_dir, f)
    return {
        "train": pd.read_csv(p("train.csv"), parse_dates=["date"]),
        "stores": pd.read_csv(p("stores.csv")),
        "oil": pd.read_csv(p("oil.csv"), parse_dates=["date"]),
        "holidays": pd.read_csv(p("holidays_events.csv"), parse_dates=["date"]),
        "transactions": pd.read_csv(p("transactions.csv"), parse_dates=["date"]),
    }


def select_series(train, n_series, min_nonzero_frac, seed):
    """Pilot subset: stratified by sales volume (4 quartiles) so it is not biased
    towards high-volume series. n_series >= total -> keep everything eligible."""
    g = train.groupby(["store_nbr", "family"])["sales"]
    st = pd.DataFrame({"nz": g.apply(lambda x: (x > 0).mean()), "mean": g.mean()}).reset_index()
    st = st[st["nz"] >= min_nonzero_frac].copy()
    if n_series >= len(st):
        return st[["store_nbr", "family"]]
    st["q"] = pd.qcut(st["mean"].rank(method="first"), 4, labels=False)
    rng = np.random.default_rng(seed)
    per_q = [n_series // 4 + (1 if i < n_series % 4 else 0) for i in range(4)]
    picks = [st[st.q == q].sample(n=min(k, (st.q == q).sum()), random_state=int(rng.integers(1e9)))
             for q, k in enumerate(per_q)]
    return pd.concat(picks)[["store_nbr", "family"]].sort_values(["store_nbr", "family"])


def build_panel(raw, cfg) -> Panel:
    d = cfg["data"]
    train = raw["train"]
    train = train[train["date"] >= d["start_date"]]
    sel = select_series(train, d["n_series"], d["min_nonzero_frac"], d["seed"]).reset_index(drop=True)
    sel["sid"] = np.arange(len(sel))
    sel["family_code"] = sel["family"].astype("category").cat.codes
    sel = sel.merge(raw["stores"], on="store_nbr", how="left")
    S = len(sel)

    dates = pd.date_range(train["date"].min(), train["date"].max(), freq="D")
    T = len(dates)
    tr = train.merge(sel[["store_nbr", "family", "sid"]], on=["store_nbr", "family"], how="inner")
    didx = (tr["date"] - dates[0]).dt.days.values
    sales = np.zeros((S, T)); promo = np.zeros((S, T))
    sales[tr["sid"].values, didx] = tr["sales"].values          # missing dates (e.g. 25 Dec) -> 0
    promo[tr["sid"].values, didx] = tr["onpromotion"].values

    oil = raw["oil"].set_index("date")["dcoilwtico"].reindex(dates).ffill().bfill().values
    oil = np.tile(oil, (S, 1))
    tx = (raw["transactions"].pivot_table(index="store_nbr", columns="date", values="transactions")
          .reindex(columns=dates).reindex(sel["store_nbr"].values).values)   # NaN stays: native missingness
    cov_raw = np.stack([promo, oil, tx], axis=-1).astype(np.float64)

    # chronological split boundaries (indices into the date axis)
    test_start = T - d["test_days"]
    cal_start = test_start - d["cal_days"]
    val_start = cal_start - d["val_days"]
    split_idx = {"val_start": int(val_start), "cal_start": int(cal_start), "test_start": int(test_start)}
    trn = slice(0, val_start)          # ALL scaling statistics use the training period only

    ylog = np.log1p(sales)
    y_mean = ylog[:, trn].mean(1); y_std = ylog[:, trn].std(1); y_std[y_std < 1e-3] = 1.0
    y_scaled = (ylog - y_mean[:, None]) / y_std[:, None]

    ct = cov_raw.copy()
    for ch in LOG_CHANNELS:
        ct[..., ch] = np.log1p(np.clip(ct[..., ch], 0, None))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mu = np.nanmean(ct[:, trn], axis=1, keepdims=True)
        sd = np.nanstd(ct[:, trn], axis=1, keepdims=True)
    mu = np.nan_to_num(mu, nan=0.0); sd = np.where(np.isfinite(sd) & (sd > 1e-6), sd, 1.0)
    cov_scaled = ((ct - mu) / sd).astype(np.float32)

    cal = calendar_features(dates, national_holiday_dates(raw["holidays"]))
    kf = np.array([bool(d["known_future"][n]) for n in COV_NAMES])
    return Panel(sales, y_scaled.astype(np.float32), y_mean, y_std, cov_raw, cov_scaled, cal,
                 dates.values.astype("datetime64[D]"), sel, split_idx, CAL_NAMES, kf)
