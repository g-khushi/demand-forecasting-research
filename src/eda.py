"""Exploratory data analysis (Phase 3, Step 3). Saves figures + a JSON/Markdown summary."""
from __future__ import annotations
import json, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from .feature_engineering import national_holiday_dates


def run_eda(raw: dict, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    tr, oil, tx, hol, st = raw["train"], raw["oil"], raw["transactions"], raw["holidays"], raw["stores"]
    rep = {}
    # 1. structure, missing, duplicates
    rep["shape"] = {k: list(v.shape) for k, v in raw.items()}
    rep["date_range"] = [str(tr.date.min().date()), str(tr.date.max().date())]
    rep["n_stores"], rep["n_families"] = int(tr.store_nbr.nunique()), int(tr.family.nunique())
    rep["n_series"] = rep["n_stores"] * rep["n_families"]
    rep["duplicates_train"] = int(tr.duplicated(["date", "store_nbr", "family"]).sum())
    rep["missing_cells"] = {k: v.isna().sum()[lambda s: s > 0].to_dict() for k, v in raw.items()}
    alld = pd.date_range(tr.date.min(), tr.date.max())
    rep["missing_calendar_days"] = [str(d.date()) for d in alld.difference(tr.date.unique())]
    # native missingness in covariates
    oil_full = oil.set_index("date")["dcoilwtico"].reindex(alld)
    rep["oil_missing_frac"] = float(oil_full.isna().mean())
    n_st = tr.store_nbr.nunique()
    rep["transactions_coverage_frac"] = float(len(tx) / (len(alld) * n_st))
    rep["zero_sales_frac"] = float((tr.sales == 0).mean())

    # 2. trends & seasonality
    daily = tr.groupby("date")["sales"].sum()
    fig, ax = plt.subplots(2, 1, figsize=(11, 6))
    daily.plot(ax=ax[0], lw=.6, title="Total daily sales"); daily.rolling(28).mean().plot(ax=ax[0], c="r")
    daily[-120:].groupby(daily[-120:].index.dayofweek).mean().plot.bar(ax=ax[1], title="Mean sales by weekday (last 120d)")
    plt.tight_layout(); plt.savefig(f"{out_dir}/01_trend_seasonality.png", dpi=120); plt.close()

    # 3. promotions
    rep["promo_lift"] = float(tr[tr.onpromotion > 0].sales.mean() / max(tr[tr.onpromotion == 0].sales.mean(), 1e-9))
    rep["promo_nonzero_frac"] = float((tr.onpromotion > 0).mean())
    # 4. holidays
    hd = national_holiday_dates(hol)
    daily_df = daily.to_frame("s"); daily_df["hol"] = daily_df.index.isin(hd)
    rep["national_holiday_sales_ratio"] = float(daily_df[daily_df.hol].s.mean() / daily_df[~daily_df.hol].s.mean())
    # 5. sales vs external variables
    d = pd.DataFrame({"sales": daily, "oil": oil_full.ffill().bfill()}).dropna()
    rep["corr_total_sales_oil"] = float(d.corr().loc["sales", "oil"])
    txd = tx.groupby("date")["transactions"].sum().reindex(daily.index)
    rep["corr_total_sales_transactions"] = float(pd.concat([daily, txd], axis=1).corr().iloc[0, 1])
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].scatter(d.oil, d.sales, s=3); ax[0].set_title("Total sales vs oil price")
    ax[1].scatter(txd, daily, s=3); ax[1].set_title("Total sales vs transactions")
    plt.tight_layout(); plt.savefig(f"{out_dir}/02_external_relations.png", dpi=120); plt.close()

    # 6. distribution across stores / families
    fam = tr.groupby("family").sales.sum().sort_values()
    fig, ax = plt.subplots(1, 2, figsize=(13, 6))
    fam.plot.barh(ax=ax[0], title="Total sales by family")
    sbs = tr.merge(st, on="store_nbr").groupby("type").sales.sum(); sbs.plot.bar(ax=ax[1], title="Sales by store type")
    plt.tight_layout(); plt.savefig(f"{out_dir}/03_distribution.png", dpi=120); plt.close()
    rep["families_all_zero"] = fam[fam == 0].index.tolist()
    s_series = tr.groupby(["store_nbr", "family"]).sales.mean()
    rep["series_mean_sales_quantiles"] = s_series.quantile([.1, .5, .9, .99]).round(2).to_dict()
    fig, ax = plt.subplots(figsize=(6, 4)); sns.histplot(np.log1p(tr.sales.sample(min(len(tr), 300000), random_state=0)), bins=60, ax=ax)
    ax.set_title("log1p(sales) distribution"); plt.tight_layout(); plt.savefig(f"{out_dir}/04_sales_dist.png", dpi=120); plt.close()

    # 7. unusual observations
    z = (daily - daily.rolling(28, center=True, min_periods=7).median())
    rep["daily_total_outlier_days"] = [str(i.date()) for i in z[np.abs(z) > 4 * z.std()].index][:15]
    rep["sales_p99_9"] = float(tr.sales.quantile(.999)); rep["sales_max"] = float(tr.sales.max())
    with open(f"{out_dir}/eda_summary.json", "w") as f: json.dump(rep, f, indent=2, default=str)
    return rep
