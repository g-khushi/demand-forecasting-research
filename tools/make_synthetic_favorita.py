"""Writes a small synthetic dataset in the EXACT Favorita file formats, so the whole
pipeline can be smoke-tested without Kaggle. NOT for research results."""
import argparse, os
import numpy as np, pandas as pd

FAMILIES = ["AUTOMOTIVE","BABY CARE","BEAUTY","BEVERAGES","BOOKS","BREAD/BAKERY","CELEBRATION","CLEANING","DAIRY","DELI",
 "EGGS","FROZEN FOODS","GROCERY I","GROCERY II","HARDWARE","HOME AND KITCHEN I","HOME AND KITCHEN II","HOME APPLIANCES",
 "HOME CARE","LADIESWEAR","LAWN AND GARDEN","LINGERIE","LIQUOR,WINE,BEER","MAGAZINES","MEATS","PERSONAL CARE",
 "PET SUPPLIES","PLAYERS AND ELECTRONICS","POULTRY","PREPARED FOODS","PRODUCE","SCHOOL AND OFFICE SUPPLIES","SEAFOOD"]

ap = argparse.ArgumentParser(); ap.add_argument("--out", default="data/raw_synthetic")
ap.add_argument("--stores", type=int, default=8); ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); rng = np.random.default_rng(a.seed)
dates = pd.date_range("2015-01-01", "2017-08-15"); T = len(dates)
dates = dates[~((dates.month == 12) & (dates.day == 25))]; T = len(dates)
dow = dates.dayofweek.values; doy = dates.dayofyear.values
oil = 50 + np.cumsum(rng.normal(0, .8, T)); oil_s = pd.Series(oil, index=dates)
oil_s[dates.dayofweek >= 5] = np.nan
hol = pd.DataFrame({"date": pd.to_datetime(["2015-01-01","2015-05-01","2016-01-01","2016-05-01","2017-01-01","2017-05-01"]),
    "type": "Holiday", "locale": "National", "locale_name": "Ecuador", "description": "h", "transferred": False})
hold = np.isin(dates, hol.date.values)
rows, tx_rows = [], []
for s in range(1, a.stores + 1):
    store_tot = np.zeros(T)
    for fi, fam in enumerate(FAMILIES):
        base = rng.lognormal(2.0, 1.2)
        promo = (rng.random(T) < 0.15) * rng.integers(1, 20, T)
        mult = (1 + .25 * np.sin(2*np.pi*dow/7 + fi)) * (1 + .15*np.sin(2*np.pi*doy/365)) \
               * (1 + .02 * promo) * (1 + .2 * hold) * (1 + 0.003 * np.arange(T)/30)
        sales = rng.poisson(np.maximum(base * mult, 0.01)).astype(float)
        store_tot += sales
        rows.append(pd.DataFrame({"id": 0, "date": dates, "store_nbr": s, "family": fam, "sales": sales, "onpromotion": promo}))
    keep = rng.random(T) > 0.03
    tx_rows.append(pd.DataFrame({"date": dates[keep], "store_nbr": s, "transactions": (store_tot * .3 + rng.normal(0, 20, T)).clip(50)[keep].astype(int)}))
tr = pd.concat(rows, ignore_index=True); tr["id"] = np.arange(len(tr))
tr.to_csv(f"{a.out}/train.csv", index=False)
pd.concat(tx_rows).to_csv(f"{a.out}/transactions.csv", index=False)
pd.DataFrame({"date": dates, "dcoilwtico": oil_s.values}).to_csv(f"{a.out}/oil.csv", index=False)
hol.to_csv(f"{a.out}/holidays_events.csv", index=False)
pd.DataFrame({"store_nbr": range(1, a.stores+1), "city": "Quito", "state": "Pichincha", "type": "D", "cluster": 1}).to_csv(f"{a.out}/stores.csv", index=False)
print("wrote", a.out, tr.shape)
