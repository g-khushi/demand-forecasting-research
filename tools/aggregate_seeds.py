"""Mean +/- std over seeds:
    python tools/aggregate_seeds.py results/baseline_results_phase4a_seed*.csv --out results/summary_mean_std_phase4a.csv
"""
import argparse, glob, os, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("inputs", nargs="+")
ap.add_argument("--out", default=None)
a = ap.parse_args()
files = sum([glob.glob(p) for p in a.inputs], [])
res = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
metrics = [c for c in ["WAPE","MAE","RMSE","sMAPE","RMSLE","pinball","cov80","width80","interval_score80"] if c in res]
g = res.groupby(["model","scenario"])[metrics].agg(["mean","std"]).round(4)
print("seeds per cell:", res.groupby(["model","scenario"]).seed.nunique().min()); print(g)
out_path = a.out
if out_path is None:
    out_path = "results/summary_mean_std_aggregated.csv" if os.path.exists("results/summary_mean_std.csv") else "results/summary_mean_std.csv"
g.to_csv(out_path)
print("Saved summary to:", out_path)
