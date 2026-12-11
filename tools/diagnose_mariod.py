"""Phase 4A diagnosis. Uses TRAIN and VALIDATION windows ONLY - the test period is never touched.
    python tools/diagnose_mariod.py --epochs 30 --seed 0
Answers: (1) does the model use covariates at all? (2) where does it lose to Seasonal Naive
(per-horizon)? (3) is it biased/under-converged? (4) does a horizon-aware head fix it?"""
import sys, os, argparse; sys.path.insert(0, os.getcwd())
import numpy as np, pandas as pd, yaml, torch
from src.preprocessing import Panel
from src.dataset import make_windows, make_batch
from src.metrics import wape, rmsle
from models import build_forecaster
from run_baselines import get_panel

ap = argparse.ArgumentParser(); ap.add_argument("--epochs", type=int); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--n_series", type=int); ap.add_argument("--raw_dir"); ap.add_argument("--variants", nargs="+", default=["mariod", "mariod_v2"])
ap.add_argument("--tag", default="")
a = ap.parse_args(); cfg = yaml.safe_load(open("configs/config.yaml"))
if a.epochs: cfg["train"]["epochs"] = a.epochs
if a.n_series: cfg["data"]["n_series"] = a.n_series
if a.raw_dir: cfg["paths"]["raw_dir"] = a.raw_dir
panel = get_panel(cfg); d = cfg["data"]; L, H = d["in_len"], d["horizon"]
w_tr = make_windows(panel, "train", L, H, d["train_stride"]); w_va = make_windows(panel, "val", L, H, d["eval_stride"])
y = np.stack([panel.sales[s, t:t + H] for s, t in w_va])
C, K = panel.cov_scaled.shape[-1], panel.cal.shape[-1]
zeros = np.zeros_like(panel.cov_scaled)
rng = np.random.default_rng(0); perm = panel.cov_scaled[rng.permutation(panel.n_series)]   # covariates from OTHER series
rows, hor = [], {}
out_tag = a.tag or f"seed{a.seed}"
sn = build_forecaster("seasonal_naive", cfg, C, K).predict(panel, w_va); hor["seasonal_naive"] = [wape(y[:, h], sn[:, h]) for h in range(H)]
rows.append({"model": "seasonal_naive", "val_WAPE": wape(y, sn), "val_RMSLE": rmsle(y, sn), "bias_ratio": sn.sum() / y.sum()})
for v in a.variants:
    for hist_only in (False, True):
        m = build_forecaster(v, cfg, C, K, a.seed)
        hist_tag = f"diag_{'histonly_' if hist_only else ''}{out_tag}"
        m.fit(panel, w_tr, w_va, cov=zeros if hist_only else None, save_ckpt=False, artifact_tag=hist_tag)
        tag = f"{v}{'|history-only-trained' if hist_only else ''}"
        ev = {"clean": panel.cov_scaled, "cov_zeroed": zeros, "cov_shuffled_across_series": perm}
        for k, cv in ev.items():
            p = m.predict(panel, w_va, cv)
            rows.append({"model": tag, "cov_at_inference": k, "val_WAPE": wape(y, p), "val_RMSLE": rmsle(y, p), "bias_ratio": p.sum() / y.sum(),
                         "best_val_loss": min(h["val_loss"] for h in m.history), "epochs_run": len(m.history)})
            if k == "clean": hor[tag] = [wape(y[:, h], p[:, h]) for h in range(H)]
        if not hist_only:  # attention mass: does the last sales token look at the 14 forecast-day covariate tokens?
            b = {k2: v2.to(m.dev) for k2, v2 in make_batch(panel, w_va[:512], panel.cov_scaled, L, H).items()}
            m.net.eval(); m.net(b); att = m.net.last_attn[:, -1]          # [B, L+H]
            rows[-3]["attn_mass_on_future_tokens"] = float(att[:, L:].sum(1).mean())
res = pd.DataFrame(rows); pd.set_option("display.width", 200)
os.makedirs(cfg["paths"]["results_dir"], exist_ok=True)
res.to_csv(f"{cfg['paths']['results_dir']}/mariod_diagnosis_{out_tag}.csv", index=False)
pd.DataFrame(hor, index=[f"h{h+1}" for h in range(H)]).to_csv(f"{cfg['paths']['results_dir']}/mariod_diag_per_horizon_{out_tag}.csv")
print(res.round(4).to_string(index=False)); print("\nper-horizon val WAPE:\n", pd.DataFrame(hor, index=range(1, H + 1)).round(3).to_string())
