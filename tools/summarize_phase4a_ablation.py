"""Aggregate Phase 4A 2x2 ablation across seeds 0, 1, 2:
  A: mariod          (horizon_aware=False, norm_first=False)
  B: mariod_haware   (horizon_aware=True,  norm_first=False)
  C: mariod_prenorm  (horizon_aware=False, norm_first=True)
  D: mariod_v2       (horizon_aware=True,  norm_first=True)
Computes clean validation WAPE/RMSLE/bias, training loss-curve stats, and 13-scenario test WAPE mean+/-std.
"""
import json, os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd, torch, yaml
from run_baselines import get_panel
from src.dataset import make_windows
from src.metrics import wape, rmsle
from models import build_forecaster

cfg = yaml.safe_load(open("configs/config.yaml"))
panel = get_panel(cfg)
d = cfg["data"]
L, H = d["in_len"], d["horizon"]
w_va = make_windows(panel, "val", L, H, d["eval_stride"])
y_va = np.stack([panel.sales[s, t:t + H] for s, t in w_va])
C, K = panel.cov_scaled.shape[-1], panel.cal.shape[-1]

specs = [
    ("mariod",         False, False, "phase4a_ablation_seed"),
    ("mariod_haware",  True,  False, "phase4a_ablation_seed"),
    ("mariod_prenorm", False, True,  "phase4a_ablation_seed"),
    ("mariod_v2",      True,  True,  "phase4a_seed"),
]

val_rows = []
for name, haware, preln, tag_prefix in specs:
    for seed in (0, 1, 2):
        tag = f"{tag_prefix}{seed}"
        ckpt = f"checkpoints/{name}_{tag}.pt"
        hist_path = f"results/history_{name}_{tag}.json"
        m = build_forecaster(name, cfg, C, K, seed=seed)
        m.net.load_state_dict(torch.load(ckpt, map_location=m.dev, weights_only=True))
        m.net.eval()
        p_va = m.predict(panel, w_va, panel.cov_scaled)
        hist = json.load(open(hist_path))
        best_ep = min(hist, key=lambda r: r["val_loss"])
        val_rows.append({
            "model": name, "horizon_aware": haware, "norm_first": preln, "seed": seed,
            "val_WAPE": wape(y_va, p_va), "val_RMSLE": rmsle(y_va, p_va),
            "val_bias_ratio": float(p_va.sum() / y_va.sum()),
            "best_val_loss": best_ep["val_loss"], "best_epoch": best_ep["epoch"],
            "epochs_run": len(hist), "final_train_loss": hist[-1]["train_loss"],
        })

vdf = pd.DataFrame(val_rows)
vdf.to_csv("results/ablation_val_per_seed_phase4a.csv", index=False)

test_frames = []
for seed in (0, 1, 2):
    test_frames.append(pd.read_csv(f"results/baseline_results_phase4a_ablation_seed{seed}.csv"))
    test_frames.append(pd.read_csv(f"results/baseline_results_phase4a_seed{seed}.csv"))
tdf = pd.concat(test_frames, ignore_index=True)
tdf.to_csv("results/ablation_test_all_seeds_phase4a.csv", index=False)

metrics = ["WAPE", "MAE", "RMSE", "sMAPE", "RMSLE"]
tsum = tdf.groupby(["model", "scenario"])[metrics].agg(["mean", "std"]).round(4)
tsum.to_csv("results/summary_mean_std_phase4a_ablation.csv")

vsum = vdf.groupby(["model", "horizon_aware", "norm_first"])[
    ["val_WAPE", "val_RMSLE", "val_bias_ratio", "best_val_loss", "best_epoch", "epochs_run"]
].agg(["mean", "std"]).round(4)

wmean = tdf.groupby(["model", "scenario"])["WAPE"].mean().unstack(0)
wstd = tdf.groupby(["model", "scenario"])["WAPE"].std().unstack(0)
order = ["mariod", "mariod_haware", "mariod_prenorm", "mariod_v2"]

print("=== VALIDATION & STABILITY (3 seeds) ===")
print(vsum.to_string())
print("\n=== PER-SEED CLEAN VAL & TEST WAPE ===")
mrg = vdf.merge(tdf[tdf.scenario == "clean"][["model", "seed", "WAPE"]].rename(columns={"WAPE": "test_clean_WAPE"}),
                on=["model", "seed"])
print(mrg[["model", "seed", "val_WAPE", "test_clean_WAPE", "best_val_loss", "best_epoch", "epochs_run"]].round(4).to_string(index=False))
print("\n=== TEST MEAN WAPE ACROSS 13 SCENARIOS (3 seeds) ===")
print(wmean[order].round(4).to_string())
print("\n=== TEST STD WAPE ACROSS 13 SCENARIOS (3 seeds) ===")
print(wstd[order].round(4).to_string())
print("\n=== RELATIVE DEGRADATION vs CLEAN (%) ===")
print(((wmean.div(wmean.loc["clean"], axis=1) - 1) * 100)[order].round(1).to_string())
