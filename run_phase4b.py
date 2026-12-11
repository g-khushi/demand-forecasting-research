"""Phase 4B driver: baselines vs controls vs RA-CMA across degradation scenarios.
Development runs use the VALIDATION split. The test split is only evaluated with --final.
    python run_phase4b.py --split val --seeds 0 --models mariod_v2 mariod_v2_ra_heur
    python run_phase4b.py --split test --final --seeds 0 1 2          # once, at the end
"""
from __future__ import annotations
import argparse, os, shutil, time
import numpy as np, pandas as pd, yaml
from src.dataset import make_windows
from src.degradation import build_degraded_sets, scenario_lag
from src.reliability import reliability_features
from src.metrics import compute_all
from models import build_forecaster, ALL_MODELS
from run_baselines import get_panel

DEFAULT_4B = ["seasonal_naive", "lightgbm", "tft", "mariod", "mariod_v2", "mariod_v2_exodrop", "mariod_v2_mask",
              "mariod_v2_scaled", "mariod_v2_ra_heur", "mariod_v2_ra_learn",
              "mariod_v2_aug", "mariod_v2_scaled_aug", "mariod_v2_ra_heur_aug", "mariod_v2_ra_learn_aug"]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--models", nargs="+", default=DEFAULT_4B, choices=ALL_MODELS)
    ap.add_argument("--scenarios", nargs="+", default=None)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--final", action="store_true", help="required to touch the test split")
    ap.add_argument("--n_series", type=int); ap.add_argument("--epochs", type=int)
    ap.add_argument("--raw_dir"); ap.add_argument("--tag", default="")
    a = ap.parse_args()
    if a.split == "test" and not a.final:
        raise SystemExit("Refusing to evaluate on the test split without --final (model selection must use validation only).")
    cfg = yaml.safe_load(open(a.config))
    if a.n_series: cfg["data"]["n_series"] = a.n_series
    if a.epochs: cfg["train"]["epochs"] = a.epochs
    if a.raw_dir: cfg["paths"]["raw_dir"] = a.raw_dir
    os.makedirs(cfg["paths"]["results_dir"], exist_ok=True)

    panel = get_panel(cfg); d = cfg["data"]; L, H = d["in_len"], d["horizon"]
    w_tr = make_windows(panel, "train", L, H, d["train_stride"])
    w_va = make_windows(panel, "val", L, H, d["eval_stride"])
    w_ev = w_va if a.split == "val" else make_windows(panel, "test", L, H, d["eval_stride"])
    y_true = np.stack([panel.sales[s, t:t + H] for s, t in w_ev])
    scen = build_degraded_sets(panel.cov_scaled, cfg, a.scenarios)
    rcfg = cfg.get("reliability", {})
    rel = {n: reliability_features(c, scenario_lag(cfg["degradation"]["scenarios"][n]), **rcfg) for n, c in scen.items()}
    print(f"split={a.split}: {len(w_ev)} windows, {len(scen)} scenarios, {panel.n_series} series")

    rows = []
    run_tag = a.tag or "run"
    for seed in a.seeds:
        for name in a.models:
            print(f"\n=== {name} | seed {seed} ===", flush=True); t0 = time.time()
            m = build_forecaster(name, cfg, panel.cov_scaled.shape[-1], panel.cal.shape[-1], seed)
            if hasattr(m, "net"):
                m.fit(panel, w_tr, w_va, artifact_tag=f"phase4b_{a.split}_{run_tag}_seed{seed}")
            else:
                m.fit(panel, w_tr, w_va)
            fit_s = time.time() - t0
            for sc, cov in scen.items():
                pred = m.predict(panel, w_ev, cov, rel=rel[sc]) if getattr(m, "needs_rel", False) else m.predict(panel, w_ev, cov)
                if isinstance(pred, tuple): pred = pred[0]
                r = {"model": name, "scenario": sc, "seed": seed, "split": a.split, "fit_seconds": round(fit_s, 1),
                     "null_attn_mass": getattr(m, "last_null_mass", None), **compute_all(y_true, pred)}
                rows.append(r)
                print(f"  {sc:<11} WAPE {r['WAPE']:.4f}  RMSLE {r['RMSLE']:.4f}", flush=True)
            pd.DataFrame(rows).to_csv(f"{cfg['paths']['results_dir']}/phase4b_{a.split}_{run_tag}.csv", index=False)
    res = pd.DataFrame(rows)
    clean = res[res.scenario == "clean"].groupby("model").WAPE.mean()
    g = res.groupby(["model", "scenario"]).WAPE.mean().reset_index()
    g["rel_increase_%"] = g.apply(lambda r: 100 * (r.WAPE / clean[r.model] - 1), axis=1)
    piv = g.pivot(index="scenario", columns="model", values="rel_increase_%").round(1)
    piv.to_csv(f"{cfg['paths']['results_dir']}/phase4b_{a.split}_sensitivity_{run_tag}.csv")
    os.makedirs("experiments", exist_ok=True); shutil.copy(a.config, f"experiments/config_phase4b_{run_tag}.yaml")
    print("\nWAPE relative increase vs clean (%):\n", piv.to_string())

if __name__ == "__main__":
    main()
