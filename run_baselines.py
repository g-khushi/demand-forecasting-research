"""Phase 3 driver: build panel -> train baselines on CLEAN data -> evaluate every model on
the SAME degraded test covariates -> save tables.   Example:
    python run_baselines.py --models seasonal_naive lightgbm mariod --seed 0
"""
from __future__ import annotations
import argparse, json, os, shutil, time
import numpy as np, pandas as pd, yaml
from src.preprocessing import load_raw, build_panel, Panel
from src.dataset import make_windows
from src.degradation import build_degraded_sets
from src.metrics import compute_all, pinball_loss, interval_coverage, interval_width, interval_score
from models import build_forecaster, ALL_MODELS, DEFAULT_MODELS


def get_panel(cfg, rebuild=False):
    pdir = cfg["paths"]["processed_dir"]
    if not rebuild and os.path.exists(os.path.join(pdir, "panel.npz")):
        return Panel.load(pdir)
    panel = build_panel(load_raw(cfg["paths"]["raw_dir"]), cfg); panel.save(pdir); return panel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--models", nargs="+", default=DEFAULT_MODELS, choices=ALL_MODELS)
    ap.add_argument("--scenarios", nargs="+", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n_series", type=int); ap.add_argument("--epochs", type=int)
    ap.add_argument("--raw_dir"); ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--tag", default="")
    ap.add_argument("--no_save_ckpt", action="store_true")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    if a.n_series: cfg["data"]["n_series"] = a.n_series
    if a.epochs: cfg["train"]["epochs"] = a.epochs
    if a.raw_dir: cfg["paths"]["raw_dir"] = a.raw_dir
    for p in ("results_dir", "ckpt_dir"): os.makedirs(cfg["paths"][p], exist_ok=True)

    panel = get_panel(cfg, a.rebuild)
    d = cfg["data"]; L, H = d["in_len"], d["horizon"]
    print(f"Panel: {panel.n_series} series x {panel.T} days | splits {panel.split_idx}")
    w_tr = make_windows(panel, "train", L, H, d["train_stride"])
    w_va = make_windows(panel, "val", L, H, d["eval_stride"])
    w_te = make_windows(panel, "test", L, H, d["eval_stride"])
    print(f"windows: train {len(w_tr)} val {len(w_va)} test {len(w_te)}")
    y_true = np.stack([panel.sales[s, t:t + H] for s, t in w_te])
    scen = build_degraded_sets(panel.cov_scaled, cfg, a.scenarios)

    rows, qrows, tag = [], [], (a.tag or f"seed{a.seed}")
    for name in a.models:
        print(f"\n=== {name} ===", flush=True); t0 = time.time()
        m = build_forecaster(name, cfg, panel.cov_scaled.shape[-1], panel.cal.shape[-1], a.seed)
        if hasattr(m, "net"):
            m.fit(panel, w_tr, w_va, save_ckpt=(not a.no_save_ckpt), artifact_tag=(a.tag or None))
        else:
            m.fit(panel, w_tr, w_va)
        fit_s = time.time() - t0
        for sc, cov in scen.items():
            out = m.predict(panel, w_te, cov, with_quantiles=True) if name == "tft" else m.predict(panel, w_te, cov)
            pred, q = out if isinstance(out, tuple) else (out, None)
            r = {"model": name, "scenario": sc, "seed": a.seed, "fit_seconds": round(fit_s, 1),
                 **compute_all(y_true, pred)}
            if q is not None:
                r["pinball"] = pinball_loss(y_true, q, cfg["models"]["quantiles"])
                r["cov80"] = interval_coverage(y_true, q[..., 0], q[..., -1])
                r["width80"] = interval_width(q[..., 0], q[..., -1])
                r["interval_score80"] = interval_score(y_true, q[..., 0], q[..., -1], 0.2)
            rows.append(r)
            print(f"  {sc:<11} WAPE {r['WAPE']:.4f}  RMSLE {r['RMSLE']:.4f}  MAE {r['MAE']:.3f}", flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(f"{cfg['paths']['results_dir']}/baseline_results_{tag}.csv", index=False)
    clean = res[res.scenario == "clean"].set_index("model")["WAPE"]
    res["WAPE_rel_increase_vs_clean_%"] = res.apply(lambda r: 100 * (r.WAPE / clean[r.model] - 1), axis=1)
    piv = res.pivot(index="scenario", columns="model", values="WAPE_rel_increase_vs_clean_%").round(1)
    piv.to_csv(f"{cfg['paths']['results_dir']}/degradation_sensitivity_{tag}.csv")
    os.makedirs("experiments", exist_ok=True)
    shutil.copy(a.config, f"experiments/config_{tag}.yaml")
    json.dump({"args": vars(a), "split_idx": panel.split_idx, "n_series": panel.n_series},
              open(f"experiments/run_{tag}.json", "w"), indent=2)
    print("\nWAPE increase vs clean (%):\n", piv.to_string())


if __name__ == "__main__":
    main()
