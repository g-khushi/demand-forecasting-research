"""Phase 4B audit:  python tools/audit_4b.py [--raw_dir DIR]"""
import sys, os, argparse; sys.path.insert(0, os.getcwd())
import numpy as np, yaml, torch
from src.reliability import reliability_features
from src.degradation import apply_scenario, scenario_lag, sample_train_ops
from src.dataset import make_windows, make_batch
from src.preprocessing import build_panel, load_raw
from models import build_forecaster

ap = argparse.ArgumentParser(); ap.add_argument("--raw_dir"); a = ap.parse_args()
cfg = yaml.safe_load(open("configs/config.yaml"))
if a.raw_dir: cfg["paths"]["raw_dir"] = a.raw_dir
cfg["data"]["n_series"] = min(cfg["data"]["n_series"], 20)
ok = True
def check(n, c, e=""):
    global ok; ok &= bool(c); print(("PASS " if c else "FAIL ") + n, e)
rng = np.random.default_rng(0); S, T, C = 4, 200, 3
x = rng.normal(size=(S, T, C)).astype(np.float32); x[rng.random(x.shape) < .2] = np.nan
r1 = reliability_features(x); x2 = x.copy(); x2[:, 101:] = rng.normal(size=x2[:, 101:].shape); r2 = reliability_features(x2)
check("indicators are causal (future edits don't change past features)", np.array_equal(r1[:, :101], r2[:, :101]))
check("availability == observed mask", np.array_equal(r1[..., 0] == 1, ~np.isnan(x)))
check("indicators in [0,1]", r1.min() >= 0 and r1.max() <= 1)
check("lag lowers freshness", (reliability_features(x, lag=5)[..., 1] < r1[..., 1]).all())
y = rng.normal(size=(1, 300, 1)).astype(np.float32); y[0, 200] = 8.0
check("spike lowers consistency", reliability_features(y)[0, 200, 0, 2] < 0.5)
ops, lag = sample_train_ops(np.random.default_rng(1)); check("train-aug sampler works", isinstance(ops, list), f"{ops} lag={lag}")

panel = build_panel(load_raw(cfg["paths"]["raw_dir"]), cfg); L, H = cfg["data"]["in_len"], cfg["data"]["horizon"]
w = make_windows(panel, "val", L, H, 7)[:64]; rel = reliability_features(panel.cov_scaled)
b = make_batch(panel, w, panel.cov_scaled, L, H, rel)
unk = ~panel.known_future
check("rel zeroed for unknown-future channels over horizon", float(b["rel"][:, L:, unk].abs().sum()) == 0)
m = build_forecaster("mariod_v2_ra_heur", cfg, panel.cov_scaled.shape[-1], panel.cal.shape[-1], 0); net = m.net.eval()
allmiss = np.full_like(panel.cov_scaled, np.nan); rel0 = reliability_features(allmiss)
ba = make_batch(panel, w, allmiss, L, H, rel0); bb = make_batch(panel, w, allmiss, L, H, rel0)
bb["cov"] = bb["cov"] + torch.randn_like(bb["cov"]) * 3        # change cov VALUES while everything is flagged missing
with torch.no_grad(): oa, ob = net(ba), net(bb)
check("history-only fallback: output ignores covariate values when all are missing", torch.allclose(oa, ob, atol=1e-5))
with torch.no_grad(): net(make_batch(panel, w, panel.cov_scaled, L, H, rel)); nm_clean = float(net.null_mass)
with torch.no_grad(): net(ba); nm_miss = float(net.null_mass)
check("null-token attention rises when covariates are all missing", nm_miss > nm_clean, f"clean={nm_clean:.3f} missing={nm_miss:.3f}")
print("\nALL CHECKS PASSED" if ok else "\nSOME CHECKS FAILED")
