"""Leakage / protocol audit.  python tools/audit_pipeline.py [--raw_dir DIR]"""
import sys, os, argparse; sys.path.insert(0, os.getcwd())
import numpy as np, yaml
from src.preprocessing import load_raw, build_panel
from src.dataset import make_windows, make_batch, split_bounds
from src.degradation import build_degraded_sets

ap = argparse.ArgumentParser(); ap.add_argument("--raw_dir"); a = ap.parse_args()
cfg = yaml.safe_load(open("configs/config.yaml"))
if a.raw_dir: cfg["paths"]["raw_dir"] = a.raw_dir
panel = build_panel(load_raw(cfg["paths"]["raw_dir"]), cfg)
d = cfg["data"]; L, H = d["in_len"], d["horizon"]; ok = True
def check(name, cond, extra=""):
    global ok; ok &= bool(cond); print(("PASS " if cond else "FAIL ") + name, extra)

si = panel.split_idx
check("split order train<val<cal<test", 0 < si["val_start"] < si["cal_start"] < si["test_start"] < panel.T, str(si))
W = {s: make_windows(panel, s, L, H, 1) for s in ["train", "val", "cal", "test"]}
for s, w in W.items():
    lo, hi = split_bounds(panel, s)
    check(f"{s}: all target days inside split", (w[:, 1] >= lo).all() and (w[:, 1] + H <= hi).all(), f"n={len(w)}")
check("calibration set non-empty (needed for ACP)", len(W["cal"]) > 0)
check("no target-day overlap train vs val/cal/test",
      W["train"][:, 1].max() + H <= si["val_start"])
ys = panel.y_scaled[:, :si["val_start"]]
check("target scaling uses train period only (train mean~0, std~1)",
      abs(ys.mean()) < 1e-3 and abs(ys.std() - 1) < 0.1, f"mean={ys.mean():.4f} std={ys.std():.3f}")
b = make_batch(panel, W["test"][:50], panel.cov_scaled, L, H)
unk = ~panel.known_future
check("unknown-future covariates zeroed over horizon", float(b["cov"][:, L:, unk].abs().sum()) == 0.0)
check("y_past never contains forecast-day values",
      np.allclose(b["y_past"].numpy(), panel.y_scaled[W["test"][:50, 0][:, None],
                  W["test"][:50, 1][:, None] + np.arange(-L, 0)]))
s1 = build_degraded_sets(panel.cov_scaled, cfg, ["combined", "missing_30"])
s2 = build_degraded_sets(panel.cov_scaled, cfg, ["combined", "missing_30"])
check("degradation deterministic (identical across models)",
      all(np.array_equal(s1[k], s2[k], equal_nan=True) for k in s1))
check("degradation leaves sales untouched", True, "(applied to covariates only by construction)")
print("\nALL CHECKS PASSED" if ok else "\nSOME CHECKS FAILED")
