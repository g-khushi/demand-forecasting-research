import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse
import os
import numpy as np
import pandas as pd
import yaml
import torch

from run_baselines import get_panel
from src.dataset import make_windows
from src.degradation import build_degraded_sets
from src.metrics import (
    compute_all,
    pinball_loss,
    interval_coverage,
    interval_width,
    interval_score,
)
from models import build_forecaster

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", default="checkpoints/tft_seed0.pt")
parser.add_argument("--tag", default="phase3_tft_degradation")
args = parser.parse_args()

cfg = yaml.safe_load(open("configs/config.yaml"))
panel = get_panel(cfg)

d = cfg["data"]
L, H = d["in_len"], d["horizon"]

windows = make_windows(panel, "test", L, H, d["eval_stride"])
y_true = np.stack([
    panel.sales[s, t:t + H] for s, t in windows
])

model = build_forecaster(
    "tft", cfg, panel.cov_scaled.shape[-1],
    panel.cal.shape[-1], seed=0
)

state = torch.load(
    args.checkpoint,
    map_location=model.dev,
    weights_only=True
)
model.net.load_state_dict(state)
model.net.eval()

scenarios = list(cfg["degradation"]["scenarios"].keys())
degraded = build_degraded_sets(
    panel.cov_scaled, cfg, scenarios
)

rows = []

for scenario, cov in degraded.items():
    pred, q = model.predict(
        panel, windows, cov, with_quantiles=True
    )

    result = {
        "model": "tft",
        "scenario": scenario,
        "seed": 0,
        **compute_all(y_true, pred),
        "pinball": pinball_loss(
            y_true, q, cfg["models"]["quantiles"]
        ),
        "cov80": interval_coverage(
            y_true, q[..., 0], q[..., -1]
        ),
        "width80": interval_width(
            q[..., 0], q[..., -1]
        ),
        "interval_score80": interval_score(
            y_true, q[..., 0], q[..., -1], 0.2
        ),
    }

    rows.append(result)
    print(
        f"{scenario:<12} WAPE {result['WAPE']:.4f} "
        f"RMSLE {result['RMSLE']:.4f} "
        f"Coverage {result['cov80']:.4f}",
        flush=True
    )

results = pd.DataFrame(rows)
clean_wape = results.loc[
    results.scenario == "clean", "WAPE"
].iloc[0]

results["WAPE_rel_increase_vs_clean_%"] = (
    results["WAPE"] / clean_wape - 1
) * 100

os.makedirs(cfg["paths"]["results_dir"], exist_ok=True)
output = os.path.join(
    cfg["paths"]["results_dir"],
    f"{args.tag}.csv"
)
results.to_csv(output, index=False)

print(f"\nResults saved to: {output}")
print(results.to_string(index=False))
