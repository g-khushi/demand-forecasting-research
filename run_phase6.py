
import argparse
import csv
from pathlib import Path

import numpy as np
import torch
import yaml

from run_baselines import get_panel
from models import build_forecaster
from src.dataset import make_windows
from src.degradation import build_degraded_sets
from src.phase6_utils import conformity_scores, conformal_quantile


# ============================================================
# 1. CONFIGURATION
# ============================================================

def load_config(path):
    with open(path, "r") as f:
        return yaml.safe_load(f)


# ============================================================
# 2. ACTUAL SALES VALUES
# ============================================================

def get_actuals(panel, windows, horizon):
    return np.stack([
        panel.sales[s, t:t + horizon]
        for s, t in windows
    ]).astype(float)


# ============================================================
# 3. LOAD QUANTILE PREDICTIONS
# ============================================================

def get_quantiles(model, panel, windows, cov, model_name):

    _, q_pred = model.predict(
        panel,
        windows,
        cov,
        with_quantiles=True,
    )

    q_pred = np.asarray(q_pred)

    # Hybrid output:
    # Channel 0 = Mean
    # Channel 1 = Q10
    # Channel 2 = Q50
    # Channel 3 = Q90
    if model_name == "mariod_v2_hybrid":
        q_pred = q_pred[..., 1:4]

    if q_pred.ndim != 3 or q_pred.shape[-1] != 3:
        raise ValueError(
            f"Unexpected quantile output shape: {q_pred.shape}"
        )

    lower = q_pred[..., 0]
    upper = q_pred[..., 2]

    if not np.all(np.isfinite(q_pred)):
        raise ValueError(
            "Non-finite quantile predictions detected."
        )

    if np.any(lower > upper):
        raise ValueError(
            "Invalid quantile ordering detected."
        )

    return lower, upper


# ============================================================
# 4. INTERVAL EVALUATION METRICS
# ============================================================

def interval_metrics(y, lower, upper, alpha=0.2):

    y = np.asarray(y).reshape(-1)
    lower = np.asarray(lower).reshape(-1)
    upper = np.asarray(upper).reshape(-1)

    covered = (y >= lower) & (y <= upper)

    width = upper - lower

    interval_score = (
        width
        + (2 / alpha) * np.maximum(lower - y, 0)
        + (2 / alpha) * np.maximum(y - upper, 0)
    )

    return {
        "coverage": float(np.mean(covered)),
        "width": float(np.mean(width)),
        "interval_score": float(np.mean(interval_score)),
        "n_observations": int(len(y)),
    }


# ============================================================
# 5. ADAPTIVE CONFORMAL PREDICTION
#    WITH DELAYED FEEDBACK
# ============================================================

def make_adaptive_intervals(
    y_test,
    q10,
    q90,
    windows,
    calibration_scores,
    alpha_initial,
    gamma,
    min_alpha,
    max_alpha,
):

    n, horizon = y_test.shape

    lower_adaptive = np.zeros(
        (n, horizon),
        dtype=float,
    )

    upper_adaptive = np.zeros(
        (n, horizon),
        dtype=float,
    )

    # Separate adaptive alpha for each forecast horizon.
    alpha_state = np.full(
        horizon,
        alpha_initial,
        dtype=float,
    )

    # Group forecast rows by forecast origin.
    origins = {}

    for row, (series_id, origin) in enumerate(windows):
        origins.setdefault(int(origin), []).append(row)

    # Outcomes waiting to become observable.
    pending = {}

    first_day = min(origins)
    last_day = max(origins) + horizon - 1

    # Process every calendar day.
    for current_day in range(first_day, last_day + 1):

        # ----------------------------------------------------
        # A. ISSUE FORECASTS
        # ----------------------------------------------------

        rows = origins.get(current_day, [])

        for row in rows:

            for h in range(horizon):

                # Use only the alpha state available now.
                correction = conformal_quantile(
                    calibration_scores[:, h],
                    alpha=float(alpha_state[h]),
                )

                lower_adaptive[row, h] = (
                    q10[row, h] - correction
                )

                upper_adaptive[row, h] = (
                    q90[row, h] + correction
                )

                # Target day for this forecast horizon.
                # h=0 corresponds to origin day.
                target_date = current_day + h

                pending.setdefault(
                    target_date, []
                ).append((row, h))

        # ----------------------------------------------------
        # B. REVEAL OUTCOMES DUE TODAY
        # ----------------------------------------------------

        due = pending.pop(current_day, [])

        if due:

            outcomes_by_horizon = {}

            for row, h in due:

                covered = (
                    y_test[row, h] >= lower_adaptive[row, h]
                    and y_test[row, h] <= upper_adaptive[row, h]
                )

                miss = 0.0 if covered else 1.0

                outcomes_by_horizon.setdefault(
                    h, []
                ).append(miss)

            # ------------------------------------------------
            # C. UPDATE ADAPTIVE ALPHA
            # ------------------------------------------------

            for h, miss_values in outcomes_by_horizon.items():

                miss_rate = float(
                    np.mean(miss_values)
                )

                alpha_state[h] += gamma * (
                    alpha_initial - miss_rate
                )

                alpha_state[h] = np.clip(
                    alpha_state[h],
                    min_alpha,
                    max_alpha,
                )

    return lower_adaptive, upper_adaptive


# ============================================================
# 6. CHECKPOINT PATH
# ============================================================

def checkpoint_path(model_name, seed):

    if model_name == "mariod_v2_quantile":

        return Path(
            f"checkpoints/"
            f"mariod_v2_quantile_phase5_val_final_seed{seed}.pt"
        )

    elif model_name == "mariod_v2_hybrid":

        return Path(
            f"checkpoints/"
            f"mariod_v2_hybrid_phase5_seed{seed}.pt"
        )

    else:
        raise ValueError(
            f"Unsupported model: {model_name}"
        )


# ============================================================
# 7. RUN ONE EXPERIMENT
# ============================================================

def run_one(
    cfg,
    model_name,
    seed,
    scenario,
):

    print("\n" + "=" * 60)
    print(
        f"Model: {model_name} | "
        f"Seed: {seed} | "
        f"Scenario: {scenario}"
    )
    print("=" * 60)

    # Load dataset panel.
    panel = get_panel(
        cfg,
        rebuild=False,
    )

    horizon = cfg["data"]["horizon"]
    history = cfg["data"]["in_len"]
    stride = cfg["data"]["eval_stride"]

    # Create calibration and test windows.
    cal_windows = make_windows(
        panel,
        "cal",
        history,
        horizon,
        stride,
    )

    test_windows = make_windows(
        panel,
        "test",
        history,
        horizon,
        stride,
    )

    print("Calibration windows:", len(cal_windows))
    print("Test windows:", len(test_windows))

    # Actual sales values.
    y_cal = get_actuals(
        panel,
        cal_windows,
        horizon,
    )

    y_test = get_actuals(
        panel,
        test_windows,
        horizon,
    )

    # Build scenario-specific degraded covariates.
    # The same scenario is applied to calibration and test.
    degraded = build_degraded_sets(
        panel.cov_scaled,
        cfg,
        [scenario],
    )

    cov = degraded[scenario]

    # Build model architecture.
    n_cov = panel.cov_scaled.shape[-1]
    n_cal = panel.cal.shape[-1]

    model = build_forecaster(
        model_name,
        cfg,
        n_cov,
        n_cal,
        seed=seed,
    )

    # Load existing Phase 5 checkpoint.
    ckpt = checkpoint_path(
        model_name,
        seed,
    )

    if not ckpt.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {ckpt}"
        )

    print("Loading checkpoint:", ckpt)

    state = torch.load(
        ckpt,
        map_location=model.dev,
        weights_only=True,
    )

    model.net.load_state_dict(
        state,
        strict=True,
    )

    model.net.eval()

    # --------------------------------------------------------
    # CALIBRATION PREDICTIONS
    # --------------------------------------------------------

    print("Generating calibration predictions...")

    cal_lower, cal_upper = get_quantiles(
        model,
        panel,
        cal_windows,
        cov,
        model_name,
    )

    # --------------------------------------------------------
    # TEST PREDICTIONS
    # --------------------------------------------------------

    print("Generating test predictions...")

    test_lower, test_upper = get_quantiles(
        model,
        panel,
        test_windows,
        cov,
        model_name,
    )

    # --------------------------------------------------------
    # CONFORMITY SCORES
    # --------------------------------------------------------

    scores = conformity_scores(
        y_cal,
        cal_lower,
        cal_upper,
    )

    phase6 = cfg["phase6"]

    alpha = float(phase6["alpha"])
    gamma = float(phase6["gamma"])

    # --------------------------------------------------------
    # METHOD 1: RAW QUANTILE INTERVALS
    # --------------------------------------------------------

    raw_lower = test_lower
    raw_upper = test_upper

    # --------------------------------------------------------
    # METHOD 2: STATIC CONFORMAL
    # --------------------------------------------------------

    static_corrections = np.array([
        conformal_quantile(
            scores[:, h],
            alpha=alpha,
        )
        for h in range(horizon)
    ])

    static_lower = (
        test_lower - static_corrections[None, :]
    )

    static_upper = (
        test_upper + static_corrections[None, :]
    )

    # --------------------------------------------------------
    # METHOD 3: ADAPTIVE CONFORMAL
    # --------------------------------------------------------

    print("Running adaptive conformal simulation...")

    adaptive_lower, adaptive_upper = make_adaptive_intervals(
        y_test=y_test,
        q10=test_lower,
        q90=test_upper,
        windows=test_windows,
        calibration_scores=scores,
        alpha_initial=alpha,
        gamma=gamma,
        min_alpha=float(phase6["min_alpha"]),
        max_alpha=float(phase6["max_alpha"]),
    )

    # --------------------------------------------------------
    # EVALUATE ALL METHODS
    # --------------------------------------------------------

    methods = {
        "raw": (
            raw_lower,
            raw_upper,
        ),

        "static_conformal": (
            static_lower,
            static_upper,
        ),

        "adaptive_conformal": (
            adaptive_lower,
            adaptive_upper,
        ),
    }

    results = []

    for method, (lower, upper) in methods.items():

        metrics = interval_metrics(
            y_test,
            lower,
            upper,
            alpha=alpha,
        )

        result = {
            "model": model_name,
            "seed": seed,
            "scenario": scenario,
            "method": method,
            **metrics,
        }

        results.append(result)

        print(
            f"{method}: "
            f"coverage={metrics['coverage']:.4f}, "
            f"width={metrics['width']:.4f}, "
            f"interval_score={metrics['interval_score']:.4f}"
        )

    return results


# ============================================================
# 8. MAIN FUNCTION
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description="Phase 6 Adaptive Conformal Prediction"
    )

    parser.add_argument(
        "--config",
        default="experiments/config_phase6.yaml",
    )

    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
    )

    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--scenarios",
        nargs="+",
        default=None,
    )

    parser.add_argument(
        "--tag",
        default="smoke",
    )

    args = parser.parse_args()

    cfg = load_config(
        args.config
    )

    models = (
        args.models
        if args.models is not None
        else cfg["phase6"]["models"]
    )

    seeds = (
        args.seeds
        if args.seeds is not None
        else cfg["phase6"]["seeds"]
    )

    scenarios = (
        args.scenarios
        if args.scenarios is not None
        else cfg["phase6"]["scenarios"]
    )

    all_results = []

    total = (
        len(models)
        * len(seeds)
        * len(scenarios)
    )

    completed = 0

    for model_name in models:

        for seed in seeds:

            for scenario in scenarios:

                result = run_one(
                    cfg,
                    model_name,
                    seed,
                    scenario,
                )

                all_results.extend(result)

                completed += 1

                print(
                    f"\nCompleted {completed}/{total} experiments."
                )

    if not all_results:
        raise RuntimeError(
            "No experiment results were generated."
        )

    # Save results.
    output_dir = Path(
        cfg["paths"]["results_dir"]
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_file = (
        output_dir / f"phase6_{args.tag}.csv"
    )

    with open(
        output_file,
        "w",
        newline="",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(all_results[0].keys()),
        )

        writer.writeheader()
        writer.writerows(all_results)

    print("\n" + "=" * 60)
    print("PHASE 6 RUN COMPLETED")
    print("=" * 60)

    print("Total experiments:", completed)
    print("Total result rows:", len(all_results))
    print("Results saved to:", output_file)


if __name__ == "__main__":
    main()
