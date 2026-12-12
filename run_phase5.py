"""Phase 5: Joint point and multi-quantile forecasting experiments."""

from __future__ import annotations

import argparse
import copy
import json
import os
import shutil
import time

import numpy as np
import pandas as pd
import torch
import yaml

from src.dataset import make_windows, iter_batches
from src.degradation import build_degraded_sets
from src.metrics import (
    compute_all,
    pinball_loss,
    interval_coverage,
    interval_width,
    interval_score,
)
from src.phase5_utils import (
    calibrate_training_loss_scales,
    pinball_loss_torch,
    select_lambda,
)
from models import build_forecaster
from run_baselines import get_panel


PHASE5_MODELS = {
    "mse": "mariod_v2_mse",
    "quantile": "mariod_v2_quantile",
    "hybrid": "mariod_v2_hybrid",
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run Phase 5 probabilistic forecasting experiments."
    )

    parser.add_argument(
        "--config",
        default="experiments/config_phase5.yaml",
    )

    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=[0],
    )

    parser.add_argument(
        "--split",
        choices=["val", "test"],
        default="val",
    )

    parser.add_argument(
        "--final",
        action="store_true",
        help="Required before evaluating the test split.",
    )

    parser.add_argument("--epochs", type=int)
    parser.add_argument("--n_series", type=int)
    parser.add_argument("--raw_dir")
    parser.add_argument("--tag", default="pilot")
    parser.add_argument("--scenarios", nargs="+", default=None)

    return parser.parse_args()


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def validation_scores(
    model,
    panel,
    windows,
    mse_scale,
    quantile_scale,
    quantiles,
):
    """
    Calculate normalized point and quantile validation losses.

    Predictions and targets remain in standardized log-sales space.
    No test or calibration data are used.
    """

    model.net.eval()

    total_mse = 0.0
    total_pinball = 0.0
    total_windows = 0

    with torch.no_grad():
        for idx in iter_batches(len(windows), 1024, False):

            batch = model._batch(
                panel,
                windows,
                panel.cov_scaled,
                idx,
            )

            output = model.net(batch)
            target = batch["target"]

            mean_prediction = output[..., 0]
            quantile_predictions = output[..., 1:4]

            mse_sum = torch.nn.functional.mse_loss(
                mean_prediction,
                target,
                reduction="sum",
            )

            q = torch.as_tensor(
                quantiles,
                dtype=output.dtype,
                device=output.device,
            ).view(1, 1, -1)

            error = (
                target.unsqueeze(-1) - quantile_predictions
            )

            pinball_sum = torch.maximum(
                q * error,
                (q - 1.0) * error,
            ).sum()

            total_mse += mse_sum.item()
            total_pinball += pinball_sum.item()
            total_windows += len(idx)

    denominator = total_windows * model.H

    mse_value = total_mse / denominator
    pinball_value = (
        total_pinball / (denominator * len(quantiles))
    )

    normalized_point = mse_value / mse_scale
    normalized_quantile = pinball_value / quantile_scale

    return {
        "validation_mse": float(mse_value),
        "validation_pinball": float(pinball_value),
        "normalized_point_score": float(normalized_point),
        "normalized_quantile_score": float(normalized_quantile),
        "combined_score": float(
            0.5 * normalized_point
            + 0.5 * normalized_quantile
        ),
    }


def tune_lambda(
    cfg,
    panel,
    train_windows,
    val_windows,
    seed,
    scales,
):
    """Train candidate hybrid models and select lambda on validation."""

    candidates = cfg["phase5"]["lambda_candidates"]
    quantiles = cfg["models"]["quantiles"]

    candidate_results = []
    best_model = None
    best_score = float("inf")
    best_lambda = None

    print("\n" + "=" * 65)
    print(f"LAMBDA TUNING | SEED {seed}")
    print("=" * 65)

    for lambda_value in candidates:

        print(
            f"\nTraining hybrid candidate: "
            f"lambda_mse={lambda_value}",
            flush=True,
        )

        set_seed(seed)

        cfg["models"]["lambda_mse"] = float(lambda_value)

        model = build_forecaster(
            PHASE5_MODELS["hybrid"],
            cfg,
            panel.cov_scaled.shape[-1],
            panel.cal.shape[-1],
            seed,
        )

        artifact_tag = (
            f"phase5_lambda_{lambda_value}_seed{seed}"
        )

        candidate_start = time.time()

        model.fit(
            panel,
            train_windows,
            val_windows,
            save_ckpt=False,
            artifact_tag=artifact_tag,
        )

        model._phase5_fit_seconds = time.time() - candidate_start

        scores = validation_scores(
            model,
            panel,
            val_windows,
            scales["mse_scale"],
            scales["quantile_scale"],
            quantiles,
        )

        result = {
            "lambda_mse": float(lambda_value),
            **scores,
        }

        candidate_results.append(result)

        print(
            f"  Point score: {scores['normalized_point_score']:.6f}"
        )
        print(
            f"  Quantile score: {scores['normalized_quantile_score']:.6f}"
        )
        print(
            f"  Combined score: {scores['combined_score']:.6f}"
        )

        if scores["combined_score"] < best_score:
            best_score = scores["combined_score"]
            best_lambda = float(lambda_value)
            best_model = model

    selected = select_lambda(candidate_results)

    if best_model is None or selected != best_lambda:
        raise RuntimeError(
            "Lambda selection and retained candidate do not match."
        )

    print("\nSelected lambda:", selected)

    return best_model, selected, candidate_results


def save_selected_hybrid(
    model,
    cfg,
    seed,
    selected_lambda,
):
    """Save the selected candidate under the final hybrid checkpoint name."""

    os.makedirs(cfg["paths"]["ckpt_dir"], exist_ok=True)

    checkpoint_path = os.path.join(
        cfg["paths"]["ckpt_dir"],
        f"mariod_v2_hybrid_phase5_seed{seed}.pt",
    )

    torch.save(model.net.state_dict(), checkpoint_path)

    return checkpoint_path


def evaluate_model(
    model,
    model_name,
    panel,
    windows,
    y_true,
    scenarios,
    seed,
    split,
    fit_seconds,
    quantiles,
):
    """Evaluate a trained model on each requested degradation scenario."""

    rows = []

    for scenario_name, cov in scenarios.items():

        prediction_output = model.predict(
            panel,
            windows,
            cov,
            with_quantiles=True,
        )

        if isinstance(prediction_output, tuple):
            point_prediction, quantile_prediction = prediction_output
        else:
            point_prediction = prediction_output
            quantile_prediction = None

        row = {
            "model": model_name,
            "scenario": scenario_name,
            "seed": seed,
            "split": split,
            "fit_seconds": round(fit_seconds, 2),
            **compute_all(y_true, point_prediction),
        }

        if quantile_prediction is not None:

            # Hybrid output is [Mean, Q10, Q50, Q90].
            # Quantile-only output is [Q10, Q50, Q90].
            if model_name == PHASE5_MODELS["hybrid"]:
                q_pred = quantile_prediction[..., 1:4]
            else:
                q_pred = quantile_prediction

            if q_pred.shape[-1] != 3:
                raise ValueError(
                    f"Expected three quantile channels, got {q_pred.shape}"
                )

            ordered = bool(
                np.all(q_pred[..., 0] <= q_pred[..., 1] + 1e-7)
                and np.all(q_pred[..., 1] <= q_pred[..., 2] + 1e-7)
            )

            row.update({
                "pinball": pinball_loss(
                    y_true,
                    q_pred,
                    quantiles,
                ),
                "coverage80": interval_coverage(
                    y_true,
                    q_pred[..., 0],
                    q_pred[..., 2],
                ),
                "width80": interval_width(
                    q_pred[..., 0],
                    q_pred[..., 2],
                ),
                "interval_score80": interval_score(
                    y_true,
                    q_pred[..., 0],
                    q_pred[..., 2],
                    alpha=0.2,
                ),
                "quantile_order_valid": ordered,
            })

        rows.append(row)

        print(
            f"  {scenario_name:<13} "
            f"WAPE={row['WAPE']:.4f} "
            f"RMSE={row['RMSE']:.4f}",
            flush=True,
        )

    return rows


def write_report(
    path,
    cfg,
    split,
    seeds,
    scales_by_seed,
    lambda_results,
    results,
):
    """Write a reproducible Phase 5 experiment report."""

    lines = [
        "# Phase 5: Joint Point and Multi-Quantile Forecasting",
        "",
        f"- Evaluation split: `{split}`",
        f"- Seeds: `{seeds}`",
        f"- Number of series: `{cfg['data']['n_series']}`",
        f"- Input history: `{cfg['data']['in_len']}` days",
        f"- Forecast horizon: `{cfg['data']['horizon']}` days",
        f"- Quantiles: `{cfg['models']['quantiles']}`",
        "",
        "## Training loss scales",
        "",
    ]

    for seed, scales in scales_by_seed.items():
        lines.extend([
            f"### Seed {seed}",
            "",
            f"- MSE scale: `{scales['mse_scale']:.8f}`",
            f"- Quantile scale: `{scales['quantile_scale']:.8f}`",
            f"- Reference method: `{scales['reference_method']}`",
            f"- Training windows: `{scales['n_training_windows']}`",
            "",
        ])

    lines.extend([
        "## Lambda selection",
        "",
        "| Seed | Selected lambda |",
        "|---:|---:|",
    ])

    for seed, selected in lambda_results.items():
        lines.append(f"| {seed} | {selected:.3f} |")

    lines.extend([
        "",
        "## Evaluation summary",
        "",
        "Metrics are calculated on original unit-sales scale. "
        "MSE-only does not produce quantile intervals.",
        "",
    ])

    if not results.empty:
        summary = (
            results.groupby(["model", "scenario"])
            [["WAPE", "MAE", "RMSE", "pinball",
              "coverage80", "width80", "interval_score80"]]
            .mean()
            .round(4)
        )

        lines.append(summary.to_markdown())

    lines.extend([
        "",
        "## Methodological notes",
        "",
        "- Loss scales are calculated from training windows only.",
        "- Lambda selection uses validation losses only.",
        "- The calibration split is reserved for Phase 6.",
        "- The test split is not used for model selection.",
        "- Quantile-only point forecasts use Q50.",
        "- Hybrid point forecasts use the Mean output.",
        "- MSE-only has no trained quantile heads.",
        "- Results are empirical and do not establish "
        "distribution-free coverage guarantees.",
        "",
    ])

    with open(path, "w") as file:
        file.write("\n".join(lines))


def main():

    args = parse_args()

    if args.split == "test" and not args.final:
        raise SystemExit(
            "Test evaluation requires --final. "
            "Use validation for model selection."
        )

    cfg = yaml.safe_load(open(args.config))

    if args.epochs:
        cfg["train"]["epochs"] = args.epochs

    if args.n_series:
        cfg["data"]["n_series"] = args.n_series

    if args.raw_dir:
        cfg["paths"]["raw_dir"] = args.raw_dir

    os.makedirs(cfg["paths"]["results_dir"], exist_ok=True)
    os.makedirs(cfg["paths"]["ckpt_dir"], exist_ok=True)

    panel = get_panel(cfg)

    data_cfg = cfg["data"]
    L = data_cfg["in_len"]
    H = data_cfg["horizon"]

    train_windows = make_windows(
        panel, "train", L, H, data_cfg["train_stride"]
    )

    val_windows = make_windows(
        panel, "val", L, H, data_cfg["eval_stride"]
    )

    if args.split == "val":
        eval_windows = val_windows
    else:
        eval_windows = make_windows(
            panel, "test", L, H, data_cfg["eval_stride"]
        )

    y_true = np.stack([
        panel.sales[s, t:t + H]
        for s, t in eval_windows
    ])

    scenarios = build_degraded_sets(
        panel.cov_scaled,
        cfg,
        args.scenarios,
    )

    quantiles = cfg["models"]["quantiles"]
    tag = args.tag or "phase5"

    print("\nPHASE 5 EXPERIMENT")
    print("-" * 60)
    print("Series:", panel.n_series)
    print("Training windows:", len(train_windows))
    print("Validation windows:", len(val_windows))
    print("Evaluation windows:", len(eval_windows))
    print("Scenarios:", len(scenarios))
    print("Seeds:", args.seeds)
    print("Split:", args.split)

    all_rows = []
    scales_by_seed = {}
    lambda_results = {}

    for seed in args.seeds:

        print("\n" + "#" * 65)
        print(f"PHASE 5 | SEED {seed}")
        print("#" * 65)

        set_seed(seed)

        # --------------------------------------------------
        # 1. Calculate loss scales from training data only.
        # --------------------------------------------------

        scales = calibrate_training_loss_scales(
            panel,
            train_windows,
            L,
            H,
            quantiles=quantiles,
            epsilon=cfg["phase5"]["scale_epsilon"],
        )

        scales_by_seed[seed] = scales

        cfg["models"]["mse_scale"] = scales["mse_scale"]
        cfg["models"]["quantile_scale"] = scales["quantile_scale"]

        print("\nTraining loss scales:")
        print(json.dumps(scales, indent=2))

        # --------------------------------------------------
        # 2. Tune lambda using validation data.
        # --------------------------------------------------

        hybrid_model, selected_lambda, candidate_results = tune_lambda(
            cfg,
            panel,
            train_windows,
            val_windows,
            seed,
            scales,
        )

        # Restore the selected lambda in the final experiment configuration.
        cfg["models"]["lambda_mse"] = float(selected_lambda)

        lambda_results[seed] = selected_lambda

        lambda_path = os.path.join(
            cfg["paths"]["results_dir"],
            f"phase5_lambda_candidates_seed{seed}_{tag}.csv",
        )

        pd.DataFrame(candidate_results).to_csv(
            lambda_path,
            index=False,
        )

        # Save the selected lambda and its training scales.
        selection_path = os.path.join(
            cfg["paths"]["results_dir"],
            f"phase5_selection_seed{seed}_{tag}.json",
        )

        with open(selection_path, "w") as file:
            json.dump({
                "seed": seed,
                "selected_lambda": selected_lambda,
                "loss_scales": scales,
                "candidate_results": candidate_results,
            }, file, indent=2)

        # --------------------------------------------------
        # 3. Train final MSE-only and quantile-only models.
        # --------------------------------------------------

        final_models = {
            "hybrid": hybrid_model,
        }

        for mode in ("mse", "quantile"):

            model_name = PHASE5_MODELS[mode]

            print("\n" + "=" * 60)
            print(f"FINAL TRAINING: {model_name} | seed {seed}")
            print("=" * 60)

            set_seed(seed)

            model = build_forecaster(
                model_name,
                cfg,
                panel.cov_scaled.shape[-1],
                panel.cal.shape[-1],
                seed,
            )

            start = time.time()

            model.fit(
                panel,
                train_windows,
                val_windows,
                save_ckpt=True,
                artifact_tag=f"phase5_{args.split}_{tag}_seed{seed}",
            )

            fit_seconds = time.time() - start

            final_models[mode] = model

            model._phase5_fit_seconds = fit_seconds

        # --------------------------------------------------
        # 4. Save selected hybrid checkpoint.
        # --------------------------------------------------

        hybrid_model_name = PHASE5_MODELS["hybrid"]

        hybrid_checkpoint = save_selected_hybrid(
            hybrid_model,
            cfg,
            seed,
            selected_lambda,
        )

        # Training time was recorded during lambda tuning.
        # Keep that value for reporting. 

        print("\nSelected hybrid checkpoint:", hybrid_checkpoint)

        # --------------------------------------------------
        # 5. Evaluate all three final models.
        # --------------------------------------------------

        for mode in ("mse", "quantile", "hybrid"):

            model_name = PHASE5_MODELS[mode]
            model = final_models[mode]

            print("\n" + "=" * 60)
            print(f"EVALUATING {model_name} | seed {seed}")
            print("=" * 60)

            fit_seconds = getattr(
                model,
                "_phase5_fit_seconds",
                0.0,
            )

            rows = evaluate_model(
                model,
                model_name,
                panel,
                eval_windows,
                y_true,
                scenarios,
                seed,
                args.split,
                fit_seconds,
                quantiles,
            )

            all_rows.extend(rows)

            results_path = os.path.join(
                cfg["paths"]["results_dir"],
                f"phase5_{args.split}_{tag}.csv",
            )

            pd.DataFrame(all_rows).to_csv(
                results_path,
                index=False,
            )

    # ------------------------------------------------------
    # 6. Save final outputs.
    # ------------------------------------------------------

    results = pd.DataFrame(all_rows)

    results_path = os.path.join(
        cfg["paths"]["results_dir"],
        f"phase5_{args.split}_{tag}.csv",
    )

    results.to_csv(results_path, index=False)

    report_path = os.path.join(
        cfg["paths"]["results_dir"],
        f"PHASE5_REPORT_{args.split}_{tag}.md",
    )

    write_report(
        report_path,
        cfg,
        args.split,
        args.seeds,
        scales_by_seed,
        lambda_results,
        results,
    )

    os.makedirs("experiments", exist_ok=True)

    config_copy = (
        f"experiments/config_phase5_{args.split}_{tag}.yaml"
    )

    shutil.copy2(args.config, config_copy)

    run_info = {
        "split": args.split,
        "seeds": args.seeds,
        "tag": tag,
        "selected_lambdas": lambda_results,
        "n_series": panel.n_series,
        "n_train_windows": len(train_windows),
        "n_validation_windows": len(val_windows),
        "n_evaluation_windows": len(eval_windows),
        "scenarios": list(scenarios.keys()),
    }

    with open(
        f"experiments/run_phase5_{args.split}_{tag}.json",
        "w",
    ) as file:
        json.dump(run_info, file, indent=2)

    print("\n" + "=" * 65)
    print("PHASE 5 RUN COMPLETED")
    print("=" * 65)
    print("Results:", results_path)
    print("Report:", report_path)
    print("Selected lambdas:", lambda_results)

    if not results.empty:
        print("\nMean WAPE by model:")
        print(
            results.groupby("model")["WAPE"]
            .mean()
            .round(4)
            .to_string()
        )


if __name__ == "__main__":
    main()