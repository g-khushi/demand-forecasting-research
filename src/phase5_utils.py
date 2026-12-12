
"""Utilities for Phase 5 probabilistic forecasting."""

import numpy as np
import torch
import torch.nn.functional as F


def pinball_loss_torch(predictions, target, quantiles):
    """Mean pinball loss for predictions [B,H,Q] and target [B,H]."""
    q = torch.as_tensor(
        quantiles,
        dtype=predictions.dtype,
        device=predictions.device,
    ).view(1, 1, -1)

    error = target.unsqueeze(-1) - predictions
    return torch.maximum(q * error, (q - 1.0) * error).mean()


def calculate_loss_scales(mse_values, pinball_values, epsilon=1e-8):
    """Calculate positive reference scales from training-only loss values."""
    mse_scale = max(float(np.mean(mse_values)), epsilon)
    pinball_scale = max(float(np.mean(pinball_values)), epsilon)

    return {
        "mse_scale": mse_scale,
        "quantile_scale": pinball_scale,
    }


def hybrid_loss(
    mean_prediction,
    quantile_predictions,
    target,
    quantiles,
    lambda_mse,
    mse_scale,
    quantile_scale,
):
    """Normalized joint point and quantile objective."""
    mse = F.mse_loss(mean_prediction, target)

    qloss = pinball_loss_torch(
        quantile_predictions,
        target,
        quantiles,
    )

    return (
        lambda_mse * mse / mse_scale
        + (1.0 - lambda_mse) * qloss / quantile_scale
    )


def extract_forecast_outputs(output, mode):
    """Separate point and quantile predictions."""
    if mode == "mse":
        return output, None

    if mode == "quantile":
        return output[..., 1], output

    if mode == "hybrid":
        return output[..., 0], output[..., 1:4]

    raise ValueError(f"Unknown Phase 5 mode: {mode}")


def validate_quantile_order(quantiles, tolerance=1e-7):
    """Check Q10 <= Q50 <= Q90."""
    q10 = quantiles[..., 0]
    q50 = quantiles[..., 1]
    q90 = quantiles[..., 2]

    return bool(
        torch.all(q10 <= q50 + tolerance)
        and torch.all(q50 <= q90 + tolerance)
    )


def select_lambda(results):
    """
    Select lambda using validation results.

    Each result must contain:
      lambda_mse, normalized_point_score, normalized_quantile_score.

    The selection criterion is the equally weighted average of
    normalized point and quantile validation scores.
    """
    if not results:
        raise ValueError("No lambda validation results supplied.")

    best = min(
        results,
        key=lambda r: (
            0.5 * r["normalized_point_score"]
            + 0.5 * r["normalized_quantile_score"]
        ),
    )

    return float(best["lambda_mse"])


def calibrate_training_loss_scales(
    panel,
    train_windows,
    in_len,
    horizon,
    quantiles=(0.1, 0.5, 0.9),
    epsilon=1e-8,
):
    """
    Calculate fixed loss scales using training windows only.

    Reference forecast: repeat the last observed standardized
    sales value across the complete forecast horizon.
    """

    s = train_windows[:, 0]
    t = train_windows[:, 1]

    # Actual training targets: [N, H]
    target = np.stack([
        panel.y_scaled[series, start:start + horizon]
        for series, start in train_windows
    ])

    # Last-observation reference forecast: [N, H]
    last_values = panel.y_scaled[s, t - 1]
    reference = np.repeat(
        last_values[:, None],
        horizon,
        axis=1,
    )

    # Reference MSE
    mse_scale = float(np.mean((reference - target) ** 2))

    # Repeat the same reference forecast for all quantiles: [N,H,Q]
    q = np.asarray(quantiles, dtype=np.float64).reshape(1, 1, -1)
    q_reference = np.repeat(
        reference[..., None],
        len(quantiles),
        axis=-1,
    )

    error = target[..., None] - q_reference

    pinball = np.maximum(
        q * error,
        (q - 1.0) * error,
    )

    quantile_scale = float(np.mean(pinball))

    return {
        "mse_scale": max(mse_scale, epsilon),
        "quantile_scale": max(quantile_scale, epsilon),
        "reference_method": "last_observation",
        "n_training_windows": int(len(train_windows)),
    }

