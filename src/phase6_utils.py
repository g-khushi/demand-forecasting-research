
"""Phase 6 utilities: static and adaptive conformal prediction."""

import numpy as np


def conformity_scores(y_true, lower, upper):
    """
    Calculate nonconformity scores.

    All inputs must have shape [N, H].
    """
    y_true = np.asarray(y_true, dtype=float)
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)

    if not (y_true.shape == lower.shape == upper.shape):
        raise ValueError("y_true, lower and upper must have identical shapes.")

    if not (
        np.isfinite(y_true).all()
        and np.isfinite(lower).all()
        and np.isfinite(upper).all()
    ):
        raise ValueError("Inputs must contain only finite values.")

    if np.any(lower > upper):
        raise ValueError("Lower interval bounds cannot exceed upper bounds.")

    return np.maximum(
        np.maximum(lower - y_true, y_true - upper),
        0.0
    )


def conformal_quantile(scores, alpha=0.20):
    """
    Calculate the finite-sample corrected conformal quantile.

    Uses the 'higher' order statistic.
    """
    scores = np.asarray(scores, dtype=float).reshape(-1)

    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1.")

    if len(scores) == 0:
        raise ValueError("At least one calibration score is required.")

    if not np.isfinite(scores).all():
        raise ValueError("Scores must contain only finite values.")

    n = len(scores)
    k = int(np.ceil((n + 1) * (1 - alpha)))

    if k > n:
        return float("inf")

    return float(np.partition(scores, k - 1)[k - 1])


def calibrate_by_horizon(y_true, lower, upper, alpha=0.20):
    """
    Calculate one calibration correction per forecast lead.

    Inputs have shape [N, H].
    Returns:
        corrections: [H]
        calibration_scores: [N, H]
    """
    scores = conformity_scores(y_true, lower, upper)

    corrections = np.array([
        conformal_quantile(scores[:, h], alpha)
        for h in range(scores.shape[1])
    ])

    return corrections, scores


def apply_conformal(lower, upper, corrections):
    """
    Expand prediction intervals using horizon-specific corrections.
    """
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)
    corrections = np.asarray(corrections, dtype=float)

    if lower.shape != upper.shape:
        raise ValueError("lower and upper must have identical shapes.")

    if lower.ndim != 2 or corrections.shape != (lower.shape[1],):
        raise ValueError("Expected bounds [N,H] and corrections [H].")

    return (
        lower - corrections[None, :],
        upper + corrections[None, :]
    )


def update_adaptive_alpha(alpha, covered, gamma=0.01,
                          target_miscoverage=0.20,
                          min_alpha=0.01,
                          max_alpha=0.99):
    """
    ACI update after the corresponding actual observation is available.

    covered=True means the observation was inside the interval.
    """
    if not 0 < min_alpha <= alpha <= max_alpha < 1:
        raise ValueError("Invalid alpha or alpha bounds.")

    if gamma <= 0:
        raise ValueError("gamma must be positive.")

    error = 0.0 if covered else 1.0

    return float(np.clip(
        alpha + gamma * (target_miscoverage - error),
        min_alpha,
        max_alpha
    ))


def interval_metrics(y_true, lower, upper):
    """Calculate empirical coverage and average interval width."""
    y_true = np.asarray(y_true, dtype=float)
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)

    if not (y_true.shape == lower.shape == upper.shape):
        raise ValueError("All inputs must have identical shapes.")

    covered = (y_true >= lower) & (y_true <= upper)

    return {
        "coverage": float(np.mean(covered)),
        "width": float(np.mean(upper - lower)),
        "n_observations": int(y_true.size)
    }
