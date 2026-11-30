"""Yield prediction metrics reported by PCSR-Net."""

import numpy as np


def rmse(pred, target):
    error = np.asarray(pred, dtype=np.float64) - np.asarray(target, dtype=np.float64)
    return float(np.sqrt(np.mean(error ** 2)))


def regression_metrics(pred, target, baseline):
    pred, target, baseline = (np.asarray(x, dtype=np.float64).ravel()
                              for x in (pred, target, baseline))
    if not (pred.shape == target.shape == baseline.shape):
        raise ValueError("Expected one prediction and baseline per target")

    model_rmse = rmse(pred, target)
    baseline_rmse = rmse(baseline, target)
    error = pred - target
    ss_total = np.sum((target - target.mean()) ** 2)
    corr = np.nan
    if len(target) >= 2 and pred.std() > 1e-12 and target.std() > 1e-12:
        corr = float(np.corrcoef(pred, target)[0, 1])

    return {
        "rmse_pcsr": model_rmse,
        "mae": float(np.mean(np.abs(error))),
        "corr": corr,
        "r2": float(1 - np.sum(error ** 2) / ss_total) if ss_total >= 1e-12 else np.nan,
        "rmse_baseline": baseline_rmse,
        "rmse_improvement_pct": 100 * (1 - model_rmse / baseline_rmse) if baseline_rmse else np.nan,
    }
