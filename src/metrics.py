"""Evaluation metrics shared by the baseline and the models."""

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score

from features import CLASS_NAMES


def check_probabilities(proba):
    """Validate a predicted probability matrix.

    proba: array of shape (n_flights, 3), one column per class.
    Returns: the same array as float64, after checking shape and row sums.
    """
    proba = np.asarray(proba, dtype="float64")
    if proba.ndim != 2 or proba.shape[1] != len(CLASS_NAMES):
        raise ValueError(f"expected shape (n, {len(CLASS_NAMES)}), got {proba.shape}")
    if np.isnan(proba).any():
        raise ValueError("probabilities contain NaN")
    if not np.allclose(proba.sum(axis=1), 1, atol=1e-4):
        raise ValueError("probability rows do not sum to 1")
    return proba


def score(y, proba):
    """Compute the per-class and overall metrics for one set of predictions.

    y: array of true classes (0 on time, 1 delayed, 2 disrupted).
    proba: array of shape (n_flights, 3) with predicted probabilities.
    Returns: dict of metric name to value.
    """
    y = np.asarray(y)
    proba = check_probabilities(proba)
    out = {"flights": len(y), "log_loss": log_loss(y, proba, labels=[0, 1, 2])}
    for k, name in enumerate(CLASS_NAMES):
        is_k = (y == k).astype(int)
        out[f"{name}_share"] = is_k.mean()
        out[f"{name}_pr_auc"] = average_precision_score(is_k, proba[:, k])
        out[f"{name}_roc_auc"] = roc_auc_score(is_k, proba[:, k])
        out[f"{name}_mean_predicted"] = proba[:, k].mean()
    return out


def calibration_table(y, p, cls, bins=10):
    """Compare predicted and actual rates for one class, by predicted-probability decile.

    y: array of true classes.
    p: array of predicted probabilities for class cls.
    cls: class index whose calibration is checked.
    bins: number of quantile bins.
    Returns: DataFrame with flights, mean predicted and actual rate per bin.
    """
    df = pd.DataFrame({"p": p, "hit": (np.asarray(y) == cls).astype(int)})
    df["bin"] = pd.qcut(df["p"].rank(method="first"), bins, labels=False)
    return df.groupby("bin").agg(flights=("p", "size"), predicted=("p", "mean"),
                                 actual=("hit", "mean"))
