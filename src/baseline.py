"""Non-AI baseline: historical class shares for similar flights.

For each flight, the baseline looks up what share of past flights with the same
carrier, route, month and departure hour were on time, delayed or disrupted.
Small groups are unreliable, so each group's shares are blended with the next,
broader group (for example, the same carrier and route in any month), weighted
by how many past flights the group has. No model is fitted.

Usage (from the repository root):
    python src/baseline.py
"""

import json
import sys

import numpy as np
import pandas as pd

from features import CLASS_NAMES, ROOT, load_dataset
from metrics import score
from splits import MODEL_YEARS

RESULTS_DIR = ROOT / "results"

# From broadest to most specific. Each level is blended with the one before it.
LEVELS = [
    ["Reporting_Airline"],
    ["Reporting_Airline", "Origin"],
    ["Reporting_Airline", "route"],
    ["Reporting_Airline", "route", "Month"],
    ["Reporting_Airline", "route", "Month", "dep_hour"],
]
SMOOTHING = 50  # past flights needed for a group to count as much as its parent


def group_key(df, cols):
    """Combine several categorical columns into one integer key per flight.

    df: DataFrame with the given columns (categorical or integer).
    cols: list of column names.
    Returns: int64 numpy array; equal values mean the same group.
    """
    key = np.zeros(len(df), dtype="int64")
    for col in cols:
        values = df[col].cat.codes if isinstance(df[col].dtype, pd.CategoricalDtype) \
            else df[col]
        key = key * 100_000 + values.to_numpy().astype("int64")
    return key


def fit_lookup(train):
    """Compute class counts for every group at every level.

    train: DataFrame of past flights with the LEVELS columns and target.
    Returns: dict with the overall class shares and one count table per level.
    """
    y = train["target"].to_numpy()
    onehot = np.eye(3, dtype="int32")[y]
    tables = []
    for cols in LEVELS:
        key = group_key(train, cols)
        counts = pd.DataFrame(onehot).groupby(key).sum()
        tables.append(counts)
    return {"prior": onehot.mean(axis=0), "tables": tables}


def predict_lookup(lookup, df):
    """Predict class probabilities by blending group shares level by level.

    lookup: output of fit_lookup.
    df: DataFrame of flights to predict, with the LEVELS columns. Categories
        must match those of the training data (true when both come from one
        load_dataset call).
    Returns: array of shape (n_flights, 3) with probabilities.
    """
    proba = np.tile(lookup["prior"], (len(df), 1))
    for cols, counts in zip(LEVELS, lookup["tables"]):
        matched = counts.reindex(group_key(df, cols)).fillna(0).to_numpy()
        n = matched.sum(axis=1, keepdims=True)
        # Unseen groups (n = 0) keep the parent's estimate unchanged.
        proba = (matched + SMOOTHING * proba) / (n + SMOOTHING)
    return proba


def main():
    """Fit the lookup on training flights and score it on validation and test.

    Returns: process exit code.
    """
    df = load_dataset()
    df = df[df["Year"].isin(MODEL_YEARS) | (df["split"] == "test")]
    train = df[df["split"] == "train"]
    lookup = fit_lookup(train)

    results = {}
    for name, part in [("validation", df[df["split"] == "validation"]),
                       ("test", df[df["split"] == "test"]),
                       ("test_no_storms", df[(df["split"] == "test") & ~df["storm_day"]])]:
        proba = predict_lookup(lookup, part)
        results[name] = score(part["target"].to_numpy(), proba)

    table = pd.DataFrame(results).T
    cols = ["flights", "log_loss"] + [f"{c}_{m}" for c in CLASS_NAMES
                                      for m in ("share", "mean_predicted", "pr_auc", "roc_auc")]
    print(table[cols].round(4).T.to_string())

    RESULTS_DIR.mkdir(exist_ok=True)
    with open(RESULTS_DIR / "baseline_metrics.json", "w") as f:
        json.dump(results, f, indent=2, default=float)
    print(f"\nSaved {RESULTS_DIR / 'baseline_metrics.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
