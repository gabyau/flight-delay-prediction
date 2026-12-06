"""Compare LightGBM variants on validation weeks only (the test set is not used).

The first LightGBM run stopped improving after about 20 boosting rounds, a sign
of overfitting. Each variant below tests one suspected cause.

Usage (from the repository root):
    python src/tune.py

Writes results/tuning.json.
"""

import json
import sys

import numpy as np

import models
from features import FEATURES, load_dataset
from metrics import score

VARIANTS = {
    "A_original": {"features": FEATURES, "holiday_cap": 30, "params": {}},
    "B_holiday_cap_7": {"features": FEATURES, "holiday_cap": 7, "params": {}},
    "C_holiday_cap_7_no_route": {
        "features": [f for f in FEATURES if f != "route"], "holiday_cap": 7, "params": {}},
    "D_holiday_cap_7_regularized": {
        "features": FEATURES, "holiday_cap": 7,
        "params": {"learning_rate": 0.05, "min_data_in_leaf": 3000, "cat_l2": 30,
                   "cat_smooth": 200, "max_cat_threshold": 32, "lambda_l2": 10}},
    "E_no_route_regularized": {
        "features": [f for f in FEATURES if f != "route"], "holiday_cap": 7,
        "params": {"learning_rate": 0.05, "min_data_in_leaf": 3000, "cat_l2": 30,
                   "cat_smooth": 200, "max_cat_threshold": 32, "lambda_l2": 10}},
}


def main():
    """Train each variant on the same sample and score it on validation weeks.

    Returns: process exit code.
    """
    df = load_dataset()
    df = df[df["Year"].isin([2024, 2025])]
    train = models.sample(df[df["split"] == "train"], 3_000_000)
    valid = df[df["split"] == "validation"]
    stop = models.sample(valid, models.EARLY_STOP_SAMPLE, seed=models.SEED + 1)
    rest = valid.drop(stop.index).copy()  # validation flights not used for stopping
    train, stop = train.copy(), stop.copy()
    for part in (train, stop, rest):
        part["days_to_holiday_raw"] = part["days_to_holiday"]

    out = {}
    for name, v in VARIANTS.items():
        for part in (train, stop, rest):
            part["days_to_holiday"] = np.minimum(part["days_to_holiday_raw"],
                                                 v["holiday_cap"])
        booster = models.train_lightgbm(train, stop, v["features"], v["params"])
        proba = booster.predict(rest[v["features"]], num_iteration=booster.best_iteration)
        out[name] = {"rounds": booster.best_iteration,
                     **score(rest["target"].to_numpy(), proba)}
        r = out[name]
        print(f"{name:32s} rounds {r['rounds']:4d}  log loss {r['log_loss']:.4f}  "
              f"delayed PR-AUC {r['delayed_pr_auc']:.4f}  "
              f"disrupted PR-AUC {r['disrupted_pr_auc']:.4f}", flush=True)

    with open(models.RESULTS_DIR / "tuning.json", "w") as f:
        json.dump(out, f, indent=2, default=float)
    return 0


if __name__ == "__main__":
    sys.exit(main())
