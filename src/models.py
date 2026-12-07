"""Train and score the two ML models: LightGBM and multinomial logistic regression.

Both use the same booking-time features and the same splits as the baseline.
Neither uses class weights, so predicted probabilities stay comparable to real
frequencies; the rare "disrupted" class is handled later with a threshold.

Usage (from the repository root):
    python src/models.py                # year check, then both final models
    python src/models.py --skip-year-check

Outputs:
    results/model_metrics.json          metrics for every model and data slice
    results/year_check.json             does adding 2023 help? (validation only)
    data/processed/predictions.parquet  probabilities for validation and test flights
    data/processed/logreg.joblib        fitted logistic regression (for src/export_model.py)
"""

import argparse
import json
import sys
import time

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from baseline import fit_lookup, predict_lookup
from splits import MODEL_YEARS
from features import CONGESTION, USE_CONGESTION, CATEGORICAL, CLASS_NAMES, DATA_DIR, FEATURES, ROOT, load_dataset
from metrics import score

RESULTS_DIR = ROOT / "results"
SEED = 15561
TRAIN_SAMPLE = 6_000_000      # flights used to fit LightGBM
LOGREG_SAMPLE = 2_000_000     # logistic regression is slower on one-hot features
EARLY_STOP_SAMPLE = 1_000_000  # validation flights used to decide when to stop

LGB_PARAMS = {
    "objective": "multiclass",
    "num_class": 3,
    "learning_rate": 0.08,
    "num_leaves": 127,
    "min_data_in_leaf": 500,
    "feature_fraction": 0.9,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "cat_smooth": 50,
    "max_cat_threshold": 64,
    "num_threads": 4,
    "seed": SEED,
    "verbose": -1,
}


def sample(df, n, seed=SEED):
    """Draw a random sample of flights, or all of them if there are fewer.

    df: DataFrame of flights.
    n: maximum number of flights to keep.
    seed: random seed.
    Returns: DataFrame with at most n rows.
    """
    return df.sample(n=min(n, len(df)), random_state=seed)


def train_lightgbm(train, valid, features=None, params=None, max_rounds=2000):
    """Fit LightGBM, stopping when validation log loss stops improving.

    train: DataFrame of training flights with the features and target.
    valid: DataFrame of validation flights used only for early stopping.
    features: list of feature columns; defaults to FEATURES.
    params: dict of LightGBM settings that override LGB_PARAMS.
    max_rounds: upper limit on boosting rounds.
    Returns: fitted lightgbm.Booster.
    """
    features = FEATURES if features is None else features
    cats = [c for c in CATEGORICAL if c in features]
    dtrain = lgb.Dataset(train[features], train["target"],
                         categorical_feature=cats, free_raw_data=True)
    dvalid = lgb.Dataset(valid[features], valid["target"], reference=dtrain)
    return lgb.train(
        {**LGB_PARAMS, **(params or {})}, dtrain, num_boost_round=max_rounds,
        valid_sets=[dvalid],
        callbacks=[lgb.early_stopping(30, verbose=False), lgb.log_evaluation(100)],
    )


def build_logreg():
    """Build the logistic regression pipeline.

    Categorical inputs (carrier, airports, route, month, weekday, hours, holiday
    distance) are one-hot encoded; categories seen fewer than 50 times in
    training are pooled, and unseen ones are ignored. Distance, scheduled
    duration and the congestion counts are log-scaled and standardized, with
    missing values filled by the training median.

    Returns: unfitted scikit-learn Pipeline.
    """
    onehot_cols = CATEGORICAL + ["Month", "DayOfWeek", "dep_hour", "arr_hour",
                                 "days_to_holiday"]
    numeric_cols = ["Distance", "CRSElapsedTime"] + (CONGESTION if USE_CONGESTION else [])
    pre = ColumnTransformer([
        ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                 min_frequency=50, dtype=np.float32), onehot_cols),
        ("numeric", make_pipeline(SimpleImputer(strategy="median"),
                                  FunctionTransformer(np.log1p),
                                  StandardScaler()), numeric_cols),
    ], sparse_threshold=1.0)
    model = LogisticRegression(C=1.0, max_iter=300, tol=1e-4)
    return make_pipeline(pre, model)


def as_logreg_input(df):
    """Prepare the columns logistic regression expects (categories as text).

    df: DataFrame with FEATURES.
    Returns: DataFrame with categorical columns as strings, numbers unchanged.
    """
    out = df[FEATURES].copy()
    for col in CATEGORICAL:
        out[col] = out[col].astype(str)
    return out


def evaluate_all(models, df):
    """Score every model on validation, test and test without storm days.

    models: dict of model name to a function that maps flights to probabilities.
    df: full dataset from load_dataset.
    Returns: tuple of (metrics dict, DataFrame of saved probabilities).
    """
    slices = {
        "validation": df["split"] == "validation",
        "test": df["split"] == "test",
        "test_no_storms": (df["split"] == "test") & ~df["storm_day"],
    }
    scored = df[slices["validation"] | slices["test"]]
    preds = scored[["FlightDate", "split", "storm_day", "target"]].copy()
    metrics = {}
    for name, predict in models.items():
        start = time.time()
        proba = predict(scored)
        for k, cls in enumerate(CLASS_NAMES):
            preds[f"{name}_{cls}"] = proba[:, k].astype("float32")
        for slice_name, mask in slices.items():
            rows = mask[scored.index].to_numpy()
            metrics.setdefault(slice_name, {})[name] = score(
                scored["target"].to_numpy()[rows], proba[rows])
        print(f"  scored {name} in {time.time() - start:.0f}s")
    return metrics, preds


def year_check(df):
    """Compare LightGBM trained on 2024-2025 vs 2023-2025, same sample size.

    df: full dataset from load_dataset.
    Returns: dict of validation metrics for each training window.
    """
    train_pool = df[df["split"] == "train"]
    valid = df[df["split"] == "validation"]
    stop = sample(valid, EARLY_STOP_SAMPLE, seed=SEED + 1)
    recent_valid = valid[valid["Year"] == 2025]
    n = 3_000_000
    out = {}
    for label, years in [("2024-2025", [2024, 2025]), ("2023-2025", [2023, 2024, 2025])]:
        train = sample(train_pool[train_pool["Year"].isin(years)], n)
        booster = train_lightgbm(train, stop)
        out[label] = {
            "rounds": booster.best_iteration,
            "all_validation_weeks": score(valid["target"].to_numpy(),
                                          booster.predict(valid[FEATURES])),
            "validation_weeks_2025": score(recent_valid["target"].to_numpy(),
                                           booster.predict(recent_valid[FEATURES])),
        }
        print(f"  {label}: validation log loss "
              f"{out[label]['all_validation_weeks']['log_loss']:.4f}, "
              f"2025 weeks {out[label]['validation_weeks_2025']['log_loss']:.4f}")
    return out


def main():
    """Run the year check, train both models, and save metrics and predictions.

    Returns: process exit code.
    """
    parser = argparse.ArgumentParser(description="Train and score the ML models.")
    parser.add_argument("--skip-year-check", action="store_true")
    args = parser.parse_args()

    print("Loading data...")
    df = load_dataset()
    RESULTS_DIR.mkdir(exist_ok=True)

    if not args.skip_year_check:
        print("Year check (does adding 2023 help?)")
        check = year_check(df)
        with open(RESULTS_DIR / "year_check.json", "w") as f:
            json.dump(check, f, indent=2, default=float)

    # Keep 2024-2025 for training and validation; the 2026 test set is unchanged.
    df = df[df["Year"].isin(MODEL_YEARS) | (df["split"] == "test")]
    train_pool = df[df["split"] == "train"]
    stop = sample(df[df["split"] == "validation"], EARLY_STOP_SAMPLE, seed=SEED + 1)

    print("Baseline (lookup table)...")
    lookup = fit_lookup(train_pool)

    print(f"LightGBM on {min(TRAIN_SAMPLE, len(train_pool)):,} flights...")
    start = time.time()
    booster = train_lightgbm(sample(train_pool, TRAIN_SAMPLE), stop)
    print(f"  {booster.best_iteration} rounds, {time.time() - start:.0f}s")
    booster.save_model(str(DATA_DIR / "lightgbm_model.txt"))

    print(f"Logistic regression on {min(LOGREG_SAMPLE, len(train_pool)):,} flights...")
    start = time.time()
    lr_train = sample(train_pool, LOGREG_SAMPLE, seed=SEED + 2)
    logreg = build_logreg().fit(as_logreg_input(lr_train), lr_train["target"])
    joblib.dump(logreg, DATA_DIR / "logreg.joblib")
    print(f"  {time.time() - start:.0f}s")

    models = {
        "baseline": lambda d: predict_lookup(lookup, d),
        "lightgbm": lambda d: booster.predict(d[FEATURES],
                                              num_iteration=booster.best_iteration),
        "logreg": lambda d: logreg.predict_proba(as_logreg_input(d)),
    }
    print("Scoring...")
    metrics, preds = evaluate_all(models, df)
    metrics["lightgbm_rounds"] = booster.best_iteration
    metrics["feature_importance_gain"] = dict(zip(
        booster.feature_name(),
        booster.feature_importance(importance_type="gain").round(0).tolist()))

    with open(RESULTS_DIR / "model_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2, default=float)
    preds.to_parquet(DATA_DIR / "predictions.parquet", index=False)

    for slice_name in ["validation", "test", "test_no_storms"]:
        table = pd.DataFrame(metrics[slice_name])
        rows = ["log_loss"] + [f"{c}_{m}" for c in CLASS_NAMES
                               for m in ("share", "mean_predicted", "pr_auc", "roc_auc")]
        print(f"\n{slice_name}")
        print(table.loc[rows].round(4).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
