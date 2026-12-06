"""Thresholds, calibration and comparison tables for the webpage.

Headline outcome: "not on time" = delayed 15+ minutes, cancelled or diverted.
Its probability is 1 minus the on-time probability of each three-class model.
Second layer: the "disrupted" (cancelled or diverted) class on its own.

Thresholds are chosen on validation weeks only, then applied unchanged to the
2026 test flights.

Usage (from the repository root, after src/models.py):
    python src/evaluate.py

Writes results/evaluation.json, which the webpage charts read.
"""

import json
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

from features import DATA_DIR, ROOT

RESULTS_DIR = ROOT / "results"
MODELS = ["lightgbm", "logreg", "baseline"]


def load_predictions():
    """Load saved probabilities and add the combined "not on time" risk.

    Returns: DataFrame with one row per validation or test flight.
    """
    path = DATA_DIR / "predictions.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run src/models.py first.")
    p = pd.read_parquet(path)
    for m in MODELS:
        p[f"{m}_not_on_time"] = 1 - p[f"{m}_on_time"]
    p["is_not_on_time"] = p["target"] > 0
    p["is_disrupted"] = p["target"] == 2
    p["month"] = pd.to_datetime(p["FlightDate"]).dt.month
    return p


def best_f1_threshold(y, score):
    """Find the cutoff that maximizes F1 (balance of precision and recall).

    y: boolean array of true outcomes.
    score: array of predicted probabilities.
    Returns: dict with threshold and the precision, recall and F1 at it.
    """
    precision, recall, thresholds = precision_recall_curve(y, score)
    f1 = 2 * precision * recall / np.clip(precision + recall, 1e-12, None)
    i = int(np.nanargmax(f1[:-1]))
    return {"threshold": float(thresholds[i]), "precision": float(precision[i]),
            "recall": float(recall[i]), "f1": float(f1[i])}


def at_threshold(y, score, threshold):
    """Measure how a fixed cutoff performs.

    y: boolean array of true outcomes.
    score: array of predicted probabilities.
    threshold: flights at or above this probability are flagged.
    Returns: dict with flagged share, precision, recall and F1.
    """
    flagged = score >= threshold
    tp = (flagged & y).sum()
    precision = tp / max(flagged.sum(), 1)
    recall = tp / max(y.sum(), 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    return {"flagged_share": float(flagged.mean()), "precision": float(precision),
            "recall": float(recall), "f1": float(f1)}


def decile_table(y, score):
    """Actual outcome rate and mean prediction in each tenth of predicted risk.

    y: boolean array of true outcomes.
    score: array of predicted probabilities.
    Returns: list of dicts, decile 1 (safest) to 10 (riskiest).
    """
    df = pd.DataFrame({"y": y, "p": score})
    df["decile"] = pd.qcut(df["p"].rank(method="first"), 10, labels=False) + 1
    g = df.groupby("decile").agg(actual=("y", "mean"), predicted=("p", "mean"),
                                 flights=("y", "size"))
    return [{"decile": int(d), **{k: float(v) for k, v in row.items()}}
            for d, row in g.iterrows()]


def main():
    """Choose thresholds on validation and build every table the webpage shows.

    Returns: process exit code.
    """
    p = load_predictions()
    valid, test = p[p["split"] == "validation"], p[p["split"] == "test"]
    out = {"thresholds": {}, "test_at_threshold": {}, "deciles": {},
           "monthly": {}, "overall": {}}

    for outcome in ["not_on_time", "disrupted"]:
        yv = valid[f"is_{outcome}"].to_numpy()
        yt = test[f"is_{outcome}"].to_numpy()
        out["overall"][outcome] = {"validation": float(yv.mean()),
                                   "test": float(yt.mean())}
        for m in MODELS:
            key = f"{m}_{outcome}"
            chosen = best_f1_threshold(yv, valid[key].to_numpy())
            out["thresholds"][key] = chosen
            out["test_at_threshold"][key] = at_threshold(
                yt, test[key].to_numpy(), chosen["threshold"])
            out["deciles"][key] = decile_table(yt, test[key].to_numpy())

        monthly = test.groupby("month").agg(
            actual=(f"is_{outcome}", "mean"),
            **{m: (f"{m}_{outcome}", "mean") for m in MODELS})
        out["monthly"][outcome] = [{"month": int(mo), **{k: float(v) for k, v in r.items()}}
                                   for mo, r in monthly.iterrows()]

    with open(RESULTS_DIR / "evaluation.json", "w") as f:
        json.dump(out, f, indent=2)

    for outcome in ["not_on_time", "disrupted"]:
        print(f"\n{outcome}: share in test {out['overall'][outcome]['test']:.1%}")
        for m in MODELS:
            key = f"{m}_{outcome}"
            t, r = out["thresholds"][key], out["test_at_threshold"][key]
            d = out["deciles"][key]
            print(f"  {m:9s} threshold {t['threshold']:.3f} (validation F1 {t['f1']:.3f}) | "
                  f"test: flags {r['flagged_share']:.1%}, precision {r['precision']:.1%}, "
                  f"recall {r['recall']:.1%} | safest 10% {d[0]['actual']:.1%}, "
                  f"riskiest 10% {d[-1]['actual']:.1%}")
    print(f"\nSaved {RESULTS_DIR / 'evaluation.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
