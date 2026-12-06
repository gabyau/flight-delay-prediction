"""Measure how flights split across the three target classes.

Usage (from the repository root, after download_data.py):
    python src/class_balance.py

Writes results/class_balance.csv and prints a summary by period and month.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results"

CLASS_NAMES = {0: "on_time", 1: "delayed", 2: "disrupted"}


def load_flights(columns=None):
    """Load every saved month into one DataFrame.

    columns: list of columns to read, or None for all.
    Returns: DataFrame with one row per scheduled flight.
    """
    files = sorted(DATA_DIR.glob("flights_*.parquet"))
    if not files:
        raise FileNotFoundError(f"No data in {DATA_DIR}. Run src/download_data.py first.")
    return pd.concat((pd.read_parquet(f, columns=columns) for f in files),
                     ignore_index=True)


def make_target(df):
    """Assign each flight to on time (0), delayed 15+ (1) or disrupted (2).

    df: DataFrame with Cancelled, Diverted and ArrDel15 columns.
    Returns: integer Series of class labels; -1 marks rows that fit no class.
    """
    target = pd.Series(-1, index=df.index, dtype="int8")
    disrupted = (df["Cancelled"] == 1) | (df["Diverted"] == 1)
    target[disrupted] = 2
    operated = ~disrupted
    target[operated & (df["ArrDel15"] == 1)] = 1
    target[operated & (df["ArrDel15"] == 0)] = 0
    return target


def period_of(year, month):
    """Label a month with its role in the time split.

    year: Series of years.
    month: Series of months.
    Returns: Series with "train" (Jan-Sep 2025), "validation" (Oct-Dec 2025)
        or "test" (2026).
    """
    return pd.Series(
        np.select(
            [(year == 2025) & (month <= 9), year == 2025, year == 2026],
            ["train", "validation", "test"],
            default="other",
        ),
        index=year.index,
    )


def main():
    """Compute class shares overall, by split period and by month.

    Returns: process exit code.
    """
    df = load_flights(["Year", "Month", "ArrDel15", "Cancelled", "Diverted"])
    df["target"] = make_target(df)

    unlabeled = (df["target"] == -1).sum()
    print(f"Flights: {len(df):,}")
    print(f"Flights with no usable label (dropped): {unlabeled:,}")
    df = df[df["target"] >= 0].copy()
    df["class"] = df["target"].map(CLASS_NAMES)
    df["period"] = period_of(df["Year"], df["Month"])

    overall = df["class"].value_counts(normalize=True).rename("share")
    print("\nOverall share by class")
    print(overall.map("{:.1%}".format).to_string())

    by_period = pd.crosstab(df["period"], df["class"], normalize="index")
    by_period["flights"] = df["period"].value_counts()
    print("\nBy split period")
    print(by_period.loc[["train", "validation", "test"]].round(3).to_string())

    by_month = pd.crosstab([df["Year"], df["Month"]], df["class"], normalize="index")
    by_month["flights"] = df.groupby(["Year", "Month"]).size()
    print("\nBy month")
    print(by_month.round(3).to_string())

    RESULTS_DIR.mkdir(exist_ok=True)
    by_month.reset_index().to_csv(RESULTS_DIR / "class_balance.csv", index=False)
    print(f"\nSaved {RESULTS_DIR / 'class_balance.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
