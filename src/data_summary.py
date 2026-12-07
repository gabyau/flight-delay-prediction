"""Count flights per split and per excluded event, for the webpage.

Usage (from the repository root):
    python src/data_summary.py

Writes results/data_summary.json.
"""

import json
import sys

import pandas as pd

from class_balance import load_flights, make_target
from features import ROOT, load_dataset
from splits import EXCLUDED_EVENTS, MODEL_YEARS, in_window


def main():
    """Count flights in each split, excluded event and storm window.

    Returns: process exit code.
    """
    raw = load_flights(["FlightDate", "Year", "Reporting_Airline", "ArrDel15",
                        "Cancelled", "Diverted"])
    raw["target"] = make_target(raw)
    raw = raw[raw["Year"].isin(MODEL_YEARS)]
    events = []
    for start, end, carrier, reason in EXCLUDED_EVENTS:
        hit = in_window(raw["FlightDate"], start, end)
        if carrier is not None:
            hit &= raw["Reporting_Airline"].astype(str) == carrier
        if hit.any():
            events.append({"start": start, "end": end, "carrier": carrier,
                           "reason": reason, "flights": int(hit.sum())})

    df = load_dataset()
    df = df[df["Year"].isin(MODEL_YEARS) | (df["split"] == "test")]
    out = {
        "flights_by_split": {k: int(v) for k, v in df["split"].value_counts().items()
                             if v > 0},
        "validation_weeks": int(pd.to_datetime(df.loc[df["split"] == "validation",
                                "FlightDate"]).dt.to_period("W").nunique()),
        "training_weeks": int(pd.to_datetime(df.loc[df["split"] == "train",
                              "FlightDate"]).dt.to_period("W").nunique()),
        "storm_day_test_flights": int(df["storm_day"].sum()),
        "carriers": int(df["Reporting_Airline"].nunique()),
        "airports": int(pd.concat([df["Origin"].astype(str),
                                   df["Dest"].astype(str)]).nunique()),
        "routes": int(df["route"].nunique()),
        "excluded_events": events,
    }
    with open(ROOT / "results" / "data_summary.json", "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
