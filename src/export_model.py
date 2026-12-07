"""Export the logistic regression and route facts for the webpage tool.

The webpage computes predictions in the visitor's browser (docs/predict.js)
from the file this script writes, docs/model.json. It holds:
  - the model: one-hot categories, coefficients and intercepts per class,
    and the median/log/standardize steps for the numeric inputs;
  - the risk band cutoffs set on validation weeks (results/evaluation.json);
  - for every airline, origin and destination flown in the last 12 months of
    data: distance, typical scheduled duration and clock offset (to fill in
    the arrival hour), and how many flights it had.

It also writes data/processed/js_check_cases.json: a random sample of test
flights with their Python probabilities, used by tests/check_predict_js.js to
confirm the browser gives the same answer.

Usage (from the repository root, after src/models.py and src/evaluate.py):
    python src/export_model.py
"""

import json
import sys

import joblib
import numpy as np
import pandas as pd

from features import DATA_DIR, ROOT, load_dataset
from models import as_logreg_input

SITE_DIR = ROOT / "docs"
RECENT_START = "2025-10-01"  # routes and airlines offered: last 12 months of data
CHECK_CASES = 3000
AIRLINE_NAMES = {
    "AA": "American", "AS": "Alaska", "B6": "JetBlue", "DL": "Delta",
    "F9": "Frontier", "G4": "Allegiant", "HA": "Hawaiian", "NK": "Spirit",
    "UA": "United", "WN": "Southwest",
    "9E": "Endeavor Air (Delta Connection)", "MQ": "Envoy (American Eagle)",
    "OH": "PSA Airlines (American Eagle)",
    "OO": "SkyWest (flies for United, Delta, American and Alaska)",
    "YX": "Republic Airways (flies for American, Delta and United)",
}


def export_logreg(pipe):
    """Pull everything the browser needs out of the fitted pipeline.

    pipe: fitted scikit-learn Pipeline from models.build_logreg.
    Returns: dict describing the one-hot columns, numeric steps and weights.
    """
    pre, model = pipe.steps[0][1], pipe.steps[-1][1]
    onehot = pre.named_transformers_["onehot"]
    onehot_cols = pre.transformers_[0][2]
    numeric_cols = pre.transformers_[1][2]
    imputer, _log, scaler = [s[1] for s in pre.named_transformers_["numeric"].steps]

    blocks, offset = [], 0
    for col, cats, infrequent in zip(onehot_cols, onehot.categories_,
                                     onehot.infrequent_categories_):
        infrequent = set() if infrequent is None else {str(c) for c in infrequent}
        frequent = [str(c) for c in cats if str(c) not in infrequent]
        has_infrequent = bool(infrequent)
        # Output order: frequent categories in sorted order, then one
        # "infrequent" column if any categories were pooled.
        blocks.append({"column": col, "offset": offset,
                       "index": {c: i for i, c in enumerate(frequent)},
                       "infrequent": sorted(infrequent),
                       "infrequent_index": len(frequent) if has_infrequent else None})
        offset += len(frequent) + int(has_infrequent)

    n_features = model.coef_.shape[1]
    if offset + len(numeric_cols) != n_features:
        raise ValueError(f"feature count mismatch: {offset} + {len(numeric_cols)} "
                         f"!= {n_features}")
    return {
        "classes": ["on_time", "delayed", "disrupted"],
        "onehot": blocks,
        "numeric": [{"column": c, "median": float(m), "mean": float(mu),
                     "scale": float(sd), "offset": offset + i}
                    for i, (c, m, mu, sd) in enumerate(zip(
                        numeric_cols, imputer.statistics_, scaler.mean_, scaler.scale_))],
        "coef": np.round(model.coef_, 6).tolist(),
        "intercept": np.round(model.intercept_, 6).tolist(),
    }


def route_facts(df):
    """Summarize each airline-route flown recently, to fill in the tool's inputs.

    df: DataFrame from load_dataset(keep_clock=True).
    Returns: dict keyed "AIRLINE ORIGIN DEST" with distance, duration,
        clock offset in minutes (arrival clock minus departure clock) and flights.
    """
    recent = df[df["FlightDate"] >= RECENT_START]
    dep = recent["dep_minutes"]
    arr = recent["arr_minutes"]
    recent = recent.assign(clock_offset=(arr - dep) % 1440)
    g = recent.groupby(["Reporting_Airline", "Origin", "Dest"], observed=True).agg(
        flights=("Distance", "size"), distance=("Distance", "median"),
        duration=("CRSElapsedTime", "median"), clock_offset=("clock_offset", "median"))
    out = {}
    for (a, o, d), r in g.iterrows():
        out[f"{a} {o} {d}"] = [int(r["flights"]), round(float(r["distance"])),
                               None if np.isnan(r["duration"]) else round(float(r["duration"])),
                               round(float(r["clock_offset"]))]
    return out


def main():
    """Write docs/model.json and the check cases.

    Returns: process exit code.
    """
    pipe = joblib.load(DATA_DIR / "logreg.joblib")
    bands = json.loads((ROOT / "results" / "evaluation.json").read_text())["risk_bands"]

    df = load_dataset(keep_clock=True)

    # Route codes: the model knows routes by an internal code; map "ORIGIN-DEST" to it.
    route_codes = (df[["Origin", "Dest", "route"]].drop_duplicates("route")
                   .assign(key=lambda x: x["Origin"].astype(str) + "-" + x["Dest"].astype(str)))
    model = export_logreg(pipe)
    model["route_codes"] = dict(zip(route_codes["key"], route_codes["route"].astype(str)))
    model["bands"] = {"low_below": bands["logreg"]["low_cutoff"],
                      "high_from": bands["logreg"]["high_cutoff"]}
    model["routes"] = route_facts(df)
    model["airlines"] = {a: AIRLINE_NAMES.get(a, a) for a in sorted(
        {k.split()[0] for k in model["routes"]})}
    model["data_through"] = str(df["FlightDate"].max().date())

    SITE_DIR.mkdir(exist_ok=True)
    out = SITE_DIR / "model.json"
    out.write_text(json.dumps(model, separators=(",", ":")))
    print(f"Wrote {out} ({out.stat().st_size / 1e6:.1f} MB), "
          f"{len(model['routes']):,} airline-routes, {len(model['airlines'])} airlines")

    # Check cases: random test flights, with the inputs the browser uses and
    # the probabilities Python gives.
    test = df[df["split"] == "test"].sample(CHECK_CASES, random_state=1)
    proba = pipe.predict_proba(as_logreg_input(test))
    cases = []
    for (_, r), p in zip(test.iterrows(), proba):
        cases.append({
            "airline": str(r["Reporting_Airline"]), "origin": str(r["Origin"]),
            "dest": str(r["Dest"]), "date": str(r["FlightDate"].date()),
            "dep_hour": int(r["dep_hour"]), "arr_hour": int(r["arr_hour"]),
            "duration": None if pd.isna(r["CRSElapsedTime"]) else float(r["CRSElapsedTime"]),
            "distance": float(r["Distance"]), "month": int(r["Month"]),
            "day_of_week": int(r["DayOfWeek"]), "days_to_holiday": int(r["days_to_holiday"]),
            "python": [float(x) for x in p]})
    path = DATA_DIR / "js_check_cases.json"
    path.write_text(json.dumps(cases))
    print(f"Wrote {len(cases)} check cases to {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
