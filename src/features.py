"""Load flights, build the target and the booking-time features.

Only information a traveler has when booking is used as a feature.
Outcome columns (ArrDelay, ArrDel15, Cancelled, Diverted) are used only
to build the target and are dropped before modeling.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from pandas.api.types import union_categoricals

from class_balance import make_target
from splits import assign_split, storm_mask

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "processed"

CLASS_NAMES = ["on_time", "delayed", "disrupted"]
CATEGORICAL = ["Reporting_Airline", "Origin", "Dest", "route"]
NUMERIC = ["Month", "DayOfWeek", "dep_hour", "arr_hour", "CRSElapsedTime",
           "Distance", "days_to_holiday"]
# Schedule congestion: counts of scheduled flights, known from the published
# schedule at booking time. Counts cover only BTS reporting carriers.
# Tested and left out of the final models: they did not improve validation or
# test results (results/congestion_check.json). Set USE_CONGESTION = True to
# reproduce that run.
CONGESTION = ["origin_hour_deps", "dest_hour_arrs", "origin_day_deps",
              "carrier_day_flights", "carrier_origin_day_deps"]
USE_CONGESTION = False
if USE_CONGESTION:
    NUMERIC = NUMERIC + CONGESTION
FEATURES = CATEGORICAL + NUMERIC

# US federal holidays (observed dates). Holiday travel peaks are captured
# through each flight's distance in days to the nearest one.
HOLIDAYS = pd.to_datetime([
    "2023-01-01", "2023-01-16", "2023-02-20", "2023-05-29", "2023-06-19",
    "2023-07-04", "2023-09-04", "2023-10-09", "2023-11-10", "2023-11-23",
    "2023-12-25",
    "2024-01-01", "2024-01-15", "2024-02-19", "2024-05-27", "2024-06-19",
    "2024-07-04", "2024-09-02", "2024-10-14", "2024-11-11", "2024-11-28",
    "2024-12-25",
    "2025-01-01", "2025-01-20", "2025-02-17", "2025-05-26", "2025-06-19",
    "2025-07-04", "2025-09-01", "2025-10-13", "2025-11-11", "2025-11-27",
    "2025-12-25",
    "2026-01-01", "2026-01-19", "2026-02-16", "2026-05-25", "2026-06-19",
    "2026-07-03", "2026-09-07", "2026-10-12", "2026-11-11", "2026-11-26",
    "2026-12-25",
])


def days_to_nearest_holiday(dates):
    """Count days between each date and the closest holiday.

    dates: Series of datetimes.
    Returns: integer Series of absolute day distances, capped at 30.
    """
    d = dates.values.astype("datetime64[D]")
    h = HOLIDAYS.values.astype("datetime64[D]")
    idx = np.searchsorted(h, d)
    before = h[np.clip(idx - 1, 0, len(h) - 1)]
    after = h[np.clip(idx, 0, len(h) - 1)]
    dist = np.minimum(np.abs((d - before).astype(int)), np.abs((after - d).astype(int)))
    return pd.Series(np.minimum(dist, 30), index=dates.index, dtype="int16")


def hhmm_to_hour(values):
    """Turn BTS hhmm times (e.g. 1435) into the hour of day.

    values: Series of scheduled times as hhmm numbers.
    Returns: integer Series of hours 0 to 23; 2400 is mapped to 0.
    """
    hours = (pd.to_numeric(values, errors="coerce").fillna(0) // 100).astype("int16")
    return hours.where(hours < 24, 0)


def add_congestion(df):
    """Add counts of scheduled flights sharing the same airport, hour, day or carrier.

    df: DataFrame of all scheduled flights with FlightDate, Origin, Dest,
        Reporting_Airline, dep_hour and arr_hour. Modified in place.
    Returns: None.
    """
    groups = {
        "origin_hour_deps": ["FlightDate", "Origin", "dep_hour"],
        "dest_hour_arrs": ["FlightDate", "Dest", "arr_hour"],
        "origin_day_deps": ["FlightDate", "Origin"],
        "carrier_day_flights": ["FlightDate", "Reporting_Airline"],
        "carrier_origin_day_deps": ["FlightDate", "Reporting_Airline", "Origin"],
    }
    for name, cols in groups.items():
        df[name] = df.groupby(cols, observed=True)["FlightDate"].transform("size") \
            .astype("int32")


def concat_months(files, columns):
    """Read monthly files and stack them, keeping text columns as compact categories.

    files: list of parquet paths.
    columns: columns to read.
    Returns: DataFrame with one row per scheduled flight.
    """
    parts = [pd.read_parquet(f, columns=columns) for f in files]
    out = {}
    for col in columns:
        pieces = [p[col] for p in parts]
        if isinstance(pieces[0].dtype, pd.CategoricalDtype):
            out[col] = pd.Series(union_categoricals(pieces, ignore_order=True))
        else:
            out[col] = pd.concat(pieces, ignore_index=True)
    return pd.DataFrame(out)


def load_dataset():
    """Load all months, build target, features and split labels.

    Returns: DataFrame with FEATURES, target (0/1/2), split and storm_day columns.
        Rows without a usable label or outside every split are removed.
    """
    files = sorted(DATA_DIR.glob("flights_*.parquet"))
    if not files:
        raise FileNotFoundError(f"No data in {DATA_DIR}. Run src/download_data.py first.")
    columns = ["FlightDate", "Year", "Month", "DayOfWeek", "Reporting_Airline",
               "Origin", "Dest", "CRSDepTime", "CRSArrTime", "CRSElapsedTime",
               "Distance", "ArrDel15", "Cancelled", "Diverted"]
    df = concat_months(files, columns)
    for col in ["Reporting_Airline", "Origin", "Dest"]:
        if not isinstance(df[col].dtype, pd.CategoricalDtype):
            df[col] = df[col].astype("category")

    df["target"] = make_target(df)
    df.drop(columns=["ArrDel15", "Cancelled", "Diverted"], inplace=True)

    # Congestion is counted over every scheduled flight (cancelled ones included)
    # before any rows are dropped, since all of them were on the schedule.
    df["FlightDate"] = pd.to_datetime(df["FlightDate"])
    df["dep_hour"] = hhmm_to_hour(df["CRSDepTime"])
    df["arr_hour"] = hhmm_to_hour(df["CRSArrTime"])
    add_congestion(df)

    df = df[df["target"] >= 0]
    df["split"] = assign_split(df).astype("category")
    df = df[df["split"] != "dropped"].reset_index(drop=True)
    df["storm_day"] = storm_mask(df) & (df["split"] == "test")

    df["days_to_holiday"] = days_to_nearest_holiday(df["FlightDate"])
    route_code = (df["Origin"].cat.codes.astype("int32") * 10000
                  + df["Dest"].cat.codes.astype("int32"))
    df["route"] = route_code.astype("category")
    # Data errors in the source: a few flights have negative or missing scheduled
    # durations. Durations under 10 minutes are treated as missing; LightGBM
    # handles missing values natively and logistic regression fills the median.
    elapsed = pd.to_numeric(df["CRSElapsedTime"], errors="coerce")
    invalid = elapsed.isna() | (elapsed < 10)
    if invalid.any():
        print(f"  {invalid.sum()} flights with a missing or invalid scheduled duration "
              "(set to missing)")
    df["CRSElapsedTime"] = elapsed.where(~invalid)
    for col in ["Month", "DayOfWeek", "Year"]:
        df[col] = df[col].astype("int16")
    df["Distance"] = df["Distance"].astype("float32")
    df["CRSElapsedTime"] = df["CRSElapsedTime"].astype("float32")

    keep = FEATURES + ["FlightDate", "Year", "target", "split", "storm_day"]
    return df[keep]
