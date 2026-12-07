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

def nth_weekday(year, month, weekday, n):
    """Find the nth given weekday of a month (n = -1 for the last one).

    year: four-digit year.
    month: month number, 1 to 12.
    weekday: 0 = Monday ... 6 = Sunday.
    n: which occurrence, 1 for the first, -1 for the last.
    Returns: pandas Timestamp.
    """
    if n > 0:
        first = pd.Timestamp(year=year, month=month, day=1)
        return first + pd.Timedelta(days=(weekday - first.dayofweek) % 7 + 7 * (n - 1))
    last = pd.Timestamp(year=year, month=month, day=1) + pd.offsets.MonthEnd(0)
    return last - pd.Timedelta(days=(last.dayofweek - weekday) % 7)


def federal_holidays(year):
    """List the US federal holidays of a year, on their calendar dates.

    Fixed-date holidays use the actual date, not the weekday they are observed
    on, since that is when people travel around them. The same rules are
    implemented in docs/predict.js for the webpage tool.

    year: four-digit year.
    Returns: list of pandas Timestamps.
    """
    fixed = [(1, 1), (6, 19), (7, 4), (11, 11), (12, 25)]
    days = [pd.Timestamp(year=year, month=m, day=d) for m, d in fixed]
    days += [nth_weekday(year, 1, 0, 3),    # Martin Luther King Jr. Day
             nth_weekday(year, 2, 0, 3),    # Presidents' Day
             nth_weekday(year, 5, 0, -1),   # Memorial Day
             nth_weekday(year, 9, 0, 1),    # Labor Day
             nth_weekday(year, 10, 0, 2),   # Columbus Day
             nth_weekday(year, 11, 3, 4)]   # Thanksgiving
    return sorted(days)


def days_to_nearest_holiday(dates):
    """Count days between each date and the closest federal holiday.

    dates: Series of datetimes.
    Returns: integer Series of absolute day distances, capped at 30.
    """
    years = range(int(dates.dt.year.min()) - 1, int(dates.dt.year.max()) + 2)
    h = np.array(sorted(d for y in years for d in federal_holidays(y)),
                 dtype="datetime64[D]")
    d = dates.values.astype("datetime64[D]")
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


def load_dataset(keep_clock=False):
    """Load all months, build target, features and split labels.

    keep_clock: if True, also keep scheduled departure and arrival clock times
        as minutes after midnight (dep_minutes, arr_minutes), for the webpage tool.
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
    if keep_clock:
        for col, src in [("dep_minutes", "CRSDepTime"), ("arr_minutes", "CRSArrTime")]:
            hhmm = pd.to_numeric(df[src], errors="coerce").fillna(0).astype("int32")
            df[col] = ((hhmm // 100) * 60 + hhmm % 100) % 1440
        keep += ["dep_minutes", "arr_minutes"]
    return df[keep]
