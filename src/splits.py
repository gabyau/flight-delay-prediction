"""Time split, validation weeks and excluded one-off events.

Test: January to September 2026, all days kept (storms included).
Training pool: 2023 to 2025, minus the non-weather one-off events below.
Validation: a random 15% of whole weeks from the training pool, so that
multi-day events (storms) are not split between training and validation.
"""

import numpy as np
import pandas as pd

TRAIN_YEARS = (2023, 2024, 2025)  # pool from which validation weeks are drawn
# Years actually used to fit and validate the models. 2023 was dropped after the
# year check (results/year_check.json): it did not improve 2025 validation weeks.
MODEL_YEARS = (2024, 2025)
TEST_START, TEST_END = "2026-01-01", "2026-09-30"
VALIDATION_SHARE = 0.15
RANDOM_SEED = 15561

# Non-weather one-off events, dropped from the training pool only.
# Each entry: (first day, last day, carrier code or None for all carriers, reason).
# Dates were checked against daily disruption shares in the data
# (see the README for how each window was chosen).
EXCLUDED_EVENTS = [
    ("2025-11-07", "2025-11-15", None,
     "FAA-ordered flight cuts during the government shutdown"),
    ("2025-01-30", "2025-02-01", "OH",
     "PSA Airlines disruption after the Jan 29 collision near Washington National"),
    ("2024-07-19", "2024-07-19", None,
     "CrowdStrike software outage, all carriers"),
    ("2024-07-19", "2024-07-23", "DL",
     "CrowdStrike software outage, Delta's extended recovery"),
]

# Big storm windows in the test period. Kept in the test set; used only to
# report results with and without them.
TEST_STORM_WINDOWS = [
    ("2026-01-24", "2026-01-27", "Winter storm across much of the US"),
    ("2026-02-22", "2026-02-24", "Northeast blizzard"),
]


def in_window(dates, start, end):
    """Flag dates that fall inside a window.

    dates: Series of dates as "YYYY-MM-DD" strings or datetimes.
    start: first day of the window, "YYYY-MM-DD".
    end: last day of the window, inclusive, "YYYY-MM-DD".
    Returns: boolean Series, True inside the window.
    """
    d = pd.to_datetime(dates)
    return (d >= pd.Timestamp(start)) & (d <= pd.Timestamp(end))


def excluded_mask(df):
    """Flag flights that belong to an excluded one-off event.

    df: DataFrame with FlightDate and Reporting_Airline columns.
    Returns: boolean Series, True for flights to drop from training.
    """
    mask = pd.Series(False, index=df.index)
    for start, end, carrier, _reason in EXCLUDED_EVENTS:
        hit = in_window(df["FlightDate"], start, end)
        if carrier is not None:
            hit &= df["Reporting_Airline"].astype(str) == carrier
        mask |= hit
    return mask


def storm_mask(df):
    """Flag test flights on the big storm days.

    df: DataFrame with a FlightDate column.
    Returns: boolean Series, True for flights inside a storm window.
    """
    mask = pd.Series(False, index=df.index)
    for start, end, _reason in TEST_STORM_WINDOWS:
        mask |= in_window(df["FlightDate"], start, end)
    return mask


def assign_split(df, train_years=TRAIN_YEARS, seed=RANDOM_SEED):
    """Label each flight as train, validation, test or dropped.

    df: DataFrame with FlightDate and Reporting_Airline columns.
    train_years: years that make up the training pool.
    seed: random seed for choosing validation weeks.
    Returns: Series of "train", "validation", "test" or "dropped".
    """
    dates = pd.to_datetime(df["FlightDate"])
    split = pd.Series("dropped", index=df.index, dtype=object)

    split[in_window(dates, TEST_START, TEST_END)] = "test"

    pool = dates.dt.year.isin(train_years) & ~excluded_mask(df)
    # Week id = the Monday that starts the week, so weeks never straddle years oddly.
    week = (dates - pd.to_timedelta(dates.dt.dayofweek, unit="D")).dt.normalize()
    weeks = np.sort(week[pool].unique())
    rng = np.random.default_rng(seed)
    n_val = int(round(len(weeks) * VALIDATION_SHARE))
    val_weeks = set(rng.choice(weeks, size=n_val, replace=False))

    is_val = week.isin(val_weeks)
    split[pool & is_val] = "validation"
    split[pool & ~is_val] = "train"
    return split
