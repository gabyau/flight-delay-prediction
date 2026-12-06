"""Download BTS on-time performance files and keep only the columns we need.

Usage (from the repository root):
    python src/download_data.py                  # 2025-01 to 2026-09
    python src/download_data.py --start 2025-01 --end 2025-03

Each month is saved as data/processed/flights_YYYY_MM.parquet. Months that are
already saved are skipped, so the script can be re-run after an interruption.
"""

import argparse
import io
import sys
import time
import zipfile
from pathlib import Path

import pandas as pd
import requests

BASE_URL = (
    "https://transtats.bts.gov/PREZIP/"
    "On_Time_Reporting_Carrier_On_Time_Performance_1987_present_{year}_{month}.zip"
)
OUT_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"

# Columns known at booking time (features) plus the outcome columns (labels).
# Outcome columns are kept only to build the target; they never become features.
FEATURE_COLUMNS = [
    "FlightDate", "Year", "Month", "DayofMonth", "DayOfWeek",
    "Reporting_Airline", "Flight_Number_Reporting_Airline",
    "Origin", "Dest", "CRSDepTime", "CRSArrTime", "CRSElapsedTime", "Distance",
]
OUTCOME_COLUMNS = ["ArrDelay", "ArrDel15", "Cancelled", "Diverted"]
KEEP_COLUMNS = FEATURE_COLUMNS + OUTCOME_COLUMNS


def month_range(start, end):
    """List every (year, month) pair from start to end, inclusive.

    start: first month as "YYYY-MM".
    end: last month as "YYYY-MM".
    Returns: list of (year, month) integer tuples in order.
    """
    y, m = map(int, start.split("-"))
    end_y, end_m = map(int, end.split("-"))
    if (y, m) > (end_y, end_m):
        raise ValueError(f"start {start} is after end {end}")
    months = []
    while (y, m) <= (end_y, end_m):
        months.append((y, m))
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return months


def fetch_zip(year, month, retries=4):
    """Download one monthly BTS zip file, retrying on network errors.

    year: four-digit year.
    month: month number, 1 to 12.
    retries: number of attempts before giving up.
    Returns: the zip file's bytes, or None if BTS has no file for that month.
    """
    url = BASE_URL.format(year=year, month=month)
    for attempt in range(1, retries + 1):
        try:
            resp = requests.get(url, timeout=300)
            if resp.status_code == 404:
                return None
            resp.raise_for_status()
            if not resp.content.startswith(b"PK"):
                raise ValueError("response is not a zip file")
            return resp.content
        except (requests.RequestException, ValueError) as err:
            if attempt == retries:
                raise RuntimeError(f"{year}-{month:02d}: download failed: {err}") from err
            wait = 2 ** attempt
            print(f"  {year}-{month:02d}: {err}; retrying in {wait}s", file=sys.stderr)
            time.sleep(wait)
    return None


def read_month(zip_bytes):
    """Read the CSV inside a BTS zip and keep only the needed columns.

    zip_bytes: contents of a monthly BTS zip file.
    Returns: DataFrame with KEEP_COLUMNS, one row per scheduled flight.
    """
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        csv_names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
        if len(csv_names) != 1:
            raise ValueError(f"expected one CSV in the zip, found {csv_names}")
        with zf.open(csv_names[0]) as f:
            header = pd.read_csv(f, nrows=0).columns
        missing = set(KEEP_COLUMNS) - set(header)
        if missing:
            raise ValueError(f"BTS file is missing columns: {sorted(missing)}")
        with zf.open(csv_names[0]) as f:
            df = pd.read_csv(
                f,
                usecols=KEEP_COLUMNS,
                dtype={"Reporting_Airline": "category", "Origin": "category",
                       "Dest": "category"},
                low_memory=False,
            )
    return df[KEEP_COLUMNS]


def main():
    """Parse arguments and download each requested month.

    Returns: process exit code (0 if every month was saved or already present).
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--start", default="2025-01", help="first month, YYYY-MM")
    parser.add_argument("--end", default="2026-09", help="last month, YYYY-MM")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    failed = []
    for year, month in month_range(args.start, args.end):
        out = OUT_DIR / f"flights_{year}_{month:02d}.parquet"
        if out.exists():
            print(f"{year}-{month:02d}: already saved, skipping")
            continue
        try:
            content = fetch_zip(year, month)
            if content is None:
                print(f"{year}-{month:02d}: not published by BTS yet", file=sys.stderr)
                failed.append(f"{year}-{month:02d}")
                continue
            df = read_month(content)
            df.to_parquet(out, index=False)
            print(f"{year}-{month:02d}: saved {len(df):,} flights")
        except (RuntimeError, ValueError, zipfile.BadZipFile) as err:
            print(f"{year}-{month:02d}: {err}", file=sys.stderr)
            failed.append(f"{year}-{month:02d}")

    if failed:
        print(f"Months not saved: {', '.join(failed)}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
