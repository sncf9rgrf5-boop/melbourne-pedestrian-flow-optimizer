"""
data_ingestion.py
-----------------
Step 1: Data Ingestion Module — Melbourne Pedestrian Counting System

Pulls data from two City of Melbourne Open Data API endpoints:
  1. Hourly pedestrian counts (monthly counts per hour)
  2. Sensor locations (GPS coordinates + sensor metadata)

Merges both datasets on sensor_id and saves a clean CSV:
  melbourne_pedestrian_merged.csv

Usage:
    python data_ingestion.py --year 2023
    python data_ingestion.py --year 2023 --output my_output.csv
    python data_ingestion.py --start-date 2023-01-01 --end-date 2023-03-31

Dependencies:
    pip install requests pandas tqdm
"""

import argparse
import logging
import sys
import time

import pandas as pd
import requests
from tqdm import tqdm

# ---------------------------------------------------------------------------
# API Configuration
# ---------------------------------------------------------------------------

BASE_URL = "https://data.melbourne.vic.gov.au/api/explore/v2.1/catalog/datasets"

COUNTS_DATASET = "pedestrian-counting-system-monthly-counts-per-hour"
SENSORS_DATASET = "pedestrian-counting-system-sensor-locations"

COUNTS_ENDPOINT  = f"{BASE_URL}/{COUNTS_DATASET}/records"
SENSORS_ENDPOINT = f"{BASE_URL}/{SENSORS_DATASET}/records"

# Maximum records the API returns per call (hard limit from the platform)
PAGE_LIMIT = 100          # Conservative page size to stay within API limits
MAX_RETRIES = 3           # Number of retry attempts on transient errors
RETRY_BACKOFF = 2.0       # Seconds to wait between retries (doubles each attempt)

# ---------------------------------------------------------------------------
# Logging Setup
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  [%(levelname)s]  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helper: Paginated Fetch
# ---------------------------------------------------------------------------

def fetch_all_records(endpoint: str, params: dict, desc: str = "Fetching") -> list[dict]:
    """
    Fetches all records from a paginated API endpoint using $limit/$offset.

    Args:
        endpoint:  Full URL of the API endpoint.
        params:    Query parameters (filters, etc.) — do NOT include $limit/$offset here.
        desc:      Label for the tqdm progress bar.

    Returns:
        A flat list of record dicts.
    """
    all_records: list[dict] = []
    offset = 0

    # ---- First call: discover total_count ----
    probe_params = {**params, "limit": 1, "offset": 0}
    try:
        resp = _get_with_retry(endpoint, probe_params)
    except requests.RequestException as exc:
        log.error("Failed to probe endpoint %s: %s", endpoint, exc)
        sys.exit(1)

    total_count: int = resp.get("total_count", 0)
    if total_count == 0:
        log.warning("No records returned for endpoint: %s (check your filters)", endpoint)
        return []

    log.info("%s — total records to fetch: %s", desc, f"{total_count:,}")

    # ---- Paginated loop ----
    with tqdm(total=total_count, desc=desc, unit="rec") as pbar:
        while offset < total_count:
            page_params = {**params, "limit": PAGE_LIMIT, "offset": offset}
            try:
                data = _get_with_retry(endpoint, page_params)
            except requests.RequestException as exc:
                log.error("Unrecoverable error at offset %d: %s", offset, exc)
                log.warning("Returning %d records fetched so far.", len(all_records))
                break

            records = data.get("results", [])
            if not records:
                # API returned fewer records than expected — stop gracefully
                break

            all_records.extend(records)
            fetched = len(records)
            offset += fetched
            pbar.update(fetched)

    return all_records


def _get_with_retry(url: str, params: dict) -> dict:
    """
    Performs an HTTP GET with exponential-backoff retry on transient errors.

    Args:
        url:     Target URL.
        params:  Query parameters.

    Returns:
        Parsed JSON response as a dict.

    Raises:
        requests.RequestException after MAX_RETRIES failed attempts.
    """
    delay = RETRY_BACKOFF
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = requests.get(url, params=params, timeout=30)
            response.raise_for_status()
            return response.json()
        except requests.exceptions.HTTPError as exc:
            status = exc.response.status_code if exc.response is not None else "?"
            # 4xx errors (e.g. bad filter syntax) are not retryable
            if exc.response is not None and 400 <= exc.response.status_code < 500:
                log.error("HTTP %s — non-retryable error: %s", status, exc)
                raise
            log.warning("HTTP %s on attempt %d/%d — retrying in %.1fs", status, attempt, MAX_RETRIES, delay)
        except (requests.exceptions.ConnectionError, requests.exceptions.Timeout) as exc:
            log.warning("Network error on attempt %d/%d: %s — retrying in %.1fs", attempt, MAX_RETRIES, exc, delay)

        if attempt < MAX_RETRIES:
            time.sleep(delay)
            delay *= 2

    raise requests.RequestException(f"All {MAX_RETRIES} attempts failed for {url}")


# ---------------------------------------------------------------------------
# Step A: Fetch Sensor Locations
# ---------------------------------------------------------------------------

def fetch_sensor_locations() -> pd.DataFrame:
    """
    Fetches all sensor location records and returns a tidy DataFrame.

    Expected fields (from dataset schema):
        sensor_id, sensor_description, location (lat/lon dict)

    Returns:
        DataFrame with columns: sensor_id, sensor_name, latitude, longitude
    """
    log.info("=== Fetching sensor locations ===")
    records = fetch_all_records(SENSORS_ENDPOINT, params={}, desc="Sensor locations")

    if not records:
        log.error("No sensor location records retrieved. Cannot continue.")
        sys.exit(1)

    df = pd.DataFrame(records)
    log.info("Raw sensor columns: %s", df.columns.tolist())

    # ---- Normalise sensor_id ----
    # The live API returns 'location_id' in the sensor locations dataset
    # (not 'sensor_id'). Rename it so the downstream merge on sensor_id works.
    if "sensor_id" not in df.columns:
        if "location_id" in df.columns:
            log.info("Renaming 'location_id' → 'sensor_id' to match counts dataset.")
            df = df.rename(columns={"location_id": "sensor_id"})
        else:
            log.error("'sensor_id'/'location_id' column not found in sensor dataset. Available columns: %s", df.columns.tolist())
            sys.exit(1)

    df["sensor_id"] = df["sensor_id"].astype(str).str.strip()

    # ---- Extract human-readable name ----
    # Field names differ slightly between API versions; handle both.
    name_col = next(
        (c for c in ["sensor_description", "sensor_name", "name"] if c in df.columns),
        None,
    )
    if name_col:
        df = df.rename(columns={name_col: "sensor_name"})
    else:
        log.warning("No sensor name column found; using sensor_id as name.")
        df["sensor_name"] = df["sensor_id"]

    # ---- Extract GPS coordinates ----
    # The API returns coordinates inside a nested dict: {"lon": x, "lat": y}
    # or as separate top-level fields depending on the record structure.
    if "location" in df.columns:
        # location may be a dict with 'lon'/'lat' keys
        df["latitude"]  = df["location"].apply(_extract_coord, key="lat")
        df["longitude"] = df["location"].apply(_extract_coord, key="lon")
    elif "latitude" in df.columns and "longitude" in df.columns:
        pass  # already top-level floats
    else:
        # Try geo_point_2d which is another common format
        if "geo_point_2d" in df.columns:
            df["latitude"]  = df["geo_point_2d"].apply(_extract_coord, key="lat")
            df["longitude"] = df["geo_point_2d"].apply(_extract_coord, key="lon")
        else:
            log.error("Cannot find coordinate columns. Available: %s", df.columns.tolist())
            sys.exit(1)

    # ---- Keep only essential columns ----
    sensors = df[["sensor_id", "sensor_name", "latitude", "longitude"]].copy()

    # Drop rows with missing coordinates — they cannot be placed in the graph
    before = len(sensors)
    sensors = sensors.dropna(subset=["latitude", "longitude"])
    dropped = before - len(sensors)
    if dropped:
        log.warning("Dropped %d sensor records with missing GPS coordinates.", dropped)

    sensors = sensors.drop_duplicates(subset="sensor_id")
    log.info("Loaded %d unique sensors.", len(sensors))
    return sensors


def _extract_coord(value, key: str) -> float | None:
    """Safely extracts a lat or lon value from a dict or returns None."""
    if isinstance(value, dict):
        return value.get(key)
    return None


# ---------------------------------------------------------------------------
# Step B: Fetch Hourly Pedestrian Counts
# ---------------------------------------------------------------------------

def fetch_hourly_counts(year: int | None = None,
                        start_date: str | None = None,
                        end_date: str | None = None) -> pd.DataFrame:
    """
    Fetches hourly pedestrian count records with optional date filtering.

    Args:
        year:        If provided, fetches only records from this calendar year.
        start_date:  ISO date string 'YYYY-MM-DD' (inclusive lower bound).
        end_date:    ISO date string 'YYYY-MM-DD' (inclusive upper bound).

    Returns:
        DataFrame with raw count records.
    """
    log.info("=== Fetching hourly pedestrian counts ===")

    params: dict = {}

    # ---- Build WHERE clause for date filtering ----
    where_clauses: list[str] = []

    if year is not None:
        # ODSQL year() function extracts the year component from a date field.
        # NOTE: this dataset only contains data from 2024-05-19 onwards.
        where_clauses.append(f"year(sensing_date)={year}")
        log.info("Filtering for year: %d", year)

    if start_date:
        where_clauses.append(f"sensing_date >= '{start_date}'")
        log.info("Filtering from: %s", start_date)

    if end_date:
        where_clauses.append(f"sensing_date <= '{end_date}'")
        log.info("Filtering to: %s", end_date)

    if where_clauses:
        params["where"] = " AND ".join(where_clauses)

    records = fetch_all_records(COUNTS_ENDPOINT, params=params, desc="Hourly counts")

    if not records:
        log.error("No count records retrieved. Check date filters and API availability.")
        sys.exit(1)

    counts = pd.DataFrame(records)
    log.info("Raw counts columns: %s", counts.columns.tolist())

    # ---- Normalise sensor_id ----
    # The counts dataset also uses 'location_id' as the sensor key (not 'sensor_id').
    if "sensor_id" not in counts.columns:
        if "location_id" in counts.columns:
            log.info("Renaming 'location_id' \u2192 'sensor_id' in counts dataset.")
            counts = counts.rename(columns={"location_id": "sensor_id"})
        else:
            log.error("'sensor_id'/'location_id' column missing from counts dataset. Columns: %s", counts.columns.tolist())
            sys.exit(1)

    counts["sensor_id"] = counts["sensor_id"].astype(str).str.strip()

    # ---- Normalise hourly_count ----
    # Live API returns 'pedestriancount'; fall back to other known aliases.
    count_col = next(
        (c for c in ["pedestriancount", "hourly_counts", "hourly_count", "count", "pedestrian_count"] if c in counts.columns),
        None,
    )
    if count_col is None:
        log.error("Cannot find a pedestrian count column. Available: %s", counts.columns.tolist())
        sys.exit(1)

    counts = counts.rename(columns={count_col: "hourly_count"})
    counts["hourly_count"] = pd.to_numeric(counts["hourly_count"], errors="coerce")

    log.info("Fetched %d count records (%d unique sensors referenced).",
             len(counts), counts["sensor_id"].nunique())

    return counts


# ---------------------------------------------------------------------------
# Step C: Merge and Export
# ---------------------------------------------------------------------------

def merge_and_export(counts: pd.DataFrame,
                     sensors: pd.DataFrame,
                     output_path: str) -> pd.DataFrame:
    """
    Left-joins count records with sensor location data on sensor_id,
    drops unmatched rows (counts with no location), and saves to CSV.

    Args:
        counts:      Hourly count DataFrame.
        sensors:     Sensor location DataFrame.
        output_path: Destination CSV file path.

    Returns:
        The merged DataFrame.
    """
    log.info("=== Merging datasets ===")

    # The counts dataset already carries sensor_name; drop it from the sensors
    # side along with the raw nested 'location' dict (we have flat lat/lon)
    # to avoid pandas producing _x/_y duplicate column suffixes after the join.
    cols_to_drop = [c for c in ["sensor_name", "location"] if c in sensors.columns]
    if cols_to_drop:
        sensors = sensors.drop(columns=cols_to_drop)

    merged = counts.merge(sensors, on="sensor_id", how="left")

    # Report match quality
    unmatched = merged["latitude"].isna().sum()
    pct = 100 * unmatched / len(merged) if len(merged) else 0
    if unmatched:
        log.warning(
            "%d / %d count records (%.1f%%) have no matching sensor location — they will be dropped.",
            unmatched, len(merged), pct,
        )

    # Drop rows without GPS data — they cannot be used in spatial analysis
    merged = merged.dropna(subset=["latitude", "longitude"])

    # Drop rows with null hourly counts (sensors reporting nothing useful)
    before = len(merged)
    merged = merged.dropna(subset=["hourly_count"])
    cleaned = before - len(merged)
    if cleaned:
        log.warning("Dropped %d rows with null hourly_count.", cleaned)

    log.info("Merged dataset: %d records across %d unique sensors.",
             len(merged), merged["sensor_id"].nunique())

    # ---- Export ----
    merged.to_csv(output_path, index=False)
    log.info("Saved merged CSV → %s", output_path)

    return merged


# ---------------------------------------------------------------------------
# Main Entry Point
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Melbourne Pedestrian Counting System — Data Ingestion",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--year", type=int, default=None,
        help="Calendar year to fetch (e.g. 2024 or 2025). NOTE: this dataset contains data from 2024-05-19 onwards.",
    )
    parser.add_argument(
        "--start-date", type=str, default=None,
        help="Start date in YYYY-MM-DD format (inclusive).",
    )
    parser.add_argument(
        "--end-date", type=str, default=None,
        help="End date in YYYY-MM-DD format (inclusive).",
    )
    parser.add_argument(
        "--output", type=str, default="melbourne_pedestrian_merged.csv",
        help="Output CSV filename (default: melbourne_pedestrian_merged.csv).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.year is None and args.start_date is None and args.end_date is None:
        log.warning(
            "No date filter specified — this will attempt to fetch ALL records "
            "(potentially millions). Consider adding --year or --start-date/--end-date."
        )

    # 1. Fetch sensor metadata
    sensors = fetch_sensor_locations()

    # 2. Fetch count records with optional date filter
    counts = fetch_hourly_counts(
        year=args.year,
        start_date=args.start_date,
        end_date=args.end_date,
    )

    # 3. Merge and export
    merged = merge_and_export(counts, sensors, output_path=args.output)

    # ---- Quick summary ----
    print("\n" + "=" * 55)
    print("  DATA INGESTION COMPLETE")
    print("=" * 55)
    print(f"  Total records  : {len(merged):,}")
    print(f"  Unique sensors : {merged['sensor_id'].nunique():,}")
    date_col = next((c for c in ["sensing_date", "sensordatetime"] if c in merged.columns), None)
    date_range = f"{merged[date_col].min()} \u2192 {merged[date_col].max()}" if date_col else "N/A"
    print(f"  Date range     : {date_range}")
    print(f"  Output file    : {args.output}")
    print("=" * 55 + "\n")


if __name__ == "__main__":
    main()
