
import argparse
import time
from datetime import date, timedelta
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline


# ============================================================
# CONFIGURATION
# ============================================================

MAX_WORKERS = 8

PROJECT_DIR = Path(__file__).resolve().parent
STATIONS_DIR = PROJECT_DIR / "stations"
OUTPUT_DIR = PROJECT_DIR / "interpolated_stations"

# Dataset date boundaries and interpolation buffers.
DATASET_START_MONTH = 12
DATASET_START_DAY = 1

DATASET_END_MONTH = 1
DATASET_END_DAY = 31

FRONT_BUFFER_DAYS = 7
BACK_BUFFER_DAYS = 14

OUTPUT_END_BUFFER_DAYS = 7

# Output sampling interval in minutes.
OUTPUT_INTERVAL_MINUTES = 1  

# ============================================================
# FUNCTION: get_processing_dates
# PURPOSE: Define the output period and buffered processing period.
# ARGS:
#     year - Requested dataset year.
# RETURNS:
#     Output and buffered start/end timestamps.
# ============================================================

def get_processing_dates(year):

    # Define the target dataset period.
    target_start = date(
        year - 1, DATASET_START_MONTH, DATASET_START_DAY
    )
    target_end = date(
        year + 1, DATASET_END_MONTH, DATASET_END_DAY
    )

    # Extend the output period by seven days at the end.
    output_end = target_end + timedelta(
        days=OUTPUT_END_BUFFER_DAYS
    )

    # Extend the processing period for interpolation support.
    buffer_start = target_start - timedelta(
        days=FRONT_BUFFER_DAYS
    )
    buffer_end = output_end + timedelta(
        days=BACK_BUFFER_DAYS - OUTPUT_END_BUFFER_DAYS
    )

    # Convert dates to complete one-minute timestamp boundaries.
    target_start = pd.Timestamp(target_start)
    output_end = (
        pd.Timestamp(output_end)
        + pd.Timedelta(days=1)
        - pd.Timedelta(minutes=OUTPUT_INTERVAL_MINUTES)
    )

    buffer_start = pd.Timestamp(buffer_start)
    buffer_end = (
        pd.Timestamp(buffer_end)
        + pd.Timedelta(days=1)
        - pd.Timedelta(minutes=OUTPUT_INTERVAL_MINUTES)
    )

    return target_start, output_end, buffer_start, buffer_end


# ============================================================
# FUNCTION: create_time_index
# PURPOSE: Create the common one-minute GMT processing timeline.
# ARGS:
#     buffer_start - Beginning of buffered processing period.
#     buffer_end - End of buffered processing period.
# RETURNS:
#     Pandas DatetimeIndex at the configured interval.
# ============================================================

def create_time_index(buffer_start, buffer_end):

    return pd.date_range(
        start=buffer_start,
        end=buffer_end,
        freq=f"{OUTPUT_INTERVAL_MINUTES}min"
    )

# ============================================================
# FUNCTION: load_station_data
# PURPOSE: Load and organize raw NOAA station CSV files.
# ARGS:
#     stations_dir - Folder containing station subfolders.
# RETURNS:
#     Dictionary of station IDs and their DataFrames.
# ============================================================

def load_station_data(stations_dir):

    station_data = {}

    for station_folder in sorted(stations_dir.iterdir()):

        if not station_folder.is_dir():
            continue

        station_id, station_type = station_folder.name.rsplit("_", 1)

        if station_type not in ("H", "S"):
            continue

        csv_files = list(
            station_folder.glob("raw_download_*.csv")
        )

        if not csv_files:
            print(f"WARNING: No download CSV found for {station_folder.name}")
            continue

        if len(csv_files) > 1:
            raise ValueError(
                f"Multiple download CSV files found in {station_folder.name}"
            )

        df = pd.read_csv(csv_files[0])

        df["Time"] = pd.to_datetime(df["Time"], errors="raise")
        df = df.sort_values("Time").reset_index(drop=True)

        station_data[station_id] = {
            "type": station_type,
            "data": df
        }

    return station_data


# ============================================================
# FUNCTION: validate_station_data
# PURPOSE: Validate raw NOAA station data before interpolation.
# ARGS:
#     station_data - Dictionary of loaded station DataFrames.
# RETURNS:
#     valid_stations - Dictionary of stations passing validation.
#     failures - List of station-specific validation failures.
# ============================================================

def validate_station_data(station_data):

    valid_stations = {}
    failures = []

    for station_id, station_info in station_data.items():

        df = station_info["data"]

        try:
            if df.empty:
                raise ValueError("CSV contains no records.")

            if df["Time"].isna().any():
                raise ValueError("Missing timestamps found.")

            if df["Time"].duplicated().any():
                raise ValueError("Duplicate timestamps found.")

            if not df["Time"].is_monotonic_increasing:
                raise ValueError("Timestamps are not chronological.")

            column = "Velocity_Major"

            if column not in df.columns:
                raise ValueError(f"Missing required column: {column}")

            values = pd.to_numeric(df[column], errors="coerce")

            if values.isna().any():
                raise ValueError(
                    f"Missing or invalid numeric values in {column}."
                )

            if not np.isfinite(values).all():
                raise ValueError(
                    f"Non-finite numeric values found in {column}."
                )

            valid_stations[station_id] = station_info

        except Exception as error:
            failures.append(
                f"{station_id}: {error}"
            )

    return valid_stations, failures


# ============================================================
# FUNCTION: interpolate_station
# PURPOSE: Interpolate signed station velocity onto a one-minute timeline.
# ARGS:
#     df - Validated NOAA station DataFrame.
#     time_index - Common one-minute processing timeline.
# RETURNS:
#     Pandas Series of interpolated signed velocities.
# ============================================================

def interpolate_station(df, time_index):

    # Extract elapsed seconds from the first observation.
    source_time = (
        df["Time"] - df["Time"].iloc[0]
    ).dt.total_seconds().to_numpy()

    target_time = (
        time_index - df["Time"].iloc[0]
    ).total_seconds().to_numpy()

    # Extract signed current velocities.
    velocity = pd.to_numeric(
        df["Velocity_Major"]
    ).to_numpy()

    # Create the cubic spline.
    spline = CubicSpline(
        source_time,
        velocity,
        extrapolate=False
    )

    # Interpolate onto the one-minute timeline.
    interpolated_velocity = spline(target_time)

    return pd.Series(
        interpolated_velocity,
        index=time_index,
        name="Velocity_Major"
    )
