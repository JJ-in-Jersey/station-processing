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

MAX_WORKERS = 16

PROJECT_DIR = Path(__file__).resolve().parent
STATIONS_DIR = PROJECT_DIR / "stations"
OUTPUT_DIR = STATIONS_DIR

# Dataset date boundaries.
DATASET_START_MONTH = 12
DATASET_START_DAY = 1

DATASET_END_MONTH = 1
DATASET_END_DAY = 31

# Expected distribution of records across three calendar years.
EXPECTED_YEAR_SHARES = (1 / 14, 12 / 14, 1 / 14)
YEAR_SHARE_TOLERANCE = 0.01

# Interpolation support buffers.
FRONT_BUFFER_DAYS = 7
BACK_BUFFER_DAYS = 14

# Extend final output beyond the target end date.
OUTPUT_END_BUFFER_DAYS = 7

# Source NOAA sampling interval.
SOURCE_INTERVAL_MINUTES = 6

# Allowance for source coverage at buffer boundaries.
FRONT_BUFFER_TOLERANCE_HOURS = 3
BACK_BUFFER_TOLERANCE_MINUTES = 180

# Output sampling interval.
OUTPUT_INTERVAL_MINUTES = 1


# ============================================================
# FUNCTION: get_processing_dates
# PURPOSE: Define output and buffered processing boundaries.
# ============================================================

def get_processing_dates(year):

    target_start = date(
        year - 1,
        DATASET_START_MONTH,
        DATASET_START_DAY
    )

    target_end = date(
        year + 1,
        DATASET_END_MONTH,
        DATASET_END_DAY
    )

    output_end = target_end + timedelta(
        days=OUTPUT_END_BUFFER_DAYS
    )

    buffer_start = target_start - timedelta(
        days=FRONT_BUFFER_DAYS
    )

    buffer_end = output_end + timedelta(
        days=BACK_BUFFER_DAYS - OUTPUT_END_BUFFER_DAYS
    )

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
# PURPOSE: Create a one-minute GMT output timeline.
# ============================================================

def create_time_index(start, end):

    return pd.date_range(
        start=start,
        end=end,
        freq=f"{OUTPUT_INTERVAL_MINUTES}min"
    )


# ============================================================
# FUNCTION: load_station_data
# PURPOSE: Load and organize raw NOAA station CSV files.
# ============================================================

def load_station_data(stations_dir):

    if not stations_dir.exists():
        raise FileNotFoundError(
            f"Stations folder not found: {stations_dir}"
        )

    station_data = {}

    for station_folder in sorted(stations_dir.iterdir()):

        if not station_folder.is_dir():
            continue

        try:
            station_id, station_type = station_folder.name.rsplit("_", 1)
        except ValueError:
            continue

        if station_type not in ("H", "S"):
            continue

        csv_files = list(
            station_folder.glob("raw_download_*.csv")
        )

        if not csv_files:
            print(
                f"WARNING: No download CSV found for "
                f"{station_folder.name}"
            )
            continue

        if len(csv_files) > 1:
            raise ValueError(
                f"Multiple download CSV files found in "
                f"{station_folder.name}"
            )

        df = pd.read_csv(csv_files[0])

        # Interpret timestamps as GMT/UTC.
        df["Time"] = (
            pd.to_datetime(df["Time"], utc=True, errors="raise")
            .dt.tz_localize(None)
        )

        df = df.sort_values("Time").reset_index(drop=True)

        station_data[station_folder.name] = {
            "station_id": station_id,
            "type": station_type,
            "data": df
        }

    return station_data


# ============================================================
# FUNCTION: detect_dataset_year
# PURPOSE: Identify and validate the dataset year using the
#          distribution of records across three calendar years.
# ============================================================

def detect_dataset_year(station_data):

    failures = []
    detected_years = {}

    for station_key, station_info in station_data.items():

        df = station_info["data"]

        try:
            if df.empty:
                raise ValueError("CSV contains no records.")

            years = sorted(
                df["Time"].dt.year.unique()
            )

            # Require exactly three consecutive calendar years.
            if len(years) != 3:
                raise ValueError(
                    f"Expected exactly 3 calendar years; found {years}"
                )

            if not (
                years[1] == years[0] + 1
                and years[2] == years[1] + 1
            ):
                raise ValueError(
                    f"Calendar years are not consecutive: {years}"
                )

            # The middle calendar year identifies the dataset.
            dataset_year = int(years[1])

            # Exclude interpolation buffers from the distribution.
            dataset_start = pd.Timestamp(
                date(
                    dataset_year - 1,
                    DATASET_START_MONTH,
                    DATASET_START_DAY
                )
            )

            dataset_end = (
                pd.Timestamp(
                    date(
                        dataset_year + 1,
                        DATASET_END_MONTH,
                        DATASET_END_DAY
                    )
                )
                + pd.Timedelta(days=1)
                - pd.Timedelta(seconds=1)
            )

            core_data = df[
                (df["Time"] >= dataset_start)
                & (df["Time"] <= dataset_end)
            ]

            if core_data.empty:
                raise ValueError(
                    "No records found within configured dataset boundaries."
                )

            counts = (
                core_data["Time"]
                .dt.year
                .value_counts()
                .reindex(years, fill_value=0)
            )

            total_records = int(counts.sum())

            actual_shares = (
                counts.to_numpy(dtype=float) / total_records
            )

            share_errors = [
                abs(actual - expected)
                for actual, expected
                in zip(actual_shares, EXPECTED_YEAR_SHARES)
            ]

            if any(
                error > YEAR_SHARE_TOLERANCE
                for error in share_errors
            ):

                percentages = [
                    f"{share * 100:.2f}%"
                    for share in actual_shares
                ]

                raise ValueError(
                    f"Record distribution mismatch. "
                    f"Years: {years}; "
                    f"record counts: {counts.tolist()}; "
                    f"actual shares: {percentages}; "
                    f"expected shares: 7.14%, 85.71%, 7.14% "
                    f"(tolerance +/- 1 percentage point)."
                )

            detected_years[station_key] = dataset_year

        except Exception as error:

            failures.append(
                f"{station_key}: {error}"
            )

    # Confirm that every station identifies the same dataset year.
    unique_years = sorted(set(detected_years.values()))

    if len(unique_years) > 1:

        failures.append(
            f"Stations identify different dataset years: {unique_years}"
        )

    if failures:
        return None, failures

    if not detected_years:
        return None, ["No stations passed dataset-year detection."]

    dataset_year = next(iter(detected_years.values()))

    return dataset_year, []


# ============================================================
# FUNCTION: validate_station_data
# PURPOSE: Validate raw station data and interpolation coverage.
# ============================================================

def validate_station_data(
    station_data,
    target_start,
    output_end
):

    valid_stations = {}
    failures = []

    expected_interval = pd.Timedelta(
        minutes=SOURCE_INTERVAL_MINUTES
    )

    earliest_allowed = (
        target_start
        - pd.Timedelta(hours=FRONT_BUFFER_TOLERANCE_HOURS)
    )

    latest_allowed = (
        output_end
        + pd.Timedelta(minutes=BACK_BUFFER_TOLERANCE_MINUTES)
    )

    for station_key, station_info in station_data.items():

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

            # Confirm sufficient beginning interpolation support.
            if df["Time"].iloc[0] > earliest_allowed:
                raise ValueError(
                    f"Insufficient beginning coverage. "
                    f"First record: {df['Time'].iloc[0]}; "
                    f"latest acceptable: {earliest_allowed}"
                )

            # Confirm sufficient ending interpolation support.
            if df["Time"].iloc[-1] < latest_allowed:
                raise ValueError(
                    f"Insufficient ending coverage. "
                    f"Last record: {df['Time'].iloc[-1]}; "
                    f"earliest acceptable: {latest_allowed}"
                )

            # Harmonic stations use six-minute prediction intervals.
            # Subordinate stations report tidal events and do not
            # use the harmonic six-minute interval requirement.
            if station_info["type"] == "H":

                intervals = df["Time"].diff().dropna()

                if (
                    (intervals <= pd.Timedelta(0)).any()
                    or (intervals % expected_interval != pd.Timedelta(0)).any()
                ):
                    raise ValueError(
                        "Invalid harmonic source intervals found. "
                        "Intervals must be positive multiples of six minutes."
                    )

            # Validate signed current velocity.
            column = "Velocity_Major"

            if column not in df.columns:
                raise ValueError(
                    f"Missing required column: {column}"
                )

            values = pd.to_numeric(
                df[column],
                errors="coerce"
            )

            if values.isna().any():
                raise ValueError(
                    f"Missing or invalid numeric values in {column}."
                )

            if not np.isfinite(values).all():
                raise ValueError(
                    f"Non-finite numeric values found in {column}."
                )

            if len(df) < 4:
                raise ValueError(
                    "Insufficient observations for cubic spline."
                )

            df["Velocity_Major"] = values

            valid_stations[station_key] = station_info

        except Exception as error:

            failures.append(
                f"{station_key}: {error}"
            )

    return valid_stations, failures


# ============================================================
# FUNCTION: interpolate_station
# PURPOSE: Interpolate signed current velocity using a cubic spline.
# ============================================================

def interpolate_station(df, time_index):

    source_time = (
        df["Time"] - df["Time"].iloc[0]
    ).dt.total_seconds().to_numpy()

    velocity = df["Velocity_Major"].to_numpy(dtype=float)

    target_time = (
        time_index - df["Time"].iloc[0]
    ).total_seconds().to_numpy()

    spline = CubicSpline(
        source_time,
        velocity,
        extrapolate=False
    )

    interpolated = spline(target_time)

    if not np.isfinite(interpolated).all():
        raise ValueError(
            "Interpolation produced missing or non-finite values."
        )

    return interpolated


# ============================================================
# FUNCTION: process_station
# PURPOSE: Interpolate one station and write its output CSV.
# ============================================================

def process_station(
    station_key,
    station_info,
    output_index,
    output_dir
):

    df = station_info["data"]

    # Use all source observations to construct the spline.
    # Evaluate only over the requested output timeline.
    interpolated = interpolate_station(
        df,
        output_index
    )

    output_df = pd.DataFrame({
        "time": output_index,
        "velocity": np.round(interpolated, 3)
    })

    # Write output directly into the existing station folder.
    station_folder = output_dir / station_key

    station_id = station_key.rsplit("_", 1)[0]
    output_file = station_folder / f"interpolated_{station_id}.csv"
    
    output_df.to_csv(
        output_file,
        index=False,
        date_format="%Y-%m-%d %H:%M:%S"
    )

    return station_key, len(output_df)



# ============================================================
# MAIN PROGRAM
# PURPOSE: Load, validate, and interpolate NOAA station data.
# ARGS: None. Dataset year is detected from the source data.
# RETURNS: None. Executes station interpolation and saves output.
# ============================================================

if __name__ == "__main__":

    start_time = time.perf_counter()

    print("\nNOAA CURRENT INTERPOLATION")
    print("==========================")

    # Load station data.
    print("\nLoading station data...")

    station_data = load_station_data(STATIONS_DIR)

    print(f"Stations loaded: {len(station_data)}")

    if not station_data:
        print("\nNo station datasets found.")

    else:

        # Identify and validate the dataset year.
        print("\nChecking dataset year and record distribution...")

        dataset_year, year_failures = detect_dataset_year(
            station_data
        )

        if year_failures:

            print("\nDATASET YEAR VALIDATION FAILURES")

            for failure in year_failures:
                print(f"  {failure}")

            print("\nProcessing stopped. No interpolation performed.")

        else:

            print(f"Detected dataset year: {dataset_year}")

            (
                target_start,
                output_end,
                buffer_start,
                buffer_end
            ) = get_processing_dates(dataset_year)

            print(f"\nOutput begins:         {target_start}")
            print(f"Output ends:           {output_end}")
            print(f"Processing begins:     {buffer_start}")
            print(f"Processing ends:       {buffer_end}")

            # Validate source coverage and contents.
            print("\nValidating station data...")

            valid_stations, failures = validate_station_data(
                station_data,
                target_start,
                output_end
            )

            print(f"Stations valid:  {len(valid_stations)}")
            print(f"Stations failed: {len(failures)}")

            if failures:

                print("\nSTATION VALIDATION FAILURES")

                for failure in failures:
                    print(f"  {failure}")

                print("\nProcessing stopped. No interpolation performed.")

            else:

                # Create the output timeline.
                output_index = create_time_index(
                    target_start,
                    output_end
                )

                print(f"\nOutput records/station: {len(output_index):,}")
                print(f"Workers configured:     {MAX_WORKERS}")

                print("\nStarting parallel interpolation...")

                successful = []
                processing_failures = []

                with ThreadPoolExecutor(
                    max_workers=MAX_WORKERS
                ) as executor:

                    futures = {
                        executor.submit(
                            process_station,
                            station_key,
                            station_info,
                            output_index,
                            OUTPUT_DIR
                        ): station_key

                        for station_key, station_info
                        in valid_stations.items()
                    }

                    for future in as_completed(futures):

                        station_key = futures[future]

                        try:
                            result = future.result()

                            successful.append(result)

                            print(
                                f"Completed {result[0]}: "
                                f"{result[1]:,} records"
                            )

                        except Exception as error:

                            processing_failures.append(
                                f"{station_key}: {error}"
                            )

                            print(
                                f"FAILED {station_key}: {error}"
                            )

                # Final processing summary.
                elapsed = time.perf_counter() - start_time

                print("\nINTERPOLATION SUMMARY")
                print("=====================")

                print(f"\nDetected year:         {dataset_year}")
                print(f"Stations loaded:       {len(station_data)}")
                print(f"Stations valid:        {len(valid_stations)}")
                print(f"Stations successful:   {len(successful)}")
                print(f"Stations failed:       {len(processing_failures)}")

                print(f"\nRecords per station:   {len(output_index):,}")

                print(
                    f"Total records written: "
                    f"{sum(result[1] for result in successful):,}"
                )

                print(f"\nElapsed time: {elapsed:.2f} seconds")
                print(f"Output folder: {OUTPUT_DIR}")

                if processing_failures:

                    print("\nPROCESSING FAILURES")

                    for failure in processing_failures:
                        print(f"  {failure}")

                print("\nProcessing complete.")
