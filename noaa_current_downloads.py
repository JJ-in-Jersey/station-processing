import argparse
import json
import shutil
from datetime import date, timedelta, datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path

import requests
import pandas as pd
import time
from io import StringIO
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading
import xml.etree.ElementTree as ET

MAX_WORKERS = 40
NOAA_REQUEST_INTERVAL = 0.575
NOAA_MAX_403_RETRIES = 6
NOAA_INITIAL_403_BACKOFF = 2.0
NOAA_MAX_403_BACKOFF = 30.0

# Dataset date boundaries and raw download buffers.
DATASET_START_MONTH = 12
DATASET_START_DAY = 1

DATASET_END_MONTH = 1
DATASET_END_DAY = 31

FRONT_BUFFER_DAYS = 7
BACK_BUFFER_DAYS = 14

# Shared throttle for all NOAA API requests.
NOAA_REQUEST_LOCK = threading.Lock()
LAST_NOAA_REQUEST_TIME = 0.0

NOAA_BACKOFF_UNTIL = 0.0
NOAA_REQUEST_COUNT = 0

# Performance instrumentation.
NOAA_PERFORMANCE_LOCK = threading.Lock()

THROTTLE_WAIT_SECONDS = 0.0
HTTP_REQUEST_COUNT = 0
HTTP_RESPONSE_SECONDS = 0.0

ACTIVE_HTTP_REQUESTS = 0
MAX_ACTIVE_HTTP_REQUESTS = 0

ACTIVE_WORKERS = 0
MAX_ACTIVE_WORKERS = 0

# HTTP failure and retry instrumentation.
HTTP_FAILURE_COUNTS = {
    "403_responses": 0,
    "429_responses": 0,
    "5xx_responses": 0,
    "other_4xx_responses": 0,
    "timeout_errors": 0,
    "connection_errors": 0,
    "retry_attempts": 0,
    "final_request_failures": 0,
}

HTTP_REQUEST_LOG = []

# ============================================================
# FUNCTION: record_http_event
# PURPOSE: Safely increment an HTTP failure or retry counter.
# ARGS:
#     event - Name of the counter to increment.
# RETURNS: None.
# ============================================================

def record_http_event(event):

    with NOAA_PERFORMANCE_LOCK:
        HTTP_FAILURE_COUNTS[event] += 1


# ============================================================
# FUNCTION: wait_for_noaa_request_slot
# PURPOSE: Enforce NOAA's global request interval and backoff.
# ARGS: None.
# RETURNS: None.
# ============================================================

def wait_for_noaa_request_slot():

    global LAST_NOAA_REQUEST_TIME
    global NOAA_REQUEST_COUNT
    global THROTTLE_WAIT_SECONDS

    wait_started = time.monotonic()

    while True:

        with NOAA_REQUEST_LOCK:

            now = time.monotonic()

            throttle_wait = (
                NOAA_REQUEST_INTERVAL
                - (now - LAST_NOAA_REQUEST_TIME)
            )

            backoff_wait = NOAA_BACKOFF_UNTIL - now

            wait_time = max(throttle_wait, backoff_wait)

            if wait_time <= 0:

                LAST_NOAA_REQUEST_TIME = now
                NOAA_REQUEST_COUNT += 1
                break

        # Sleep outside the lock so another worker can
        # extend the shared backoff period if necessary.
        time.sleep(wait_time)

    total_wait = time.monotonic() - wait_started

    with NOAA_PERFORMANCE_LOCK:
        THROTTLE_WAIT_SECONDS += total_wait


# ============================================================
# FUNCTION: set_noaa_backoff
# PURPOSE: Set a shared cooldown period for all NOAA workers.
# ARGS:
#     delay - Number of seconds to wait before requests resume.
# RETURNS: None.
# ============================================================

def set_noaa_backoff(delay):

    global NOAA_BACKOFF_UNTIL

    with NOAA_REQUEST_LOCK:

        NOAA_BACKOFF_UNTIL = max(
            NOAA_BACKOFF_UNTIL,
            time.monotonic() + delay
        )


# ============================================================
# FUNCTION: get_retry_after_seconds
# PURPOSE: Read NOAA's Retry-After response header.
# ARGS:
#     response - HTTP response returned by NOAA.
# RETURNS:
#     Number of seconds to wait, or None if unavailable.
# ============================================================

def get_retry_after_seconds(response):

    retry_after = response.headers.get("Retry-After")

    if not retry_after:
        return None

    # NOAA may provide a delay in seconds.
    try:
        return max(0.0, float(retry_after))
    except ValueError:
        pass

    # NOAA may also provide an HTTP date.
    try:
        retry_at = parsedate_to_datetime(retry_after)

        if retry_at.tzinfo is None:
            retry_at = retry_at.replace(tzinfo=timezone.utc)

        return max(
            0.0,
            (retry_at - datetime.now(timezone.utc)).total_seconds()
        )

    except (TypeError, ValueError, OverflowError):
        return None

    
# ============================================================
# FUNCTION: request_current_prediction_locations
# PURPOSE: Retrieve NOAA's current geographic hierarchy.
# ARGS: None
# RETURNS: List of dictionaries containing geographic groups.
# ============================================================

def request_current_prediction_locations():
    
    response = requests.get(
        "https://api.tidesandcurrents.noaa.gov/"
        "mdapi/prod/webapi/current_geo_groups.json",
        timeout=30
    )
    response.raise_for_status()
    return response.json()["currPredGeoGroupList"]


# ============================================================
# FUNCTION: get_available_locations
# PURPOSE: Build the available NOAA regions, states, and stations.
# ARGS: data - List of dictionaries from the NOAA geographic API.
# RETURNS: Nested dictionary of regions, states, and stations.
# ============================================================


def get_available_locations(data):
    """
    Build the region -> state -> stations hierarchy.

    Traverse all group levels below each state so stations are found
    regardless of their depth in NOAA's geographic hierarchy.
    """

    # Index every row by its parent group ID.
    children_by_parent = {}

    for row in data:
        parent_id = row.get("parentGroupID")
        if parent_id is not None:
            children_by_parent.setdefault(str(parent_id), []).append(row)

    # Level 1 = regions
    # Level 2 = states
    locations = {
        row["groupName"]: {
            "id": row["groupID"],
            "states": {}
        }
        for row in data
        if row.get("level") == "1"
    }

    for region_value in locations.values():

        # Find the states belonging to this region.
        for row in data:
            if (
                row.get("level") == "2"
                and str(row.get("parentGroupID")) == str(region_value["id"])
            ):
                state_name = row["groupName"]

                state_value = {
                    "id": row["groupID"],
                    "stations": {}
                }

                # Traverse every descendant group below this state.
                groups_to_visit = [str(row["groupID"])]
                visited_groups = set()

                while groups_to_visit:
                    current_group_id = groups_to_visit.pop()

                    if current_group_id in visited_groups:
                        continue

                    visited_groups.add(current_group_id)

                    for child in children_by_parent.get(current_group_id, []):

                        # A row with a stationID is a station.
                        station_id = child.get("stationID")

                        if station_id:
                            state_value["stations"][station_id] = child

                        # Otherwise, continue down into the child group.
                        else:
                            child_group_id = child.get("groupID")

                            if child_group_id is not None:
                                groups_to_visit.append(str(child_group_id))

                region_value["states"][state_name] = state_value

    return locations


# ============================================================
# FUNCTION: select_region
# PURPOSE: Prompt the user to select a NOAA geographic region.
# ARGS: regions - Nested dictionary of available NOAA regions.
# RETURNS: Name of the selected region.
# ============================================================

def select_region(regions):

    region_names = list(regions.keys())

    print("\nSelect a region:\n")

    for number, region_name in enumerate(region_names, start=1):
        print(f"{number}. {region_name}")

    while True:
        choice = input("\nEnter region number: ").strip()

        if choice.isdigit() and 1 <= int(choice) <= len(region_names):
            return region_names[int(choice) - 1]

        print("Invalid selection. Please enter a listed region number.")


# ============================================================
# FUNCTION: select_states
# PURPOSE: Prompt the user to select states within a region.
# ARGS:
#     regions - Nested dictionary of available NOAA regions.
#     selected_region - Name of the selected region.
# RETURNS: List of selected state names, or None for all states.
# ============================================================

def select_states(regions, selected_region):

    state_names = list(regions[selected_region]["states"].keys())

    print(f"\nSelect states in {selected_region}:\n")

    for number, state_name in enumerate(state_names, start=1):
        print(f"{number}. {state_name}")

    print("\nEnter state numbers separated by commas, or A for all states.")

    while True:
        choices = input("\nEnter selection: ").strip().upper()

        if choices == "A":
            return None

        try:
            selected_numbers = [
                int(number)
                for number in choices.replace(",", " ").split()
            ]
            if (
                selected_numbers
                and len(selected_numbers) == len(set(selected_numbers))
                and all(1 <= number <= len(state_names) for number in selected_numbers)
            ):
                return [state_names[number - 1] for number in selected_numbers]

        except ValueError:
            pass

        print("Invalid selection. Enter valid state numbers separated by commas, or A.")


# ============================================================
# FUNCTION: get_current_prediction_stations
# PURPOSE: Build a DataFrame containing all NOAA current-prediction stations.
# ARGS: locations - Nested dictionary of NOAA geographic locations.
# RETURNS: Pandas DataFrame containing station records.
# ============================================================

def get_current_prediction_stations(locations):

    stations = []

    for region_name, region_data in locations.items():

        for state_name, state_data in region_data["states"].items():

            for station in state_data["stations"].values():

                # Skip entries without a station ID.
                if not station.get("stationID"):
                    continue

                stations.append({
                    "region": region_name,
                    "state": state_name,
                    "station_id": station["stationID"],
                    "station_name": station["stationName"],
                    "lat": pd.to_numeric(station.get("lat"), errors="coerce"),
                    "lon": pd.to_numeric(station.get("lon"), errors="coerce"),
                    "bin": station.get("bin"),
                    "bin_type": station.get("binType"),
                    "ref_station_id": station.get("refStationID"),
                    "ref_bin": station.get("refBin"),
                    "length": station.get("len"),
                })

    return pd.DataFrame(stations)


# ============================================================
# FUNCTION: filter_stations
# PURPOSE: Filter NOAA stations by selected region and states.
# ARGS:
#     df - DataFrame containing NOAA station records.
#     selected_region - Name of the selected region.
#     selected_states - List of selected states, or None for all.
# RETURNS: Filtered pandas DataFrame of station records.
# ============================================================

def filter_stations(df, selected_region, selected_states=None):

    filtered = df[df["region"] == selected_region].copy()

    if selected_states is not None:
        filtered = filtered[filtered["state"].isin(selected_states)]

    return filtered


# ============================================================
# FUNCTION: print_available_locations
# PURPOSE: Display NOAA regions, states, and stations.
# ARGS: locations - Nested dictionary of NOAA geographic locations.
# RETURNS: None. Prints the geographic hierarchy.
# ============================================================

def print_available_locations(locations):

    print("\n", "=" * 60, "\n Locations and Stations\n", "=" * 60)

    for region_name in locations.keys():
        print(" ", region_name)
        for state_name in locations[region_name]["states"].keys():
            print("  ", state_name)
            for station_id in locations[region_name]["states"][state_name]["stations"].keys():
                print("   ", station_id)


# ============================================================
# FUNCTION: get_unique_stations
# PURPOSE: Remove duplicate station IDs.
# ARGS: df - DataFrame containing selected station records.
# RETURNS: DataFrame containing one record per station ID.
# ============================================================

def get_unique_stations(df):

    return df.drop_duplicates(subset=["station_id"]).copy()


# ============================================================
# FUNCTION: validate_year
# PURPOSE: Validate the requested dataset year.
# ARGS: value - Year supplied as a four-digit string.
# RETURNS: Validated year as an integer.
# ============================================================

def validate_year(value):

    if len(value) != 4 or not value.isdigit():
        raise argparse.ArgumentTypeError(
            "Please enter a four-digit year, such as 2026."
        )

    year = int(value)
    current_year = date.today().year

    minimum_year = current_year - 1
    maximum_year = current_year + 3

    if not minimum_year <= year <= maximum_year:
        raise argparse.ArgumentTypeError(
            f"Year must be between {minimum_year} and {maximum_year}."
        )

    return year


# ============================================================
# FUNCTION: get_station_metadata
# PURPOSE: Retrieve or download NOAA current-prediction station metadata.
# ARGS: stations_df - DataFrame of selected, unique stations.
# RETURNS: DataFrame containing metadata for the selected stations.
# NOTES: Full metadata is cached for 30 days.
# ============================================================


def get_station_metadata(stations_df):

    project_folder = Path(__file__).resolve().parent
    today = date.today()

    # Find existing metadata cache files.
    metadata_files = sorted(
        project_folder.glob("station_metadata_*.json"),
        reverse=True
    )

    metadata_data = None
    valid_cache = None

    # Selected station IDs must all be present in the metadata.
    selected_ids = set(stations_df["station_id"].astype(str))

    def validate_metadata(data):

        if not isinstance(data, dict) or not isinstance(data.get("stations"), list):
            raise ValueError(
                "Expected a dictionary containing a 'stations' list."
            )

        metadata_df = pd.DataFrame(data["stations"])

        if "id" not in metadata_df.columns:
            raise ValueError(
                "NOAA station metadata does not contain an 'id' field."
            )

        available_ids = set(
            metadata_df["id"].dropna().astype(str)
        )

        missing_ids = sorted(selected_ids - available_ids)

        if missing_ids:
            raise ValueError(
                f"NOAA metadata is missing {len(missing_ids)} selected "
                f"station(s): {', '.join(missing_ids)}"
            )

        return metadata_df

    # Check whether an existing cache is less than 30 days old.
    for metadata_file in metadata_files:

        try:
            file_date_text = metadata_file.stem.replace(
                "station_metadata_", ""
            )
            file_date = date.fromisoformat(
                file_date_text.replace("_", "-")
            )

            age = today - file_date

            if timedelta(days=0) <= age < timedelta(days=30):
                valid_cache = metadata_file
                break

        except ValueError:
            continue

    # Try reading and validating the existing cache.
    if valid_cache is not None:

        try:
            print(f"\nReading cached NOAA metadata: {valid_cache.name}")

            with valid_cache.open("r", encoding="utf-8") as file:
                metadata_data = json.load(file)

            metadata_df = validate_metadata(metadata_data)

        except (OSError, json.JSONDecodeError, ValueError) as error:

            print(f"Cached metadata is invalid: {error}")
            print("A fresh NOAA metadata download will be attempted.")

            metadata_data = None
            metadata_df = None
            valid_cache = None

    else:
        metadata_df = None

    # Download fresh metadata if no usable cache was found.
    if metadata_df is None:

        print("\nDownloading NOAA station metadata")

        url = (
            "https://api.tidesandcurrents.noaa.gov/"
            "mdapi/prod/webapi/stations.json"
        )

        response = requests.get(
            url,
            params={
                "type": "currentpredictions",
                "units": "english",
            },
            timeout=30,
        )

        response.raise_for_status()

        metadata_data = response.json()

        # Validate the new response BEFORE changing any cache files.
        metadata_df = validate_metadata(metadata_data)

        # Save to a temporary file first.
        filename = f"station_metadata_{today:%Y_%m_%d}.json"
        metadata_path = project_folder / filename
        temp_path = metadata_path.with_name(metadata_path.name + ".tmp")

        try:
            with temp_path.open("w", encoding="utf-8") as file:
                json.dump(metadata_data, file, indent=2)

            # Replace the dated cache only after the write succeeds.
            temp_path.replace(metadata_path)

        finally:
            # Remove an unfinished temporary file if one remains.
            if temp_path.exists():
                temp_path.unlink()

        print(f"Saved NOAA metadata: {filename}")

    # Retain only the cache that was successfully used or saved.
    # Do this only after metadata has passed validation.
    for metadata_file in metadata_files:
        if metadata_file != valid_cache:
            if metadata_df is not None and metadata_file.exists():
                metadata_file.unlink()

    # Retain only the stations selected by the user.
    metadata_df = metadata_df[
        metadata_df["id"].astype(str).isin(selected_ids)
    ].copy()

    return metadata_df


# ============================================================
# FUNCTION: print_station_metadata
# PURPOSE: Display NOAA metadata and station classifications.
# ARGS: metadata_df - DataFrame containing selected station metadata.
# RETURNS: None. Prints station metadata and classification counts.
# ============================================================

def print_station_metadata(metadata_df):

    print("\nNOAA Station Metadata:")

    columns = [
        "id",
        "name",
        "type",
        "currbin",
        "depth",
        "depthType",
    ]

    # Display only columns available in the metadata.
    available_columns = [
        column for column in columns
        if column in metadata_df.columns
    ]

    print(metadata_df[available_columns].to_string(index=False))

    if "type" in metadata_df.columns:
        print("\nNOAA Metadata Record Classifications:")
        print(metadata_df["type"].value_counts().to_string())
        print("\nUnique Station IDs by Classification:")

        if "id" in metadata_df.columns:
            unique_counts = (
                metadata_df.groupby("type")["id"]
                .nunique()
            )
            print(unique_counts.to_string())

        print("\nTotal unique NOAA station IDs:", metadata_df["id"].nunique())


# ============================================================
# FUNCTION: select_harmonic_stations
# PURPOSE: Identify unique stations selected for harmonic downloads.
# ARGS:
#     stations_df - DataFrame of selected unique stations.
#     metadata_df - NOAA metadata for selected stations.
# RETURNS: DataFrame containing selected harmonic stations.
# ============================================================

def select_harmonic_stations(stations_df, metadata_df):

    harmonic_ids = set(
        metadata_df.loc[
            metadata_df["type"].astype(str).str.strip().str.upper()
            .isin(["H", "HARMONIC"]),
            "id"
        ].astype(str)
    )

    harmonic_stations = stations_df[
        stations_df["station_id"].astype(str).isin(harmonic_ids)
    ].drop_duplicates(subset=["station_id"]).copy()

    return harmonic_stations


# ============================================================
# FUNCTION: select_subordinate_stations
# PURPOSE: Identify unique stations selected for subordinate downloads.
# ARGS:
#     stations_df - DataFrame of selected unique stations.
#     metadata_df - NOAA metadata for selected stations.
# RETURNS: DataFrame containing selected subordinate stations.
# ============================================================

def select_subordinate_stations(stations_df, metadata_df):

    subordinate_ids = set(
        metadata_df.loc[
            metadata_df["type"].astype(str).str.strip().str.upper()
            .isin(["S", "SUBORDINATE"]),
            "id"
        ].astype(str)
    )

    subordinate_stations = stations_df[
        stations_df["station_id"].astype(str).isin(subordinate_ids)
    ].drop_duplicates(subset=["station_id"]).copy()

    return subordinate_stations


# ============================================================
# FUNCTION: create_station_folders
# PURPOSE: Create folders only for selected download operations.
# ARGS:
#     download_selections - Dictionary of download types and
#                           their selected station DataFrames.
# RETURNS: Path to the newly created stations output folder.
# ============================================================

def create_station_folders(download_selections):

    project_folder = Path(__file__).resolve().parent
    output_folder = project_folder / "stations"

    folders_to_create = set()

    for suffix, stations_df in download_selections.items():

        if "station_id" not in stations_df.columns:
            raise ValueError(
                f"Missing station_id column for download type {suffix}."
            )

        station_ids = (
            stations_df["station_id"]
            .astype(str)
            .drop_duplicates()
        )

        for station_id in station_ids:
            folders_to_create.add(f"{station_id}_{suffix}")

    # Remove the previous dataset, if it exists.
    if output_folder.exists():
        shutil.rmtree(output_folder)

    # Create the output folder and required station folders.
    output_folder.mkdir(parents=True)

    for folder_name in sorted(folders_to_create):
        (output_folder / folder_name).mkdir()

    print(
        f"\nCreated {len(folders_to_create):,} folders "
        f"for the selected downloads."
    )

    return output_folder


# ============================================================
# FUNCTION: create_station_reference_files
# PURPOSE: Create a GPX waypoint file and individual station
#          text files using the cached NOAA metadata JSON.
# ARGS:
#     download_selections - Selected harmonic and subordinate stations.
#     output_folder - Path to the stations output folder.
# RETURNS: None. Creates the GPX and TXT reference files.
# ============================================================

def create_station_reference_files(download_selections, output_folder):

    project_folder = Path(__file__).resolve().parent

    # Locate the existing NOAA metadata JSON file.
    metadata_files = sorted(
        project_folder.glob("station_metadata_*.json"),
        reverse=True
    )

    if not metadata_files:
        raise FileNotFoundError(
            "No NOAA station metadata JSON file was found."
        )

    metadata_path = metadata_files[0]

    print(f"\nReading station reference data: {metadata_path.name}")

    with metadata_path.open("r", encoding="utf-8") as file:
        metadata_data = json.load(file)

    # Build a lookup of selected station IDs and their types.
    selected_stations = {}

    for suffix, stations_df in download_selections.items():

        if suffix not in ("H", "S"):
            continue

        for station_id in stations_df["station_id"].astype(str):
            selected_stations[station_id] = suffix

    # Set up the GPX document.
    gpx_namespace = "http://www.topografix.com/GPX/1/1"
    ET.register_namespace("", gpx_namespace)

    def gpx_tag(name):
        return f"{{{gpx_namespace}}}{name}"

    root = ET.Element(
        gpx_tag("gpx"),
        {
            "version": "1.1",
            "creator": "NewStations"
        }
    )

    processed_stations = set()

    # Process the NOAA metadata records.
    for station in metadata_data["stations"]:

        station_id = str(station["id"])

        if station_id not in selected_stations:
            continue

        # Avoid duplicate waypoints for the same station.
        if station_id in processed_stations:
            continue

        processed_stations.add(station_id)

        station_type = selected_stations[station_id]
        station_name = str(station["name"])
        latitude = float(station["lat"])
        longitude = float(station["lng"])

        folder_name = f"{station_id}_{station_type}"
        station_folder = output_folder / folder_name

        # Add the station waypoint to the GPX file.
        waypoint = ET.SubElement(
            root,
            gpx_tag("wpt"),
            {
                "lat": str(latitude),
                "lon": str(longitude)
            }
        )

        ET.SubElement(waypoint, gpx_tag("name")).text = station_id
        ET.SubElement(waypoint, gpx_tag("desc")).text = station_name
        ET.SubElement(waypoint, gpx_tag("sym")).text = "Symbol-Spot-Orange"
        ET.SubElement(waypoint, gpx_tag("type")).text = station_type

        # Create the individual station text file.
        station_id = folder_name.rsplit("_", 1)[0]
        text_path = station_folder / f"{station_id}.txt"
        
        with text_path.open("w", encoding="utf-8") as file:
            file.write(f"Station ID: {station_id}\n")
            file.write(f"Station Name: {station_name}\n")
            file.write(f"Station Type: {station_type}\n")
            file.write(f"Latitude: {latitude}\n")
            file.write(f"Longitude: {longitude}\n")

    # Write the combined GPX file.
    gpx_path = output_folder / "stations.gpx"

    tree = ET.ElementTree(root)
    ET.indent(tree, space="    ")

    tree.write(
        gpx_path,
        encoding="utf-8",
        xml_declaration=True
    )

    print(
        f"\nCreated station reference files for "
        f"{len(processed_stations)} stations."
    )

# ============================================================
# FUNCTION: get_download_date_range
# PURPOSE: Calculate the buffered date range for NOAA downloads.
# ARGS:
#     year - Requested dataset year.
# RETURNS:
#     start_date - First date to download.
#     end_date - Last date to download.
# ============================================================

def get_download_date_range(year):

    # Define the target dataset period.
    target_start_date = date(
        year - 1, DATASET_START_MONTH, DATASET_START_DAY
    )
    target_end_date = date(
        year + 1, DATASET_END_MONTH, DATASET_END_DAY
    )

    # Extend the raw download period for interpolation support.
    start_date = target_start_date - timedelta(
        days=FRONT_BUFFER_DAYS
    )
    end_date = target_end_date + timedelta(
        days=BACK_BUFFER_DAYS
    )

    return start_date, end_date


# ============================================================
# FUNCTION: download_one_harmonic_station
# PURPOSE: Download and combine NOAA harmonic predictions for one station.
# ARGS:
#     station_id - NOAA station ID.
#     output_folder - Output folder path.
#     year - Requested dataset year.
# RETURNS: Station ID after successfully saving its prediction data.
# ============================================================


def audit_prediction_data(
    station_id,
    station_type,
    combined_df,
    empty_chunks,
    expected_interval_minutes=None,
):
    """Report data-quality problems without altering data."""

    timestamps = pd.to_datetime(combined_df["Time"], errors="coerce")
    invalid_times = int(timestamps.isna().sum())

    duplicate_columns = ["Time"]
    if station_type == "S" and "Bin" in combined_df.columns:
        duplicate_columns.append("Bin")

    duplicate_count = int(
        combined_df.duplicated(subset=duplicate_columns).sum()
    )

    if invalid_times:
        print(
            f"    WARNING: {station_id}: "
            f"{invalid_times:,} records have unparseable timestamps."
        )

    if duplicate_count:
        print(
            f"    WARNING: {station_id}: "
            f"{duplicate_count:,} duplicate records by "
            f"{', '.join(duplicate_columns)}."
        )

    if empty_chunks:
        print(
            f"    WARNING: {station_id}: "
            f"{len(empty_chunks)} requested date chunk(s) returned no records:"
        )
        for chunk_start, chunk_end in empty_chunks:
            print(
                f"      {chunk_start:%Y-%m-%d} through "
                f"{chunk_end:%Y-%m-%d}"
            )

    # Harmonic requests use a six-minute interval.
    # Subordinate max_slack predictions are event-based.
    if expected_interval_minutes is not None and timestamps.notna().sum() > 1:

        ordered = timestamps.dropna().sort_values().drop_duplicates()
        gaps = ordered.diff().dropna()

        expected = pd.Timedelta(minutes=expected_interval_minutes)
        large_gaps = gaps[gaps > expected * 1.5]

        if not large_gaps.empty:
            print(
                f"    WARNING: {station_id}: "
                f"{len(large_gaps):,} time gap(s) exceed "
                f"the {expected_interval_minutes}-minute interval "
                f"(1.5x tolerance); largest gap: {large_gaps.max()}."
            )

    elif station_type == "S":
        # No fixed-interval test for event-based predictions.
        pass


# ============================================================
# FUNCTION: download_one_harmonic_station
# PURPOSE: Download and combine NOAA harmonic surface-current
#          predictions using the surface-nearest bin.
# ARGS:
#     station_id - NOAA station ID.
#     output_folder - Output folder path.
#     year - Requested dataset year.
# RETURNS: Station ID after successfully saving its prediction data.
# ============================================================

def download_one_harmonic_station(station_id, output_folder, year):

    base_url = (
        "https://api.tidesandcurrents.noaa.gov/"
        "api/prod/datagetter"
    )

     # Get the buffered download date range.
    start_date, end_date = get_download_date_range(year)

    print(f"Downloading {station_id} (H)", flush=True)

    station_data = []
    empty_chunks = []
    chunk_start = start_date

    while chunk_start <= end_date:

        # Calculate the final day of the current month.
        next_month = (
            chunk_start.replace(day=28) + timedelta(days=4)
        ).replace(day=1)

        chunk_end = min(
            next_month - timedelta(days=1),
            end_date
        )

        # print(
        #     f"  {station_id}: {chunk_start:%Y-%m-%d} through "
        #     f"{chunk_end:%Y-%m-%d}"
        # )

        params = {
            "begin_date": chunk_start.strftime("%Y%m%d"),
            "end_date": chunk_end.strftime("%Y%m%d"),
            "station": station_id,
            "product": "currents_predictions",
            "time_zone": "gmt",
            "interval": "6",
            "vel_type": "default",
            "units": "english",
            "format": "csv",
            "application": "FairCurrents",
        }

        # General retry limit remains unchanged.
        max_retries = 3

        # Track retry counts independently.
        general_retries = 0
        rate_limit_retries = 0
        forbidden_retries = 0

        attempt = 0

        while True:

            attempt += 1

            try:
                wait_for_noaa_request_slot()

                global HTTP_REQUEST_COUNT
                global HTTP_RESPONSE_SECONDS
                global ACTIVE_HTTP_REQUESTS
                global MAX_ACTIVE_HTTP_REQUESTS

                with NOAA_PERFORMANCE_LOCK:

                    HTTP_REQUEST_COUNT += 1
                    ACTIVE_HTTP_REQUESTS += 1

                    MAX_ACTIVE_HTTP_REQUESTS = max(
                        MAX_ACTIVE_HTTP_REQUESTS,
                        ACTIVE_HTTP_REQUESTS
                    )

                http_start = time.monotonic()
                request_started_at = datetime.now(timezone.utc)

                response = None
                request_error = None

                try:

                    response = requests.get(
                        base_url,
                        params=params,
                        timeout=60,
                    )

                except requests.exceptions.RequestException as error:

                    request_error = str(error)
                    raise

                finally:

                    http_elapsed = time.monotonic() - http_start

                    log_entry = {
                        "started_at_utc": request_started_at.isoformat(),
                        "station_id": station_id,
                        "begin_date": params["begin_date"],
                        "end_date": params["end_date"],
                        "attempt": attempt,
                        "status_code": (
                            response.status_code
                            if response is not None else None
                        ),
                        "elapsed_seconds": round(http_elapsed, 3),
                        "error": request_error,
                    }

                    if response is not None and response.status_code == 403:
                        log_entry["response_headers"] = dict(response.headers)
                        log_entry["response_body"] = response.text[:2000]

                    with NOAA_PERFORMANCE_LOCK:

                        HTTP_RESPONSE_SECONDS += http_elapsed
                        ACTIVE_HTTP_REQUESTS -= 1
                        HTTP_REQUEST_LOG.append(log_entry)

            except requests.exceptions.Timeout:

                record_http_event("timeout_errors")

                if general_retries >= max_retries:
                    record_http_event("final_request_failures")
                    raise

                general_retries += 1
                record_http_event("retry_attempts")

                delay = 5 * (2 ** (general_retries - 1))

                print(
                    f"  {station_id}: Request timed out. "
                    f"Retry {general_retries}/{max_retries} "
                    f"in {delay} seconds."
                )

                time.sleep(delay)
                continue

            except requests.exceptions.ConnectionError:

                record_http_event("connection_errors")

                if general_retries >= max_retries:
                    record_http_event("final_request_failures")
                    raise

                general_retries += 1
                record_http_event("retry_attempts")

                delay = 5 * (2 ** (general_retries - 1))

                print(
                    f"  {station_id}: Connection problem. "
                    f"Retry {general_retries}/{max_retries} "
                    f"in {delay} seconds."
                )

                time.sleep(delay)
                continue

            # Handle HTTP 403 with an independent retry limit
            # and a shared cooldown across all workers.
            if response.status_code == 403:

                record_http_event("403_responses")

                if forbidden_retries >= NOAA_MAX_403_RETRIES:
                    record_http_event("final_request_failures")

                    raise RuntimeError(
                        f"NOAA returned HTTP 403 after "
                        f"{forbidden_retries + 1} attempts for station "
                        f"{station_id}: {response.text[:500]}"
                    )

                forbidden_retries += 1

                delay = min(
                    NOAA_INITIAL_403_BACKOFF
                    * (2 ** (forbidden_retries - 1)),
                    NOAA_MAX_403_BACKOFF
                )

                record_http_event("retry_attempts")

                set_noaa_backoff(delay)

                print(
                    f"NOAA returned HTTP 403 for {station_id}. "
                    f"All workers pausing for {delay:.1f} seconds. "
                    f"Retry {forbidden_retries}/"
                    f"{NOAA_MAX_403_RETRIES}."
                )

                continue

            # Handle HTTP 429 using NOAA's Retry-After header.
            if response.status_code == 429:

                record_http_event("429_responses")

                if general_retries >= max_retries:
                    record_http_event("final_request_failures")
                    response.raise_for_status()

                general_retries += 1

                delay = get_retry_after_seconds(response)

                if delay is None:
                    delay = 2 * (2 ** rate_limit_retries)

                rate_limit_retries += 1

                record_http_event("retry_attempts")

                set_noaa_backoff(delay)

                print(
                    f"NOAA rate limit (429). "
                    f"All workers pausing for {delay:.1f} seconds."
                )

                continue

            # Retry server errors with exponential backoff.
            if response.status_code >= 500:

                record_http_event("5xx_responses")

                if general_retries >= max_retries:
                    record_http_event("final_request_failures")
                    response.raise_for_status()

                general_retries += 1
                record_http_event("retry_attempts")

                delay = 5 * (2 ** (general_retries - 1))

                print(
                    f"NOAA server error ({response.status_code}). "
                    f"Retrying in {delay} seconds."
                )

                time.sleep(delay)
                continue

            # Other client errors are not retried.
            if 400 <= response.status_code < 500:

                record_http_event("other_4xx_responses")
                record_http_event("final_request_failures")

                response.raise_for_status()

            # Successful response: leave the retry loop.
            response.raise_for_status()
            break

        chunk_df = pd.read_csv(StringIO(response.text))
        chunk_df.columns = chunk_df.columns.str.strip()

        # Check that NOAA returned prediction data.
        if "Time" not in chunk_df.columns:
            raise ValueError(
                f"Unexpected NOAA response for station {station_id}: "
                f"{response.text[:500]}"
            )

        if not chunk_df.empty:
            station_data.append(chunk_df)
        else:
            empty_chunks.append((chunk_start, chunk_end))

        chunk_start = next_month

    if not station_data:
        raise ValueError(
            f"No harmonic prediction data returned for station {station_id}."
        )

    # Combine all monthly downloads and audit before removing duplicates.
    combined_df = pd.concat(station_data, ignore_index=True)
    audit_prediction_data(
        station_id, "H", combined_df, empty_chunks,
        expected_interval_minutes=6,
    )

    # Sort chronologically and remove duplicate timestamps.
    combined_df["_sort_time"] = pd.to_datetime(
        combined_df["Time"]
    )

    combined_df = (
        combined_df
        .sort_values("_sort_time")
        .drop_duplicates(subset=["Time"])
        .drop(columns=["_sort_time"])
    )

    # Save one CSV file in the station's folder.
    output_path = (
        output_folder / f"{station_id}_H"
        / f"raw_download_{station_id}.csv"
    )

    combined_df.to_csv(output_path, index=False)

    print(f"  {station_id}: Saved {len(combined_df):,} records")

    return station_id


# ============================================================
# FUNCTION: download_one_subordinate_station
# PURPOSE: Download and combine NOAA subordinate surface-current
#          predictions using the surface-nearest bin.
# ARGS:
#     station_id - NOAA station ID.
#     output_folder - Output folder path.
#     year - Requested dataset year.
# RETURNS: Station ID after successfully saving its prediction data.
# ============================================================

def download_one_subordinate_station(station_id, output_folder, year):

    base_url = (
        "https://api.tidesandcurrents.noaa.gov/"
        "api/prod/datagetter"
    )

    # Get the buffered download date range.
    start_date, end_date = get_download_date_range(year)

    print(f"Downloading {station_id} (S)", flush=True)

    station_data = []
    empty_chunks = []
    chunk_start = start_date

    while chunk_start <= end_date:

        # Calculate a request period of no more than one calendar year.
        chunk_end = min(
            chunk_start.replace(year=chunk_start.year + 1)
            - timedelta(days=1),
            end_date
        )

        # print(
        #     f"  {station_id}: {chunk_start:%Y-%m-%d} through "
        #     f"{chunk_end:%Y-%m-%d}"
        # )

        params = {
            "begin_date": chunk_start.strftime("%Y%m%d"),
            "end_date": chunk_end.strftime("%Y%m%d"),
            "station": station_id,
            "product": "currents_predictions",
            "time_zone": "gmt",
            "interval": "max_slack",
            "units": "english",
            "format": "csv",
            "application": "FairCurrents",
        }

        # General retry limit remains unchanged.
        max_retries = 3

        # Track retry counts independently.
        general_retries = 0
        rate_limit_retries = 0
        forbidden_retries = 0

        attempt = 0

        while True:

            attempt += 1

            try:
                wait_for_noaa_request_slot()

                global HTTP_REQUEST_COUNT
                global HTTP_RESPONSE_SECONDS
                global ACTIVE_HTTP_REQUESTS
                global MAX_ACTIVE_HTTP_REQUESTS

                with NOAA_PERFORMANCE_LOCK:

                    HTTP_REQUEST_COUNT += 1
                    ACTIVE_HTTP_REQUESTS += 1

                    MAX_ACTIVE_HTTP_REQUESTS = max(
                        MAX_ACTIVE_HTTP_REQUESTS,
                        ACTIVE_HTTP_REQUESTS
                    )

                http_start = time.monotonic()
                request_started_at = datetime.now(timezone.utc)

                response = None
                request_error = None

                try:

                    response = requests.get(
                        base_url,
                        params=params,
                        timeout=60,
                    )

                except requests.exceptions.RequestException as error:

                    request_error = str(error)
                    raise

                finally:

                    http_elapsed = time.monotonic() - http_start

                    log_entry = {
                        "started_at_utc": request_started_at.isoformat(),
                        "station_id": station_id,
                        "begin_date": params["begin_date"],
                        "end_date": params["end_date"],
                        "attempt": attempt,
                        "status_code": (
                            response.status_code
                            if response is not None else None
                        ),
                        "elapsed_seconds": round(http_elapsed, 3),
                        "error": request_error,
                    }

                    if response is not None and response.status_code == 403:
                        log_entry["response_headers"] = dict(response.headers)
                        log_entry["response_body"] = response.text[:2000]

                    with NOAA_PERFORMANCE_LOCK:

                        HTTP_RESPONSE_SECONDS += http_elapsed
                        ACTIVE_HTTP_REQUESTS -= 1
                        HTTP_REQUEST_LOG.append(log_entry)

            except requests.exceptions.Timeout:

                record_http_event("timeout_errors")

                if general_retries >= max_retries:
                    record_http_event("final_request_failures")
                    raise

                general_retries += 1
                record_http_event("retry_attempts")

                delay = 5 * (2 ** (general_retries - 1))

                print(
                    f"  {station_id}: Request timed out. "
                    f"Retry {general_retries}/{max_retries} "
                    f"in {delay} seconds."
                )

                time.sleep(delay)
                continue

            except requests.exceptions.ConnectionError:

                record_http_event("connection_errors")

                if general_retries >= max_retries:
                    record_http_event("final_request_failures")
                    raise

                general_retries += 1
                record_http_event("retry_attempts")

                delay = 5 * (2 ** (general_retries - 1))

                print(
                    f"  {station_id}: Connection problem. "
                    f"Retry {general_retries}/{max_retries} "
                    f"in {delay} seconds."
                )

                time.sleep(delay)
                continue

            # Handle HTTP 403 with an independent retry limit
            # and a shared cooldown across all workers.
            if response.status_code == 403:

                record_http_event("403_responses")

                if forbidden_retries >= NOAA_MAX_403_RETRIES:
                    record_http_event("final_request_failures")

                    raise RuntimeError(
                        f"NOAA returned HTTP 403 after "
                        f"{forbidden_retries + 1} attempts for station "
                        f"{station_id}: {response.text[:500]}"
                    )

                forbidden_retries += 1

                delay = min(
                    NOAA_INITIAL_403_BACKOFF
                    * (2 ** (forbidden_retries - 1)),
                    NOAA_MAX_403_BACKOFF
                )

                record_http_event("retry_attempts")

                set_noaa_backoff(delay)

                print(
                    f"NOAA returned HTTP 403 for {station_id}. "
                    f"All workers pausing for {delay:.1f} seconds. "
                    f"Retry {forbidden_retries}/"
                    f"{NOAA_MAX_403_RETRIES}."
                )

                continue

            # Handle HTTP 429 using NOAA's Retry-After header.
            if response.status_code == 429:

                record_http_event("429_responses")

                if general_retries >= max_retries:
                    record_http_event("final_request_failures")
                    response.raise_for_status()

                general_retries += 1

                delay = get_retry_after_seconds(response)

                if delay is None:
                    delay = 2 * (2 ** rate_limit_retries)

                rate_limit_retries += 1

                record_http_event("retry_attempts")

                set_noaa_backoff(delay)

                print(
                    f"NOAA rate limit (429). "
                    f"All workers pausing for {delay:.1f} seconds."
                )

                continue

            # Retry server errors with exponential backoff.
            if response.status_code >= 500:

                record_http_event("5xx_responses")

                if general_retries >= max_retries:
                    record_http_event("final_request_failures")
                    response.raise_for_status()

                general_retries += 1
                record_http_event("retry_attempts")

                delay = 5 * (2 ** (general_retries - 1))

                print(
                    f"NOAA server error ({response.status_code}). "
                    f"Retrying in {delay} seconds."
                )

                time.sleep(delay)
                continue

            # Other client errors are not retried.
            if 400 <= response.status_code < 500:

                record_http_event("other_4xx_responses")
                record_http_event("final_request_failures")

                response.raise_for_status()

            # Successful response: leave the retry loop.
            response.raise_for_status()
            break

        chunk_df = pd.read_csv(StringIO(response.text))
        chunk_df.columns = chunk_df.columns.str.strip()

        # Check that NOAA returned the expected subordinate data.
        required_columns = [
            "Time",
            "Velocity_Major",
            "meanFloodDir",
            "meanEbbDir",
            "Bin",
        ]

        missing_columns = [
            column for column in required_columns
            if column not in chunk_df.columns
        ]

        if missing_columns:
            raise ValueError(
                f"Unexpected NOAA response for subordinate station "
                f"{station_id}. Missing columns: {missing_columns}. "
                f"Response: {response.text[:500]}"
            )

        # Append this date-range download and record empty chunks.
        if not chunk_df.empty:
            station_data.append(chunk_df)
        else:
            empty_chunks.append((chunk_start, chunk_end))

        # Begin the next request on the day after this chunk ends.
        chunk_start = chunk_end + timedelta(days=1)

    if not station_data:
        raise ValueError(
            f"No subordinate prediction data returned "
            f"for station {station_id}."
        )

    # Combine all date-range downloads and audit before deduplication.
    combined_df = pd.concat(station_data, ignore_index=True)
    audit_prediction_data(
        station_id, "S", combined_df, empty_chunks,
    )

    # Sort chronologically and remove duplicate timestamps.
    combined_df["_sort_time"] = pd.to_datetime(
        combined_df["Time"]
    )

    combined_df = (
        combined_df
        .sort_values("_sort_time")
        .drop_duplicates(subset=["Time", "Bin"])
        .drop(columns=["_sort_time"])
    )

    # Save one CSV file in the subordinate station's folder.
    output_path = (
        output_folder / f"{station_id}_S"
        / f"raw_download_{station_id}.csv"
    )

    combined_df.to_csv(output_path, index=False)

    print(
        f"  {station_id}: Saved "
        f"{len(combined_df):,} surface-current records"
    )

    return station_id


# ============================================================
# FUNCTION: track_station_worker
# PURPOSE: Measure concurrent station workers.
# ARGS:
#     station_id - NOAA station ID.
#     output_folder - Output folder path.
#     year - Requested dataset year.
#     download_function - Function used to download the station.
# RETURNS: Result from the selected download function.
# ============================================================

def track_station_worker(
    station_id,
    output_folder,
    year,
    download_function
):

    global ACTIVE_WORKERS, MAX_ACTIVE_WORKERS

    with NOAA_PERFORMANCE_LOCK:
        ACTIVE_WORKERS += 1
        MAX_ACTIVE_WORKERS = max(
            MAX_ACTIVE_WORKERS,
            ACTIVE_WORKERS
        )

    try:
        return download_function(
            station_id,
            output_folder,
            year
        )

    finally:
        with NOAA_PERFORMANCE_LOCK:
            ACTIVE_WORKERS -= 1


# ============================================================
# FUNCTION: download_predictions
# PURPOSE: Coordinate NOAA harmonic and subordinate downloads.
# ARGS:
#     download_selections - Dictionary containing the selected
#                           harmonic ("H") and subordinate ("S")
#                           station DataFrames.
#     output_folder - Path to the stations output folder.
#     year - Requested dataset year.
# RETURNS: None. Saves one CSV file per downloadable station
#          and displays individual and overall download summaries.
# ============================================================

def download_predictions(
    download_selections,
    output_folder,
    year
):

    # Match each station selection with its appropriate downloader.
    station_groups = [
        (
            "Harmonic",
            download_selections["H"],
            download_one_harmonic_station
        ),
        (
            "Subordinate",
            download_selections["S"],
            download_one_subordinate_station
        )
    ]

    global NOAA_REQUEST_COUNT, LAST_NOAA_REQUEST_TIME
    global NOAA_BACKOFF_UNTIL
    global THROTTLE_WAIT_SECONDS
    global HTTP_REQUEST_COUNT, HTTP_RESPONSE_SECONDS
    global ACTIVE_HTTP_REQUESTS, MAX_ACTIVE_HTTP_REQUESTS
    global ACTIVE_WORKERS, MAX_ACTIVE_WORKERS

    # Initialize overall download measurements.
    overall_stations = 0
    overall_completed = 0
    overall_failed = []
    overall_elapsed = 0.0
    overall_throttle_wait = 0.0
    overall_http_requests = 0
    overall_http_time = 0.0
    overall_request_slots = 0
    overall_failure_counts = {
        event: 0 for event in HTTP_FAILURE_COUNTS
    }

    overall_max_active_workers = 0
    overall_max_concurrent_downloads = 0

    # Process harmonic and subordinate stations separately.
    for station_type, selected_stations, download_function in station_groups:

        station_ids = (
            selected_stations["station_id"]
            .astype(str)
            .drop_duplicates()
            .tolist()
        )

        total_stations = len(station_ids)
        overall_stations += total_stations

        print(
            f"\nStarting downloads for {total_stations:,} unique "
            f"{station_type} stations using {MAX_WORKERS} workers."
        )

        # Reset request and performance counters for this batch.
        NOAA_REQUEST_COUNT = 0
        LAST_NOAA_REQUEST_TIME = 0.0
        NOAA_BACKOFF_UNTIL = 0.0

        with NOAA_PERFORMANCE_LOCK:

            THROTTLE_WAIT_SECONDS = 0.0
            HTTP_REQUEST_COUNT = 0
            HTTP_RESPONSE_SECONDS = 0.0
            ACTIVE_HTTP_REQUESTS = 0
            MAX_ACTIVE_HTTP_REQUESTS = 0
            ACTIVE_WORKERS = 0
            MAX_ACTIVE_WORKERS = 0

            HTTP_REQUEST_LOG.clear()

            for event in HTTP_FAILURE_COUNTS:
                HTTP_FAILURE_COUNTS[event] = 0

        start_time = time.monotonic()

        completed = 0
        failed = []

        # Download stations concurrently.
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:

            futures = {
                executor.submit(
                    track_station_worker,
                    station_id,
                    output_folder,
                    year,
                    download_function
                ): station_id
                for station_id in station_ids
            }

            # Process results as each station finishes.
            for future in as_completed(futures):

                station_id = futures[future]

                try:
                    future.result()
                    completed += 1

                    print(
                        f"Progress: {completed:,}/{total_stations:,} "
                        f"{station_type} stations completed."
                    )

                except Exception as error:
                    failed.append((station_id, str(error)))

        elapsed_time = time.monotonic() - start_time

        # Capture performance, failure, and request measurements.
        with NOAA_PERFORMANCE_LOCK:

            throttle_wait = THROTTLE_WAIT_SECONDS
            http_requests = HTTP_REQUEST_COUNT
            http_time = HTTP_RESPONSE_SECONDS
            max_concurrent = MAX_ACTIVE_HTTP_REQUESTS
            max_active_workers = MAX_ACTIVE_WORKERS

            failure_counts = HTTP_FAILURE_COUNTS.copy()
            request_log = HTTP_REQUEST_LOG.copy()

        total_requests = NOAA_REQUEST_COUNT

        # Accumulate overall download measurements.
        overall_completed += completed
        overall_failed.extend(
            (station_type, station_id, error)
            for station_id, error in failed
        )

        overall_elapsed += elapsed_time
        overall_throttle_wait += throttle_wait
        overall_http_requests += http_requests
        overall_http_time += http_time
        overall_request_slots += total_requests

        overall_max_active_workers = max(
            overall_max_active_workers,
            max_active_workers
        )

        overall_max_concurrent_downloads = max(
            overall_max_concurrent_downloads,
            max_concurrent
        )

        for event, count in failure_counts.items():
            overall_failure_counts[event] += count

        # Save the detailed HTTP request diagnostic log.
        project_folder = Path(__file__).resolve().parent

        log_path = (
            project_folder
            / f"http_request_log_{station_type.lower()}.csv"
        )

        request_log_df = pd.DataFrame(request_log)

        if not request_log_df.empty:

            request_log_df["started_at_utc"] = pd.to_datetime(
                request_log_df["started_at_utc"],
                utc=True
            )

            request_log_df = (
                request_log_df
                .sort_values("started_at_utc")
                .reset_index(drop=True)
            )

        request_log_df.to_csv(log_path, index=False)

        print(f"HTTP diagnostic log saved to: {log_path}")
        print(f"Diagnostic requests recorded: {len(request_log):,}")

        # Calculate individual performance metrics.
        request_throughput = (
            http_requests / elapsed_time
            if elapsed_time > 0 else 0
        )

        average_http_time = (
            http_time / http_requests
            if http_requests > 0 else 0
        )

        average_throttle_wait = (
            throttle_wait / total_requests
            if total_requests > 0 else 0
        )

        # Display individual download summary.
        print(f"\nNOAA {station_type} Download Summary")
        print("-------------------------------------")
        print(f"Workers configured: {MAX_WORKERS}")
        print(f"Stations processed: {total_stations:,}")
        print(f"Successful stations: {completed:,}")
        print(f"Failed stations: {len(failed):,}")

        if failed:
            print("\nFailed Station Details:")
            for station_id, error in failed:
                print(f"  {station_id}: {error}")
        else:
            print("No station failures.")

        print("\nHTTP Failure and Retry Measurements")
        print("------------------------------------")
        print(f"HTTP 403 responses: {failure_counts['403_responses']:,}")
        print(f"HTTP 429 responses: {failure_counts['429_responses']:,}")
        print(f"HTTP 5xx responses: {failure_counts['5xx_responses']:,}")
        print(f"Other HTTP 4xx responses: {failure_counts['other_4xx_responses']:,}")
        print(f"Timeout errors: {failure_counts['timeout_errors']:,}")
        print(f"Connection errors: {failure_counts['connection_errors']:,}")
        print(f"Retry attempts: {failure_counts['retry_attempts']:,}")
        print(f"Final request failures: {failure_counts['final_request_failures']:,}")

        print(f"\nThrottle request slots: {total_requests:,}")
        print(f"Actual HTTP requests: {http_requests:,}")
        print(f"Total elapsed time: {elapsed_time / 60:.2f} minutes")

        print("\nPerformance Measurements")
        print("------------------------")
        print(f"Total throttle wait: {throttle_wait:.2f} seconds")
        print(f"Average throttle wait: {average_throttle_wait:.3f} seconds/request")
        print(f"Total HTTP response time: {http_time:.2f} seconds")
        print(f"Average HTTP response time: {average_http_time:.2f} seconds")
        print(f"Maximum active station workers: {max_active_workers}")
        print(f"Maximum concurrent downloads: {max_concurrent}")
        print(f"Request throughput: {request_throughput:.3f} requests/second")

    # Calculate overall performance metrics.
    overall_throughput = (
        overall_http_requests / overall_elapsed
        if overall_elapsed > 0 else 0
    )

    overall_average_http_time = (
        overall_http_time / overall_http_requests
        if overall_http_requests > 0 else 0
    )

    overall_average_throttle_wait = (
        overall_throttle_wait / overall_request_slots
        if overall_request_slots > 0 else 0
    )

    # Display combined download summary.
    print("\n\nOVERALL NOAA DOWNLOAD SUMMARY")
    print("==============================")
    print(f"Workers configured: {MAX_WORKERS}")
    print(f"Harmonic stations selected: {len(download_selections['H']['station_id'].drop_duplicates()):,}")
    print(f"Subordinate stations selected: {len(download_selections['S']['station_id'].drop_duplicates()):,}")
    print(f"Total stations processed: {overall_stations:,}")
    print(f"Successful stations: {overall_completed:,}")
    print(f"Failed stations: {len(overall_failed):,}")

    if overall_failed:
        print("\nFailed Station Details:")
        for station_type, station_id, error in overall_failed:
            print(f"  {station_type} {station_id}: {error}")
    else:
        print("No station failures.")

    print("\nCombined HTTP Failure and Retry Measurements")
    print("---------------------------------------------")
    print(f"HTTP 403 responses: {overall_failure_counts['403_responses']:,}")
    print(f"HTTP 429 responses: {overall_failure_counts['429_responses']:,}")
    print(f"HTTP 5xx responses: {overall_failure_counts['5xx_responses']:,}")
    print(f"Other HTTP 4xx responses: {overall_failure_counts['other_4xx_responses']:,}")
    print(f"Timeout errors: {overall_failure_counts['timeout_errors']:,}")
    print(f"Connection errors: {overall_failure_counts['connection_errors']:,}")
    print(f"Retry attempts: {overall_failure_counts['retry_attempts']:,}")
    print(f"Final request failures: {overall_failure_counts['final_request_failures']:,}")

    print(f"\nCombined throttle request slots: {overall_request_slots:,}")
    print(f"Combined actual HTTP requests: {overall_http_requests:,}")
    print(f"Combined elapsed time: {overall_elapsed / 60:.2f} minutes")

    print("\nCombined Performance Measurements")
    print("---------------------------------")
    print(f"Total throttle wait: {overall_throttle_wait:.2f} seconds")
    print(f"Average throttle wait: {overall_average_throttle_wait:.3f} seconds/request")
    print(f"Total HTTP response time: {overall_http_time:.2f} seconds")
    print(f"Average HTTP response time: {overall_average_http_time:.2f} seconds")
    print(f"Maximum active station workers: {overall_max_active_workers}")
    print(f"Maximum concurrent downloads: {overall_max_concurrent_downloads}")
    print(f"Request throughput: {overall_throughput:.3f} requests/second")


# ============================================================
# MAIN PROGRAM
# PURPOSE: Select stations, retrieve metadata, and prepare output folders.
# ARGS: Command-line year argument.
# RETURNS: None. Executes the station selection and folder preparation.
# ============================================================

if __name__ == "__main__":

    # Get and validate the requested year.
    parser = argparse.ArgumentParser(
        description="Download NOAA current prediction data."
    )
    parser.add_argument(
        "year",
        type=validate_year,
        help="Four-digit year for the dataset."
    )
    args = parser.parse_args()

    year = args.year

    locations = request_current_prediction_locations()
    regions = get_available_locations(locations)

    # Uncomment to display all NOAA regions, states, and stations.
    # print_available_locations(regions)

    # Build the complete NOAA station list.
    df = get_current_prediction_stations(regions)

    # Select region and states for data downloads.
    selected_region = select_region(regions)
    selected_states = select_states(regions, selected_region)

    # Filter stations by selection.
    filtered = filter_stations(df, selected_region, selected_states)

    # Remove duplicate station IDs.
    unique_stations = get_unique_stations(filtered)

    # Retrieve NOAA metadata for selected stations.
    station_metadata = get_station_metadata(unique_stations)

    # Display NOAA metadata record classifications in H, S, W order.
    classification_order = ["H", "S", "W"]

    print("\nNOAA Metadata Record Classifications:")
    record_counts = station_metadata["type"].value_counts()
    record_counts = record_counts.reindex(classification_order, fill_value=0)
    print(record_counts.to_string())

    print("\nUnique Station IDs by Classification:")
    unique_counts = (
        station_metadata.groupby("type")["id"]
        .nunique()
        .reindex(classification_order, fill_value=0)
    )
    print(unique_counts.to_string())

    # Select harmonic stations for downloading.
    harmonic_stations = select_harmonic_stations(
        unique_stations,
        station_metadata
    )

    harmonic_metadata = station_metadata[
        station_metadata["type"].astype(str).str.strip().str.upper()
        .isin(["H", "HARMONIC"])
    ].copy()
    
    # Select subordinate stations for downloading.
    subordinate_stations = select_subordinate_stations(
        unique_stations,
        station_metadata
    )

    subordinate_metadata = station_metadata[
        station_metadata["type"].astype(str).str.strip().str.upper()
        .isin(["S", "SUBORDINATE"])
    ].copy()

    harmonic_record_count = len(harmonic_metadata)
    harmonic_station_count = harmonic_stations["station_id"].nunique()
    subordinate_record_count = len(subordinate_metadata)
    subordinate_station_count = subordinate_stations["station_id"].nunique()

    print("\nHarmonic Station Selection:")
    print("Harmonic metadata records:", harmonic_record_count)
    print("Unique harmonic station IDs:", harmonic_station_count)
    print("\nSubordinate Station Selection:")
    print("Subordinate metadata records:", subordinate_record_count)
    print("Unique subordinate station IDs:", subordinate_station_count)
    print("Subordinate metadata records:", subordinate_record_count)
    print("Unique subordinate station IDs selected for download:", subordinate_station_count)
     
    # Create a fresh output folder with only selected download folders.
    download_selections = {
        "H": harmonic_stations,
        "S": subordinate_stations
    }

    output_folder = create_station_folders(download_selections)
    create_station_reference_files(download_selections, output_folder)

    # Display the overall station selection results.
    print("\nOverall Selection Summary")
    print("-------------------------")
    print("Selected year:", year)
    print("Selected region:", selected_region)
    print("Selected states:", selected_states or "All states")
    print("Selected station-state records:", filtered.shape[0])
    print("Unique selected station IDs:", unique_stations["station_id"].nunique())
    print("Harmonic metadata records:", harmonic_record_count)
    print("Harmonic stations selected:", harmonic_station_count)
    print("Subordinate metadata records:", subordinate_record_count)
    print("Subordinate stations selected:", subordinate_station_count)
    print("Total stations selected for download:", harmonic_station_count + subordinate_station_count)
    print("Output folder:", output_folder)
    print("Complete NOAA DataFrame shape:", df.shape)

    # Download harmonic and subordinate predictions.
    download_predictions(
        download_selections,
        output_folder,
        year
    )
