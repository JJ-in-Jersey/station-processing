
# ============================================================
# NOAA HARMONIC CONSTITUENT AND SUBORDINATE CORRECTIONS DOWNLOADER
#
# PURPOSE:
#     Download NOAA harmonic current constituents and
#     subordinate current prediction corrections.
#
# OUTPUT:
#     stations/
#         stations.gpx
#         STATIONID_H/
#             STATIONID.txt
#             station_metadata.json
#             harmonic_constants.json
#         STATIONID_S/
#             STATIONID.txt
#             station_metadata.json
#             subordinate_corrections.json
#
# IMPORTANT:
#     - Does not modify noaa_current_downloads.py.
#     - Does not delete an existing stations directory.
#     - Weak and variable stations are excluded.
#     - NOAA station ID capitalization is preserved.
# ============================================================


# ============================================================
# IMPORTS
# ============================================================

import json
import time
import threading

from datetime import date, datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import xml.etree.ElementTree as ET

import requests


# ============================================================
# CONFIGURATION
# ============================================================

BASE_URL = (
    "https://api.tidesandcurrents.noaa.gov/"
    "mdapi/prod/webapi"
)

OUTPUT_FOLDER = Path(__file__).resolve().parent / "stations"

MAX_WORKERS = 40
REQUEST_TIMEOUT = 30

NOAA_REQUEST_INTERVAL = 0.575

NOAA_MAX_403_RETRIES = 6
NOAA_INITIAL_403_BACKOFF = 2.0
NOAA_MAX_403_BACKOFF = 30.0

MAX_GENERAL_RETRIES = 3
GENERAL_RETRY_BACKOFF = 5.0

METADATA_CACHE_DAYS = 30


# ============================================================
# SHARED REQUEST MANAGEMENT
# ============================================================

NOAA_REQUEST_LOCK = threading.Lock()
NOAA_PERFORMANCE_LOCK = threading.Lock()

LAST_NOAA_REQUEST_TIME = 0.0
NOAA_BACKOFF_UNTIL = 0.0

NOAA_REQUEST_COUNT = 0
THROTTLE_WAIT_SECONDS = 0.0

HTTP_REQUEST_COUNT = 0
HTTP_RESPONSE_SECONDS = 0.0

ACTIVE_HTTP_REQUESTS = 0
MAX_ACTIVE_HTTP_REQUESTS = 0

ACTIVE_WORKERS = 0
MAX_ACTIVE_WORKERS = 0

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
# PURPOSE: Increment an HTTP event counter safely.
# ============================================================

def record_http_event(event):

    with NOAA_PERFORMANCE_LOCK:
        HTTP_FAILURE_COUNTS[event] += 1


# ============================================================
# FUNCTION: wait_for_noaa_request_slot
# PURPOSE: Enforce the global request interval and cooldown.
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

        time.sleep(wait_time)

    total_wait = time.monotonic() - wait_started

    with NOAA_PERFORMANCE_LOCK:
        THROTTLE_WAIT_SECONDS += total_wait


# ============================================================
# FUNCTION: set_noaa_backoff
# PURPOSE: Set a shared cooldown for all workers.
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
# PURPOSE: Interpret NOAA's Retry-After response header.
# ============================================================

def get_retry_after_seconds(response):

    retry_after = response.headers.get("Retry-After")

    if not retry_after:
        return None

    try:
        return max(0.0, float(retry_after))

    except ValueError:
        pass

    try:

        retry_at = parsedate_to_datetime(retry_after)

        if retry_at.tzinfo is None:
            retry_at = retry_at.replace(tzinfo=timezone.utc)

        return max(
            0.0,
            (
                retry_at - datetime.now(timezone.utc)
            ).total_seconds()
        )

    except (TypeError, ValueError, OverflowError):
        return None


# ============================================================
# FUNCTION: noaa_get
# PURPOSE: Make a throttled NOAA JSON request with retries.
# ARGS:
#     url - NOAA API URL.
#     params - Optional query parameters.
# RETURNS:
#     Decoded JSON response.
# ============================================================

def noaa_get(url, params=None):

    general_retries = 0
    forbidden_retries = 0
    rate_limit_retries = 0

    attempt = 0

    while True:

        attempt += 1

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

        request_started = time.monotonic()
        response = None
        request_exception = None

        try:

            response = requests.get(
                url,
                params=params,
                timeout=REQUEST_TIMEOUT
            )

        except requests.exceptions.RequestException as error:

            request_exception = error

        finally:

            elapsed = time.monotonic() - request_started

            log_entry = {
                "url": url,
                "attempt": attempt,
                "status_code": (
                    response.status_code
                    if response is not None else None
                ),
                "elapsed_seconds": round(elapsed, 3),
                "error": (
                    str(request_exception)
                    if request_exception else None
                )
            }

            if response is not None and response.status_code == 403:
                log_entry["response_body"] = response.text[:1000]

            with NOAA_PERFORMANCE_LOCK:

                HTTP_RESPONSE_SECONDS += elapsed
                ACTIVE_HTTP_REQUESTS -= 1

                HTTP_REQUEST_LOG.append(log_entry)

        # ----------------------------------------------------
        # Network errors
        # ----------------------------------------------------

        if request_exception is not None:

            if isinstance(
                request_exception,
                requests.exceptions.Timeout
            ):
                record_http_event("timeout_errors")

            elif isinstance(
                request_exception,
                requests.exceptions.ConnectionError
            ):
                record_http_event("connection_errors")

            else:
                record_http_event("final_request_failures")
                raise request_exception

            if general_retries >= MAX_GENERAL_RETRIES:

                record_http_event("final_request_failures")
                raise request_exception

            general_retries += 1

            delay = GENERAL_RETRY_BACKOFF * (
                2 ** (general_retries - 1)
            )

            record_http_event("retry_attempts")

            print(
                f"NOAA connection problem. "
                f"Retrying in {delay:.1f} seconds."
            )

            time.sleep(delay)
            continue

        # ----------------------------------------------------
        # HTTP 403
        # ----------------------------------------------------

        if response.status_code == 403:

            record_http_event("403_responses")

            if forbidden_retries >= NOAA_MAX_403_RETRIES:

                record_http_event("final_request_failures")
                response.raise_for_status()

            forbidden_retries += 1

            delay = min(
                NOAA_INITIAL_403_BACKOFF
                * (2 ** (forbidden_retries - 1)),
                NOAA_MAX_403_BACKOFF
            )

            record_http_event("retry_attempts")
            set_noaa_backoff(delay)

            print(
                f"NOAA HTTP 403. All workers pausing "
                f"{delay:.1f} seconds. "
                f"Retry {forbidden_retries}/"
                f"{NOAA_MAX_403_RETRIES}."
            )

            continue

        # ----------------------------------------------------
        # HTTP 429
        # ----------------------------------------------------

        if response.status_code == 429:

            record_http_event("429_responses")

            if general_retries >= MAX_GENERAL_RETRIES:

                record_http_event("final_request_failures")
                response.raise_for_status()

            general_retries += 1

            delay = get_retry_after_seconds(response)

            if delay is None:
                delay = 2.0 * (2 ** rate_limit_retries)

            rate_limit_retries += 1

            record_http_event("retry_attempts")
            set_noaa_backoff(delay)

            print(
                f"NOAA HTTP 429. All workers pausing "
                f"{delay:.1f} seconds."
            )

            continue

        # ----------------------------------------------------
        # HTTP 5xx
        # ----------------------------------------------------

        if response.status_code >= 500:

            record_http_event("5xx_responses")

            if general_retries >= MAX_GENERAL_RETRIES:

                record_http_event("final_request_failures")
                response.raise_for_status()

            general_retries += 1

            delay = GENERAL_RETRY_BACKOFF * (
                2 ** (general_retries - 1)
            )

            record_http_event("retry_attempts")

            print(
                f"NOAA server error {response.status_code}. "
                f"Retrying in {delay:.1f} seconds."
            )

            time.sleep(delay)
            continue

        # ----------------------------------------------------
        # Other HTTP errors
        # ----------------------------------------------------

        if 400 <= response.status_code < 500:

            record_http_event("other_4xx_responses")
            record_http_event("final_request_failures")

            response.raise_for_status()

        response.raise_for_status()

        try:
            return response.json()

        except ValueError as error:
            record_http_event("final_request_failures")

            raise ValueError(
                f"NOAA returned invalid JSON for {url}"
            ) from error


# ============================================================
# FUNCTION: run_concurrently
# PURPOSE: Run independent station downloads concurrently.
# ARGS:
#     items - Items to process.
#     worker - Function called for each item.
#     description - Description for progress reporting.
# RETURNS:
#     Results and failures.
# ============================================================

def run_concurrently(items, worker, description):

    global ACTIVE_WORKERS
    global MAX_ACTIVE_WORKERS

    results = []
    failures = []

    items = list(items)

    print(
        f"\nProcessing {len(items):,} {description} "
        f"using up to {MAX_WORKERS} workers."
    )

    def execute(item):

        global ACTIVE_WORKERS
        global MAX_ACTIVE_WORKERS

        with NOAA_PERFORMANCE_LOCK:

            ACTIVE_WORKERS += 1

            MAX_ACTIVE_WORKERS = max(
                MAX_ACTIVE_WORKERS,
                ACTIVE_WORKERS
            )

        try:
            return worker(item)

        finally:

            with NOAA_PERFORMANCE_LOCK:
                ACTIVE_WORKERS -= 1

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:

        futures = {
            executor.submit(execute, item): item
            for item in items
        }

        for future in as_completed(futures):

            item = futures[future]

            try:
                results.append(future.result())

            except Exception as error:

                failures.append({
                    "item": item,
                    "error": str(error)
                })

                print(f"FAILED: {item}: {error}")

    print(
        f"\n{description} complete: "
        f"{len(results):,} successful, "
        f"{len(failures):,} failed."
    )

    return {
        "results": results,
        "failures": failures
    }


# ============================================================
# FUNCTION: request_current_prediction_locations
# PURPOSE: Retrieve NOAA's geographic hierarchy.
# ============================================================

def request_current_prediction_locations():

    url = f"{BASE_URL}/current_geo_groups.json"

    data = noaa_get(url)

    return data["currPredGeoGroupList"]


# ============================================================
# FUNCTION: get_available_locations
# PURPOSE: Build the region/state/station hierarchy.
# ============================================================

def get_available_locations(data):

    locations = {
        row["groupName"]: {
            "id": row["groupID"],
            "states": {}
        }
        for row in data
        if row["level"] == "1"
    }

    for region in locations.values():

        for row in data:

            if (
                row["level"] == "2"
                and row["parentGroupID"] == region["id"]
            ):

                region["states"][row["groupName"]] = {
                    "id": row["groupID"],
                    "stations": {}
                }

    for region in locations.values():

        for state in region["states"].values():

            for row in data:

                if row["parentGroupID"] != state["id"]:
                    continue

                if row["level"] == "4":

                    state["stations"][row["stationID"]] = row

                elif row["level"] == "3":

                    for station in data:

                        if (
                            station["level"] == "4"
                            and station["parentGroupID"] == row["groupID"]
                        ):

                            state["stations"][
                                station["stationID"]
                            ] = station

    return locations


# ============================================================
# FUNCTION: select_region
# PURPOSE: Prompt for a NOAA geographic region.
# ============================================================

def select_region(locations):

    regions = list(locations)

    print("\nAvailable NOAA Regions:\n")

    for number, name in enumerate(regions, 1):
        print(f"{number}. {name}")

    while True:

        choice = input("\nSelect region number: ").strip()

        if choice.isdigit() and 1 <= int(choice) <= len(regions):
            return regions[int(choice) - 1]

        print("Invalid selection.")


# ============================================================
# FUNCTION: select_states
# PURPOSE: Prompt for one or more states.
# ============================================================

def select_states(locations, region_name):

    states = list(locations[region_name]["states"])

    print(f"\nAvailable States in {region_name}:\n")

    for number, name in enumerate(states, 1):
        print(f"{number}. {name}")

    print("\nEnter state numbers separated by commas, or A for all.")

    while True:

        choice = input("\nSelect states: ").strip().upper()

        if choice == "A":
            return states

        try:

            numbers = [
                int(value)
                for value in choice.replace(",", " ").split()
            ]

            if (
                numbers
                and len(numbers) == len(set(numbers))
                and all(1 <= n <= len(states) for n in numbers)
            ):

                return [states[n - 1] for n in numbers]

        except ValueError:
            pass

        print("Invalid selection.")


# ============================================================
# FUNCTION: get_selected_station_ids
# PURPOSE: Collect unique geographic station records.
#          Skip hierarchy records without a valid station ID.
# ============================================================

def get_selected_station_ids(locations, region_name, selected_states):

    stations = {}
    skipped_records = 0

    for state_name in selected_states:

        state_stations = (
            locations[region_name]["states"][state_name]["stations"]
        )

        for station_id, record in state_stations.items():

            if not station_id or not str(station_id).strip():

                skipped_records += 1
                continue

            station_id = str(station_id).strip()

            stations[station_id.upper()] = {
                "station_id": station_id,
                "station_name": record.get("stationName"),
                "lat": record.get("lat"),
                "lon": record.get("lon"),
                "region": region_name,
                "state": state_name
            }

    if skipped_records:
        print(
            f"Skipped {skipped_records} geographic records "
            f"without a station ID."
        )

    return stations


# ============================================================
# FUNCTION: get_station_metadata
# PURPOSE: Retrieve or load cached NOAA current-prediction
#          metadata, retaining records for selected and
#          additional reference station IDs.
# ============================================================

def get_station_metadata(
    selected_stations,
    additional_station_ids=None
):

    project_folder = Path(__file__).resolve().parent
    today = date.today()

    cache_files = sorted(
        project_folder.glob("station_metadata_*.json"),
        reverse=True
    )

    metadata_data = None
    valid_cache = None

    for cache_file in cache_files:

        try:

            date_text = cache_file.stem.replace(
                "station_metadata_", ""
            )

            cache_date = date.fromisoformat(
                date_text.replace("_", "-")
            )

            age = today - cache_date

            if timedelta(0) <= age < timedelta(
                days=METADATA_CACHE_DAYS
            ):

                valid_cache = cache_file
                break

        except ValueError:
            continue

    if valid_cache:

        print(f"\nReading cached metadata: {valid_cache.name}")

        with valid_cache.open("r", encoding="utf-8") as file:
            metadata_data = json.load(file)

    else:

        print("\nDownloading NOAA current-prediction metadata...")

        url = f"{BASE_URL}/stations.json"

        metadata_data = noaa_get(
            url,
            params={
                "type": "currentpredictions",
                "units": "english"
            }
        )

        filename = f"station_metadata_{today:%Y_%m_%d}.json"

        cache_path = project_folder / filename

        with cache_path.open("w", encoding="utf-8") as file:
            json.dump(metadata_data, file, indent=2)

        print(f"Saved metadata cache: {filename}")

    selected_ids = {
        str(station_id).upper()
        for station_id in selected_stations
    }

    additional_ids = {
        str(station_id).upper()
        for station_id in (additional_station_ids or [])
    }

    requested_ids = selected_ids | additional_ids

    records = [
        record
        for record in metadata_data["stations"]
        if str(record.get("id", "")).upper() in requested_ids
    ]

    return records


# ============================================================
# FUNCTION: classify_stations
# PURPOSE: Separate harmonic, subordinate, and weak stations.
# ============================================================

def classify_stations(metadata_records):

    results = {
        "H": {},
        "S": {},
        "W": {}
    }

    for record in metadata_records:

        station_type = str(
            record.get("type", "")
        ).upper()

        if station_type not in results:
            continue

        station_id = str(record["id"])

        results[station_type].setdefault(
            station_id.upper(), []
        ).append(record)

    return results



# =============================================================================
# REPORT HARMONIC STATIONS WITH BOTH B AND S DEPTH TYPES
# =============================================================================

def report_harmonic_depth_type_combinations(classifications):
    """
    Identify and report harmonic stations that have both:

        B = Below chart datum
        S = Below surface

    For each matching station, report all available bins, their depth types,
    and their documented depths.

    This report is informational only. It does not affect which bins are
    downloaded, saved, or selected for GPX waypoints.

    Args:
        classifications (dict): Station classifications returned by
            classify_stations().
    """

    print("\nHARMONIC STATIONS WITH BOTH B AND S BINS")
    print("========================================")

    both_types = []

    for station_id, records in classifications["H"].items():

        depth_types = {
            str(record.get("depthType", "U")).upper()
            for record in records
        }

        if "B" not in depth_types or "S" not in depth_types:
            continue

        both_types.append(station_id)

        print(f"\n{station_id}:")

        for record in records:
            print(
                f"  Bin {record.get('currbin', 'Unknown')}: "
                f"depthType={record.get('depthType', 'U')}, "
                f"depth={record.get('depth', 'Unknown')} ft"
            )

    print("\n----------------------------------------")
    print(
        f"Total harmonic stations with both B and S: "
        f"{len(both_types)}"
    )
    print("----------------------------------------")



# ============================================================
# FUNCTION: get_harmonic_bin_candidates
# PURPOSE: Order harmonic bins from shallowest to deepest
#          when NOAA provides a usable depth convention.
# ============================================================

def get_harmonic_bin_candidates(records):

    candidates = []

    for record in records:

        bin_number = record.get("currbin")

        if bin_number is None:
            continue

        try:
            bin_number = int(bin_number)
        except (ValueError, TypeError):
            continue

        depth = record.get("depth")
        depth_type = str(
            record.get("depthType", "U")
        ).upper()

        try:
            depth = float(depth)
        except (ValueError, TypeError):
            depth = None

        candidates.append({
            "bin": bin_number,
            "depth": depth,
            "depth_type": depth_type,
            "metadata": record
        })

    # Remove duplicate bin records.
    unique = {}

    for candidate in candidates:
        unique[candidate["bin"]] = candidate

    candidates = list(unique.values())

    # Both B (below chart datum) and S (below surface)
    # use increasing depth to represent deeper locations.
    if candidates and all(
        candidate["depth"] is not None
        and candidate["depth_type"] in ("B", "S")
        for candidate in candidates
    ):

        candidates.sort(
            key=lambda candidate: candidate["depth"]
        )

    else:

        # Unknown depth conventions: try NOAA's designated
        # current bin first. Do not assume bin numbering
        # indicates distance from the surface.
        candidates.sort(
            key=lambda candidate: (
                candidate["bin"] != int(
                    records[0].get("currbin", candidate["bin"])
                )
            )
        )

    return candidates


# ============================================================
# FUNCTION: download_harmonic_station
# PURPOSE: Retrieve harmonic constants for every available
#          bin at one geographic current station.
# NOTES:
#     Each bin is requested independently. A failed bin is
#     reported, but does not prevent other bins from downloading.
#     The original NOAA station ID capitalization is preserved.
# ============================================================

def download_harmonic_station(item):

    station_id, records = item

    # Preserve the original NOAA station ID capitalization.
    station_id = str(records[0]["id"])

    candidates = get_harmonic_bin_candidates(records)

    if not candidates:
        raise ValueError(
            "No harmonic bin candidates in NOAA metadata."
        )

    bin_results = []
    failed_bins = []

    url = f"{BASE_URL}/stations/{station_id}/harcon.json"

    for candidate in candidates:

        bin_number = candidate["bin"]

        try:

            data = noaa_get(
                url,
                params={
                    "units": "english",
                    "bin": bin_number
                }
            )

            constituents = data.get(
                "HarmonicConstituents", []
            )

            if not constituents:
                raise ValueError(
                    f"No constituents returned for bin {bin_number}."
                )

            returned_bins = {
                int(row["binNbr"])
                for row in constituents
                if row.get("binNbr") is not None
            }

            if returned_bins and returned_bins != {bin_number}:
                raise ValueError(
                    f"Unexpected returned bin numbers: {returned_bins}"
                )

            bin_results.append({
                "bin": bin_number,
                "depth": candidate["depth"],
                "depth_type": candidate["depth_type"],
                "constituent_count": len(constituents),
                "data": data
            })

            print(
                f"  {station_id}: downloaded bin {bin_number}, "
                f"{len(constituents)} constituents."
            )

        except Exception as error:

            failed_bins.append({
                "bin": bin_number,
                "error": str(error)
            })

            print(
                f"  {station_id}: bin {bin_number} failed: "
                f"{error}"
            )

    if not bin_results:
        raise RuntimeError(
            f"No usable harmonic bins downloaded for {station_id}."
        )

    return {
        "station_id": station_id,
        "bins": bin_results,
        "successful_bins": len(bin_results),
        "failed_bins": failed_bins
    }


# ============================================================
# FUNCTION: download_reference_harmonic_bin
# PURPOSE: Retrieve harmonic constants for one exact
#          subordinate reference station and bin.
# NOTES:
#     Downloads only the requested bin. Uses the existing
#     NOAA request management and retry handling.
# ============================================================

def download_reference_harmonic_bin(item):

    station_id, records, bin_number = item

    # Preserve the original NOAA station ID capitalization.
    station_id = str(records[0]["id"])

    bin_number = int(bin_number)

    url = f"{BASE_URL}/stations/{station_id}/harcon.json"

    data = noaa_get(
        url,
        params={
            "units": "english",
            "bin": bin_number
        }
    )

    constituents = data.get(
        "HarmonicConstituents", []
    )

    if not constituents:
        raise ValueError(
            f"No constituents returned for bin {bin_number}."
        )

    returned_bins = {
        int(row["binNbr"])
        for row in constituents
        if row.get("binNbr") is not None
    }

    if returned_bins and returned_bins != {bin_number}:
        raise ValueError(
            f"Unexpected returned bin numbers: {returned_bins}"
        )

    print(
        f"  {station_id}: downloaded reference bin "
        f"{bin_number}, {len(constituents)} constituents."
    )

    return {
        "station_id": station_id,
        "bins": [{
            "bin": bin_number,
            "depth": None,
            "depth_type": None,
            "constituent_count": len(constituents),
            "data": data
        }],
        "successful_bins": 1,
        "failed_bins": []
    }


# ============================================================
# FUNCTION: get_subordinate_offsets_url
# PURPOSE: Locate the NOAA current-prediction offsets resource.
# ============================================================

def get_subordinate_offsets_url(station_id, records):

    for record in records:

        resource = record.get("currentpredictionoffsets")

        if isinstance(resource, dict):

            self_url = resource.get("self")

            if self_url:
                return self_url

        elif isinstance(resource, str) and resource.startswith("http"):

            return resource

    # NOAA's current-prediction offsets resource uses the
    # station ID and its current-prediction bin in the path.
    bin_number = records[0].get("currbin")

    if bin_number is None:
        raise ValueError(
            f"No current-prediction bin found for {station_id}."
        )

    return (
        f"{BASE_URL}/stations/"
        f"{station_id}_{int(bin_number)}/currentpredictionoffsets.json"
    )


# ============================================================
# FUNCTION: download_subordinate_station
# PURPOSE: Retrieve NOAA subordinate current corrections.
# ============================================================

def download_subordinate_station(item):

    station_id, records = item

    # Preserve the original NOAA station ID capitalization.
    station_id = str(records[0]["id"])

    url = get_subordinate_offsets_url(
        station_id,
        records
    )

    data = noaa_get(url)

    # NOAA's response may contain the offsets directly or
    # inside a named collection.
    offsets = data.get("currentPredictionOffsets")

    if isinstance(offsets, list):

        if len(offsets) != 1:
            raise ValueError(
                f"Expected one correction record for {station_id}; "
                f"received {len(offsets)}."
            )

        offsets = offsets[0]

    elif not isinstance(offsets, dict):

        offsets = data.get("currentpredictionoffsets")

        if isinstance(offsets, list):

            if len(offsets) != 1:
                raise ValueError(
                    f"Expected one correction record for {station_id}."
                )

            offsets = offsets[0]

    if not isinstance(offsets, dict):

        # Some MDAPI responses expose the fields at the root.
        required_fields = (
            "refStationId",
            "refStationBin",
            "meanFloodDir",
            "meanEbbDir",
            "mfcTimeAdjMin",
            "sbeTimeAdjMin",
            "mecTimeAdjMin",
            "sbfTimeAdjMin",
            "mfcAmpAdj",
            "mecAmpAdj"
        )

        if all(field in data for field in required_fields):
            offsets = data

        else:
            raise ValueError(
                f"Could not locate subordinate corrections for "
                f"{station_id}. Response keys: {list(data.keys())}"
            )

    required_fields = (
        "refStationId",
        "refStationBin",
        "meanFloodDir",
        "meanEbbDir",
        "mfcTimeAdjMin",
        "sbeTimeAdjMin",
        "mecTimeAdjMin",
        "sbfTimeAdjMin",
        "mfcAmpAdj",
        "mecAmpAdj"
    )

    missing = [
        field for field in required_fields
        if field not in offsets
    ]

    if missing:
        raise ValueError(
            f"Missing subordinate correction fields for "
            f"{station_id}: {missing}"
        )

    print(
        f"  {station_id}: reference "
        f"{offsets['refStationId']} bin "
        f"{offsets['refStationBin']}."
    )

    return {
        "station_id": station_id,
        "data": data,
        "corrections": offsets
    }


# ============================================================
# FUNCTION: write_json
# PURPOSE: Write formatted JSON to a file.
# ============================================================

def write_json(path, data):

    with path.open("w", encoding="utf-8") as file:

        json.dump(
            data,
            file,
            indent=2
        )


# ============================================================
# FUNCTION: write_station_reference
# PURPOSE: Create the station ID text file.
# NOTES:
#     Harmonic station files describe one specific bin.
#     Subordinate station files describe their reference
#     station and NOAA correction values.
# ============================================================

def write_station_reference(
    folder,
    station_id,
    station,
    station_type,
    type_data
):

    path = folder / f"{station_id}.txt"

    with path.open("w", encoding="utf-8") as file:

        file.write(f"Station ID: {station_id}\n")
        file.write(
            f"Name: {station.get('name', station.get('station_name', ''))}\n"
        )
        file.write(f"Type: {station_type}\n")
        file.write(f"Latitude: {station.get('lat', '')}\n")
        file.write(f"Longitude: {station.get('lon', '')}\n")
        file.write(f"Region: {station.get('region', '')}\n")
        file.write(f"State: {station.get('state', '')}\n")

        if station_type == "H":

            file.write(f"Bin: {type_data['bin']}\n")

            file.write(
                f"Bin depth: {type_data['depth']}\n"
            )

            file.write(
                f"Depth type: {type_data['depth_type']}\n"
            )

            file.write(
                f"Number of constituents: "
                f"{type_data['constituent_count']}\n"
            )

        else:

            corrections = type_data["corrections"]

            file.write(
                f"Reference station ID: "
                f"{corrections['refStationId']}\n"
            )

            file.write(
                f"Reference station bin: "
                f"{corrections['refStationBin']}\n"
            )

            file.write(
                f"Mean flood direction: "
                f"{corrections['meanFloodDir']}\n"
            )

            file.write(
                f"Mean ebb direction: "
                f"{corrections['meanEbbDir']}\n"
            )

            file.write(
                f"Flood time adjustment: "
                f"{corrections['mfcTimeAdjMin']}\n"
            )

            file.write(
                f"Slack before ebb adjustment: "
                f"{corrections['sbeTimeAdjMin']}\n"
            )

            file.write(
                f"Ebb time adjustment: "
                f"{corrections['mecTimeAdjMin']}\n"
            )

            file.write(
                f"Slack before flood adjustment: "
                f"{corrections['sbfTimeAdjMin']}\n"
            )

            file.write(
                f"Flood amplitude adjustment: "
                f"{corrections['mfcAmpAdj']}\n"
            )

            file.write(
                f"Ebb amplitude adjustment: "
                f"{corrections['mecAmpAdj']}\n"
            )



# ============================================================
# FUNCTION: create_station_gpx
# PURPOSE: Create GPX waypoints for harmonic and subordinate
#          stations. Weak stations are excluded.
#
# NOTES:
#     Harmonic stations have already been filtered to include
#     only their selected shallowest, successfully downloaded
#     bin. Subordinate stations are included only when their
#     corrections were successfully downloaded.
#
#     Stations with missing or invalid coordinates are skipped
#     and reported.
# ============================================================

def create_station_gpx(output_folder, stations):

    root = ET.Element(
        "gpx",
        {
            "version": "1.1",
            "creator": "NOAA Harmonic Constituent Downloader",
            "xmlns": "http://www.topografix.com/GPX/1/1"
        }
    )

    waypoint_count = 0
    skipped_count = 0

    for station_type in ("H", "S"):

        for station in stations[station_type]:

            station_id = str(station["id"])

            try:
                lat = float(station["lat"])
                lon = float(station["lng"])

                if not (
                    -90 <= lat <= 90
                    and -180 <= lon <= 180
                ):
                    raise ValueError("Coordinates out of range.")

            except (TypeError, ValueError, KeyError):

                skipped_count += 1

                print(
                    f"GPX WARNING: {station_id}: "
                    "Missing or invalid coordinates. "
                    "Waypoint skipped."
                )

                continue

            waypoint = ET.SubElement(
                root,
                "wpt",
                {
                    "lat": str(lat),
                    "lon": str(lon)
                }
            )

            ET.SubElement(
                waypoint,
                "name"
            ).text = station_id

            ET.SubElement(
                waypoint,
                "desc"
            ).text = station.get("name", "")

            ET.SubElement(
                waypoint,
                "type"
            ).text = station_type

            ET.SubElement(
                waypoint,
                "sym"
            ).text = "Symbol-Pin-Green"

            waypoint_count += 1

    tree = ET.ElementTree(root)

    ET.indent(tree, space="  ")

    tree.write(
        output_folder / "stations.gpx",
        encoding="utf-8",
        xml_declaration=True
    )

    print(
        f"\nGPX created: {waypoint_count} waypoints, "
        f"{skipped_count} skipped."
    )


# ============================================================
# FUNCTION: save_station_results
# PURPOSE: Save station metadata, downloaded data, and
#          human-readable station information.
#
# NOTES:
#     Harmonic datasets receive one folder per station/bin.
#     Subordinate datasets receive one folder per station.
#     Reference bins are saved without duplicating geographic
#     harmonic datasets already downloaded.
#
#     GPX SHALLOWEST-BIN SELECTION POLICY:
#
#     1. ONE BIN:
#        Accept the only bin, regardless of depth type
#        (S, B, or U).
#
#     2. MULTIPLE BINS WITH S (BELOW SURFACE):
#        Prefer S bins. Select the one with the smallest
#        documented depth. Ignore B and U bins.
#
#     3. MULTIPLE BINS WITH NO S BINS:
#        If B (below chart datum) bins are available,
#        select the one with the smallest documented depth.
#
#     4. MULTIPLE BINS, ALL U (UNKNOWN):
#        Flag the station for review. Do not select a bin.
#
#     5. MISSING DEPTH:
#        When multiple bins of the preferred type exist,
#        compare only bins with documented depths. If none
#        have documented depths, flag the station.
#
#     6. DOWNLOAD REQUIREMENT:
#        The selected bin must have been successfully saved.
#        Otherwise, omit the station from the GPX.
#
#     All successfully downloaded bins are retained.
#     These rules affect GPX waypoint selection only.
# ============================================================

def save_station_results(
    selected_stations,
    classifications,
    harmonic_results,
    subordinate_results,
    reference_results,
    reference_metadata_records
):

    if OUTPUT_FOLDER.exists():

        raise FileExistsError(
            f"\nOutput folder already exists:\n{OUTPUT_FOLDER}\n\n"
            "Nothing has been changed. Move or rename the existing "
            "stations folder before running this downloader."
        )

    OUTPUT_FOLDER.mkdir(parents=True)

    # --------------------------------------------------------
    # Build harmonic and subordinate result lookups.
    # --------------------------------------------------------

    harmonic_lookup = {
        result["station_id"].upper(): result
        for result in harmonic_results
    }

    subordinate_lookup = {
        result["station_id"].upper(): result
        for result in subordinate_results
    }

    # --------------------------------------------------------
    # Build metadata lookup.
    #
    # First collect all reference metadata records, preserving
    # every bin record for each reference station.
    #
    # Then replace geographic H/S entries with their complete
    # classification records.
    # --------------------------------------------------------

    metadata_lookup = {}

    for record in reference_metadata_records:

        station_key = str(record["id"]).upper()

        metadata_lookup.setdefault(
            station_key,
            []
        ).append(record)

    for records in classifications["H"].values():

        station_key = str(records[0]["id"]).upper()

        metadata_lookup[station_key] = records

    for records in classifications["S"].values():

        station_key = str(records[0]["id"]).upper()

        metadata_lookup[station_key] = records

    # --------------------------------------------------------
    # Track folders already created to prevent duplicates.
    # --------------------------------------------------------

    saved_harmonic_folders = set()

    # --------------------------------------------------------
    # Save geographic harmonic stations.
    # Each successfully downloaded bin gets its own folder.
    # --------------------------------------------------------

    for lookup_id, records in classifications["H"].items():

        station_id = str(records[0]["id"])

        result = harmonic_lookup.get(
            station_id.upper()
        )

        if result is None:
            continue

        geographic = selected_stations[lookup_id]

        station = {
            **geographic,
            "name": records[0].get(
                "name",
                geographic.get("station_name")
            )
        }

        for bin_result in result["bins"]:

            bin_number = int(bin_result["bin"])

            folder_name = f"{station_id}_{bin_number}"

            folder = OUTPUT_FOLDER / folder_name

            folder.mkdir()

            write_json(
                folder / "station_metadata.json",
                records
            )

            write_json(
                folder / "harmonic_constants.json",
                bin_result["data"]
            )

            write_station_reference(
                folder,
                station_id,
                station,
                "H",
                bin_result
            )

            saved_harmonic_folders.add(
                (station_id.upper(), bin_number)
            )

    # --------------------------------------------------------
    # Save additional subordinate reference harmonic bins.
    # --------------------------------------------------------

    for result in reference_results:

        station_id = str(result["station_id"])

        station_key = station_id.upper()

        records = metadata_lookup.get(station_key)

        if not records:
            print(
                f"WARNING: Cannot save reference station "
                f"{station_id}: metadata unavailable."
            )
            continue

        record = records[0]

        station = {
            "name": record.get("name", ""),
            "lat": record.get("lat", ""),
            "lon": record.get(
                "lon",
                record.get("lng", "")
            ),
            "region": record.get("region", ""),
            "state": record.get("state", "")
        }

        for bin_result in result["bins"]:

            bin_number = int(bin_result["bin"])

            dataset_key = (
                station_key,
                bin_number
            )

            if dataset_key in saved_harmonic_folders:
                continue

            folder = (
                OUTPUT_FOLDER /
                f"{station_id}_{bin_number}"
            )

            if folder.exists():
                continue

            folder.mkdir()

            write_json(
                folder / "station_metadata.json",
                records
            )

            write_json(
                folder / "harmonic_constants.json",
                bin_result["data"]
            )

            write_station_reference(
                folder,
                station_id,
                station,
                "H",
                bin_result
            )

            saved_harmonic_folders.add(dataset_key)

    # --------------------------------------------------------
    # Save geographic subordinate stations.
    # --------------------------------------------------------

    for lookup_id, records in classifications["S"].items():

        station_id = str(records[0]["id"])

        result = subordinate_lookup.get(
            station_id.upper()
        )

        if result is None:
            continue

        geographic = selected_stations[lookup_id]

        station = {
            **geographic,
            "name": records[0].get(
                "name",
                geographic.get("station_name")
            )
        }

        folder = OUTPUT_FOLDER / station_id

        folder.mkdir()

        write_json(
            folder / "station_metadata.json",
            records
        )

        write_json(
            folder / "subordinate_corrections.json",
            result["data"]
        )

        write_station_reference(
            folder,
            station_id,
            station,
            "S",
            result
        )

    # --------------------------------------------------------
    # Prepare geographic station information for GPX.
    # --------------------------------------------------------

    geographic_lookup = {}

    for lookup_id, station_data in selected_stations.items():

        station_key = str(lookup_id).upper()

        geographic_lookup[station_key] = station_data

    # --------------------------------------------------------
    # Identify all harmonic stations that may be represented
    # in the GPX:
    #
    # - Geographic harmonic stations.
    # - Additional reference stations.
    #
    # A station is included only if its selected bin was saved.
    # --------------------------------------------------------

    harmonic_station_keys = {
        str(records[0]["id"]).upper()
        for records in classifications["H"].values()
    }

    harmonic_station_keys.update(
        str(result["station_id"]).upper()
        for result in reference_results
    )

    gpx_harmonic_stations = []

    for station_key in sorted(harmonic_station_keys):

        records = metadata_lookup.get(station_key)

        if not records:
            continue

        candidates = get_harmonic_bin_candidates(records)

        if not candidates:
            print(
                f"GPX WARNING: {station_key}: "
                "No usable bin metadata."
            )
            continue

        # ----------------------------------------------------
        # Apply the documented shallowest-bin selection rules.
        # ----------------------------------------------------

        selected_candidate = None

        if len(candidates) == 1:

            # A single bin is accepted regardless of depth type.
            selected_candidate = candidates[0]

        else:

            surface_candidates = [
                candidate
                for candidate in candidates
                if candidate["depth_type"] == "S"
            ]

            chart_candidates = [
                candidate
                for candidate in candidates
                if candidate["depth_type"] == "B"
            ]

            if surface_candidates:

                # Prefer surface-referenced bins.
                documented = [
                    candidate
                    for candidate in surface_candidates
                    if candidate["depth"] is not None
                ]

                if documented:

                    selected_candidate = min(
                        documented,
                        key=lambda candidate: candidate["depth"]
                    )

                else:

                    print(
                        f"GPX WARNING: {station_key}: "
                        "Surface bins have no documented depths."
                    )

            elif chart_candidates:

                # No surface-referenced bins: use chart datum.
                documented = [
                    candidate
                    for candidate in chart_candidates
                    if candidate["depth"] is not None
                ]

                if documented:

                    selected_candidate = min(
                        documented,
                        key=lambda candidate: candidate["depth"]
                    )

                else:

                    print(
                        f"GPX WARNING: {station_key}: "
                        "Chart-datum bins have no documented depths."
                    )

            else:

                # Multiple bins with no recognized depth convention.
                print(
                    f"GPX WARNING: {station_key}: "
                    "Multiple bins have unknown depth types. "
                    "Station omitted from GPX."
                )

        if selected_candidate is None:
            continue

        selected_bin = int(
            selected_candidate["bin"]
        )

        # ----------------------------------------------------
        # Confirm that the selected bin was actually saved.
        # ----------------------------------------------------

        if (
            station_key,
            selected_bin
        ) not in saved_harmonic_folders:

            print(
                f"GPX WARNING: {station_key}: "
                f"selected bin {selected_bin} was not saved. "
                "Station omitted from GPX."
            )
            continue

        # ----------------------------------------------------
        # Build one waypoint record per physical station.
        # ----------------------------------------------------

        metadata = selected_candidate["metadata"]

        geographic = geographic_lookup.get(
            station_key,
            {}
        )

        gpx_harmonic_stations.append({
            "id": metadata.get("id", station_key),
            "name": metadata.get(
                "name",
                geographic.get("station_name", "")
            ),
            "lat": metadata.get(
                "lat",
                geographic.get("lat", "")
            ),
            "lng": metadata.get(
                "lng",
                metadata.get(
                    "lon",
                    geographic.get(
                        "lng",
                        geographic.get("lon", "")
                    )
                )
            )
        })

        print(
            f"GPX: {station_key}, selected bin {selected_bin}, "
            f"type {selected_candidate['depth_type']}."
        )

    # --------------------------------------------------------
    # Prepare successfully downloaded subordinate stations.
    # --------------------------------------------------------

    gpx_subordinate_stations = []

    for lookup_id, records in classifications["S"].items():

        station_id = str(records[0]["id"])

        if station_id.upper() not in subordinate_lookup:
            continue

        geographic = selected_stations[lookup_id]

        gpx_subordinate_stations.append({
            "id": station_id,
            "name": records[0].get(
                "name",
                geographic.get("station_name", "")
            ),
            "lat": geographic.get(
                "lat",
                records[0].get("lat", "")
            ),
            "lng": geographic.get(
                "lng",
                geographic.get(
                    "lon",
                    records[0].get(
                        "lng",
                        records[0].get("lon", "")
                    )
                )
            )
        })

    # --------------------------------------------------------
    # Create the final GPX file.
    # One waypoint per physical station.
    # --------------------------------------------------------

    gpx_stations = {
        "H": gpx_harmonic_stations,
        "S": gpx_subordinate_stations
    }

    create_station_gpx(
        OUTPUT_FOLDER,
        gpx_stations
    )


# ============================================================
# FUNCTION: save_request_log
# PURPOSE: Save HTTP performance and failure information.
# ============================================================

def save_request_log():

    project_folder = Path(__file__).resolve().parent

    log_path = (
        project_folder / "noaa_request_log.json"
    )

    with NOAA_PERFORMANCE_LOCK:

        summary = {
            "request_count": HTTP_REQUEST_COUNT,
            "noaa_request_count": NOAA_REQUEST_COUNT,
            "response_seconds": round(
                HTTP_RESPONSE_SECONDS, 3
            ),
            "throttle_wait_seconds": round(
                THROTTLE_WAIT_SECONDS, 3
            ),
            "max_active_http_requests": MAX_ACTIVE_HTTP_REQUESTS,
            "max_active_workers": MAX_ACTIVE_WORKERS,
            "failures": HTTP_FAILURE_COUNTS.copy(),
            "requests": HTTP_REQUEST_LOG.copy()
        }

    write_json(log_path, summary)

    print(f"\nHTTP request log saved: {log_path.name}")


# ============================================================
# MAIN
# PURPOSE: Run the NOAA harmonic constituent downloader.
# NOTES:
#     Retrieves geographic station metadata, downloads all
#     harmonic bins and subordinate corrections, identifies
#     and downloads missing subordinate reference bins, saves
#     station data, and records the NOAA request log.
# ============================================================

if __name__ == "__main__":

    print("\nNOAA HARMONIC CONSTITUENT DOWNLOADER")
    print("====================================")

    # Protect existing station data before making API requests.
    if OUTPUT_FOLDER.exists():

        raise FileExistsError(
            f"\nThe output folder already exists:\n{OUTPUT_FOLDER}\n\n"
            "This script will not delete or overwrite it. "
            "Move or rename that folder before proceeding."
        )

    print("\nRetrieving NOAA geographic hierarchy...")

    locations_data = request_current_prediction_locations()

    locations = get_available_locations(locations_data)

    selected_region = select_region(locations)

    selected_states = select_states(
        locations,
        selected_region
    )

    selected_stations = get_selected_station_ids(
        locations,
        selected_region,
        selected_states
    )

    print("\nRetrieving NOAA station metadata...")

    metadata_records = get_station_metadata(
        selected_stations
    )

    classifications = classify_stations(metadata_records)

    report_harmonic_depth_type_combinations(classifications)

    print("\nSTATION SELECTION SUMMARY")
    print("=========================")

    print(f"Region: {selected_region}")
    print(f"States selected: {len(selected_states)}")
    print(f"Geographic stations: {len(selected_stations)}")

    for station_type in ("H", "S", "W"):

        print(
            f"{station_type} unique stations: "
            f"{len(classifications[station_type])}"
        )

        print(
            f"{station_type} metadata records: "
            f"{sum(len(records) for records in classifications[station_type].values())}"
        )

    print("\nWeak and variable stations will be excluded.")

    harmonic_items = list(
        classifications["H"].items()
    )

    subordinate_items = list(
        classifications["S"].items()
    )

    # --------------------------------------------------------
    # Download all bins for geographic harmonic stations.
    # --------------------------------------------------------

    harmonic_run = run_concurrently(
        harmonic_items,
        download_harmonic_station,
        "geographic harmonic stations"
    )

    harmonic_results = harmonic_run["results"]

    # --------------------------------------------------------
    # Download geographic subordinate corrections.
    # --------------------------------------------------------

    subordinate_run = run_concurrently(
        subordinate_items,
        download_subordinate_station,
        "subordinate stations"
    )

    subordinate_results = subordinate_run["results"]

    # --------------------------------------------------------
    # Identify all unique subordinate reference station/bin
    # combinations.
    # --------------------------------------------------------

    required_reference_pairs = set()

    for result in subordinate_results:

        corrections = result["corrections"]

        reference_id = str(
            corrections["refStationId"]
        )

        reference_bin = int(
            corrections["refStationBin"]
        )

        required_reference_pairs.add(
            (reference_id.upper(), reference_bin)
        )

    print(
        f"\nUnique subordinate reference station/bin pairs: "
        f"{len(required_reference_pairs)}"
    )

    # --------------------------------------------------------
    # Identify harmonic bins already downloaded.
    # --------------------------------------------------------

    downloaded_pairs = set()

    for result in harmonic_results:

        station_key = result["station_id"].upper()

        for bin_result in result["bins"]:

            downloaded_pairs.add(
                (station_key, int(bin_result["bin"]))
            )

    # Only request reference bins not already downloaded.
    missing_reference_pairs = (
        required_reference_pairs - downloaded_pairs
    )

    print(
        f"Reference bins already downloaded: "
        f"{len(required_reference_pairs) - len(missing_reference_pairs)}"
    )

    print(
        f"Additional reference bins required: "
        f"{len(missing_reference_pairs)}"
    )

    # --------------------------------------------------------
    # Retrieve metadata for additional reference stations.
    # --------------------------------------------------------

    reference_station_ids = {
        station_id
        for station_id, bin_number in missing_reference_pairs
    }

    if reference_station_ids:

        reference_metadata_records = get_station_metadata(
            selected_stations,
            additional_station_ids=reference_station_ids
        )

    else:

        reference_metadata_records = metadata_records

    reference_metadata_lookup = {}

    for record in reference_metadata_records:

        station_key = str(record["id"]).upper()

        reference_metadata_lookup.setdefault(
            station_key,
            []
        ).append(record)

    # --------------------------------------------------------
    # Prepare exact reference station/bin downloads.
    # --------------------------------------------------------

    reference_items = []
    missing_reference_metadata = []

    for station_key, bin_number in sorted(
        missing_reference_pairs
    ):

        records = reference_metadata_lookup.get(
            station_key
        )

        if not records:

            missing_reference_metadata.append(
                (station_key, bin_number)
            )

            print(
                f"WARNING: No metadata found for reference "
                f"station {station_key}, bin {bin_number}."
            )

            continue

        reference_items.append(
            (
                station_key,
                records,
                bin_number
            )
        )

    # --------------------------------------------------------
    # Download the missing exact reference bins.
    # --------------------------------------------------------

    if reference_items:

        reference_run = run_concurrently(
            reference_items,
            download_reference_harmonic_bin,
            "additional reference harmonic bins"
        )

        reference_results = reference_run["results"]

    else:

        reference_run = {
            "results": [],
            "failures": []
        }

        reference_results = []

        print("\nNo additional reference-bin downloads required.")

    # --------------------------------------------------------
    # Save all station data.
    # --------------------------------------------------------

    print("\nSAVING STATION DATA")
    print("===================")

    save_station_results(
        selected_stations,
        classifications,
        harmonic_results,
        subordinate_results,
        reference_results,
        reference_metadata_records
    )

    save_request_log()

    # --------------------------------------------------------
    # Download summary.
    # --------------------------------------------------------

    print("\nDOWNLOAD SUMMARY")
    print("================")

    print(
        f"Geographic harmonic stations saved: "
        f"{len(harmonic_results)}"
    )

    print(
        f"Geographic harmonic stations failed: "
        f"{len(harmonic_run['failures'])}"
    )

    print(
        f"Subordinate stations saved: "
        f"{len(subordinate_results)}"
    )

    print(
        f"Subordinate stations failed: "
        f"{len(subordinate_run['failures'])}"
    )

    print(
        f"Additional reference bins saved: "
        f"{len(reference_results)}"
    )

    print(
        f"Additional reference bins failed: "
        f"{len(reference_run['failures'])}"
    )

    print(
        f"Reference bins missing metadata: "
        f"{len(missing_reference_metadata)}"
    )

    print(
        f"Weak stations skipped: "
        f"{len(classifications['W'])}"
    )

    print(f"\nOutput folder: {OUTPUT_FOLDER}")
    print("\nDownloader finished.")
