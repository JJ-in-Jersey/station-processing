
# ============================================================
# SCRIPT: test_harmonic_preditions.py
#
# PURPOSE:
# Download the official NOAA six-minute current predictions
# for NYH1924, bin 6, for comparison with our own calculation.
#
# OUTPUT:
# noaa_benchmark_NYH1924_bin6.json
#
# Existing station data and downloader scripts are untouched.
# ============================================================

import json
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen


STATION_ID = "NYH1924"
BIN_NUMBER = 6

BEGIN_DATE = "20261220"
END_DATE = "20261222"

OUTPUT_FILE = Path(
    f"noaa_benchmark_{STATION_ID}_bin{BIN_NUMBER}.json"
)

BASE_URL = (
    "https://api.tidesandcurrents.noaa.gov/"
    "api/prod/datagetter"
)

PARAMETERS = {
    "begin_date": BEGIN_DATE,
    "end_date": END_DATE,
    "station": STATION_ID,
    "product": "currents_predictions",
    "bin": BIN_NUMBER,
    "time_zone": "gmt",
    "units": "english",
    "interval": "6",
    "format": "json",
}

url = BASE_URL + "?" + urlencode(PARAMETERS)

print("\nDOWNLOADING NOAA BENCHMARK")
print("==========================")

print(f"Station: {STATION_ID}")
print(f"Bin: {BIN_NUMBER}")
print(f"Date range: {BEGIN_DATE} to {END_DATE}")

try:
    with urlopen(url, timeout=60) as response:
        data = json.loads(response.read().decode("utf-8"))

    prediction_data = data.get("current_predictions", {})
    predictions = prediction_data.get("cp", [])

    if not predictions:
        raise ValueError(f"No prediction records returned: {data}")

    with OUTPUT_FILE.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=2)

    print(f"\nRecords downloaded: {len(predictions)}")
    print(f"First timestamp: {predictions[0]['Time']}")
    print(f"Last timestamp: {predictions[-1]['Time']}")
    print(f"Saved to: {OUTPUT_FILE}")

except Exception as error:
    print(f"\nERROR: {error}")
