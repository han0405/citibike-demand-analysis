#!/usr/bin/env bash
# Download the twelve monthly Citi Bike trip files (2025-10 to 2026-09) into data/citibike_csv/YYYYMM/.
# The Citi Bike Data Sharing Policy forbids redistributing the trip files as a stand-alone dataset,
# so they are not in this repository. About 8 GB zipped, 45.4M trips.
# NOAA GHCN-Daily, Central Park (USW00094728), is already saved in data/noaa/central_park_daily.csv.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p data/citibike_zip data/citibike_csv
for m in 202510 202511 202512 202601 202602 202603 202604 202605 202606 202607 202608 202609; do
  f="${m}-citibike-tripdata.zip"
  [ -f "data/citibike_zip/$f" ] || curl -fsSL -o "data/citibike_zip/$f" "https://s3.amazonaws.com/tripdata/$f"
  mkdir -p "data/citibike_csv/$m"
  unzip -q -o -j "data/citibike_zip/$f" '*.csv' -d "data/citibike_csv/$m"
done
