#!/bin/bash
# Build the image, run the PANTHER MLP simulation, copy results to ./results
set -e
cd "$(dirname "$0")"
docker build -t puma-panther .
cid=$(docker create puma-panther)
trap 'docker rm "$cid" >/dev/null' EXIT
docker start -a "$cid"
mkdir -p results
docker cp "$cid":/work/puma-simulator/test/traces/mlpPanther/harwdare_stats.txt results/
docker cp "$cid":/work/puma-simulator/include/config.py results/config.used.py
docker cp "$cid":/work/puma-simulator/include/constants.py results/constants.used.py
echo "results in $(pwd)/results"
