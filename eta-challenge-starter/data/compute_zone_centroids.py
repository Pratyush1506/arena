#!/usr/bin/env python
"""Download NYC taxi zone shapefile and compute centroid lat/lon per zone.

Run once:
    python data/compute_zone_centroids.py

Produces:
    data/zone_centroids.csv  —  zone_id, lat, lon
"""

import io
import zipfile
from pathlib import Path

import geopandas as gpd
import requests

OUT_PATH = Path(__file__).parent / "zone_centroids.csv"
SHAPEFILE_URL = "https://d37ci6vzurychx.cloudfront.net/misc/taxi_zones.zip"


def main() -> None:
    print("Downloading NYC taxi zone shapefile...")
    response = requests.get(SHAPEFILE_URL)
    response.raise_for_status()

    print("Extracting and computing centroids...")
    with zipfile.ZipFile(io.BytesIO(response.content)) as z:
        z.extractall("/tmp/taxi_zones")

    gdf = gpd.read_file("/tmp/taxi_zones/taxi_zones/taxi_zones.shp")

    # shapefile is in EPSG:2263 (NY state plane, feet) — convert to lat/lon
    gdf = gdf.to_crs(epsg=4326)
    gdf["lon"] = gdf.geometry.centroid.x
    gdf["lat"] = gdf.geometry.centroid.y

    centroids = gdf[["LocationID", "lat", "lon"]].rename(columns={"LocationID": "zone_id"})
    centroids = centroids.sort_values("zone_id").reset_index(drop=True)

    centroids.to_csv(OUT_PATH, index=False)
    print(f"Saved {len(centroids)} zone centroids to {OUT_PATH}")
    print(centroids.head())


if __name__ == "__main__":
    main()
