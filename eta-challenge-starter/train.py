#!/usr/bin/env python
"""Improved training script.

New features over baseline:
  - zone_pair_avg:      historical average duration for this pickup→dropoff pair
  - is_same_zone:       1 if pickup == dropoff (very short trips)
  - is_rush_hour:       1 if weekday 3pm-7pm (longest trips from EDA)
  - is_late_night:      1 if 1am-4am (shortest trips from EDA)
  - pickup_lat/lon:     centroid coordinates of pickup zone
  - dropoff_lat/lon:    centroid coordinates of dropoff zone
  - haversine_distance: straight-line distance between zone centroids in km

Run:
    python train.py                  # quick experiment (15% of data, ~1 min)
    FULL=1 python train.py           # full training run for final submission
"""

from __future__ import annotations

import os
import pickle
import time
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

DATA_DIR = Path(__file__).parent / "data"
MODEL_PATH = Path(__file__).parent / "model.pkl"
CENTROIDS_PATH = DATA_DIR / "zone_centroids.csv"

# Set to 1.0 for final submission run, keep at 0.15 for quick experiments
SAMPLE_FRAC = 1.0 if os.environ.get("FULL") else 0.15

# Dates with strong duration anomalies in EDA (≥5% mean shift vs same-DOW baseline).
# Train holidays teach the model "is_major_holiday=1 → shorter trips"; the same
# flag fires on Christmas/NYE/NYD at inference (eval is a 2024 winter slice).
HOLIDAYS = frozenset({
    # 2023 (in train + dev)
    date(2023, 2, 20),  date(2023, 5, 29), date(2023, 7, 4),
    date(2023, 9, 4),   date(2023, 11, 23), date(2023, 11, 24),
    date(2023, 12, 24), date(2023, 12, 25), date(2023, 12, 31),
    # 2024 (eval lives here)
    date(2024, 1, 1),   date(2024, 2, 19), date(2024, 5, 27),
    date(2024, 7, 4),   date(2024, 9, 2),  date(2024, 11, 28),
    date(2024, 11, 29), date(2024, 12, 24), date(2024, 12, 25),
    date(2024, 12, 31),
    # 2025 (in case eval extends into early Jan 2025)
    date(2025, 1, 1),
})

FEATURES = [
    "pickup_zone",
    "dropoff_zone",
    "hour",
    "dow",
    "month",
    "is_same_zone",
    "is_rush_hour",
    "is_late_night",
    "is_major_holiday",
    "zone_pair_avg",
    "pickup_lat",
    "pickup_lon",
    "dropoff_lat",
    "dropoff_lon",
    "haversine_distance",
    "is_weekend",
    "pickup_zone_avg",
    "dropoff_zone_avg",
    "zone_pair_count",
]


def load_centroids() -> dict:
    """Load zone centroids into a dict: zone_id -> (lat, lon)"""
    df = pd.read_csv(CENTROIDS_PATH)
    return {row.zone_id: (row.lat, row.lon) for row in df.itertuples()}


def haversine(lat1, lon1, lat2, lon2):
    """Straight-line distance in km between two lat/lon points."""
    R = 6371.0
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return R * 2 * np.arcsin(np.sqrt(a))


def manhattan_distance(lat1, lon1, lat2, lon2):
    """Grid-like taxi distance in miles. 1 lat degree = 69 miles, 1 lon degree ~ 52.5 miles at NYC latitude."""
    lat_miles = np.abs(lat1 - lat2) * 69.0
    lon_miles = np.abs(lon1 - lon2) * 52.5
    return lat_miles + lon_miles


def build_zone_pair_lookup(df: pd.DataFrame, centroids: dict) -> tuple[dict, float, float]:
    """Compute average duration per (pickup_zone, dropoff_zone) pair.

    Also fits a linear fallback: duration ~ intercept + slope * haversine_distance
    Used when a zone pair is not seen in training data.
    """
    lookup = (
        df.groupby(["pickup_zone", "dropoff_zone"])["duration_seconds"]
        .mean()
        .to_dict()
    )

    pickup_zone_avg  = df.groupby("pickup_zone")["duration_seconds"].mean().to_dict()
    dropoff_zone_avg = df.groupby("dropoff_zone")["duration_seconds"].mean().to_dict()
    pair_count       = df.groupby(["pickup_zone", "dropoff_zone"])["duration_seconds"].count().to_dict()

    default = (40.7128, -74.0060)
    pairs = list(lookup.keys())
    durations = np.array([lookup[p] for p in pairs])
    distances = np.array([
        haversine(*centroids.get(pz, default), *centroids.get(dz, default))
        for pz, dz in pairs
    ])

    slope, intercept = np.polyfit(distances, durations, 1)
    print(f"  fallback linear fit: duration = {intercept:.1f} + {slope:.1f} * distance_km")

    return lookup, float(slope), float(intercept), pickup_zone_avg, dropoff_zone_avg, pair_count


def engineer_features(
    df: pd.DataFrame,
    zone_pair_lookup: dict,
    centroids: dict,
    fallback_slope: float,
    fallback_intercept: float,
    pickup_zone_avg: dict,
    dropoff_zone_avg: dict,
    pair_count: dict,
) -> pd.DataFrame:
    ts = pd.to_datetime(df["requested_at"])
    hour = ts.dt.hour
    dow = ts.dt.dayofweek

    default = (40.7128, -74.0060)
    zone_pair_avg = []
    for pz, dz in zip(df["pickup_zone"], df["dropoff_zone"]):
        key = (int(pz), int(dz))
        if key in zone_pair_lookup:
            zone_pair_avg.append(zone_pair_lookup[key])
        else:
            p_lat, p_lon = centroids.get(int(pz), default)
            d_lat, d_lon = centroids.get(int(dz), default)
            dist = haversine(p_lat, p_lon, d_lat, d_lon)
            zone_pair_avg.append(fallback_intercept + fallback_slope * dist)

    # geographic features
    default_lat, default_lon = 40.7128, -74.0060  # NYC center fallback
    pickup_lat  = [centroids.get(int(z), (default_lat, default_lon))[0] for z in df["pickup_zone"]]
    pickup_lon  = [centroids.get(int(z), (default_lat, default_lon))[1] for z in df["pickup_zone"]]
    dropoff_lat = [centroids.get(int(z), (default_lat, default_lon))[0] for z in df["dropoff_zone"]]
    dropoff_lon = [centroids.get(int(z), (default_lat, default_lon))[1] for z in df["dropoff_zone"]]

    p_lat_arr = np.array(pickup_lat)
    p_lon_arr = np.array(pickup_lon)
    d_lat_arr = np.array(dropoff_lat)
    d_lon_arr = np.array(dropoff_lon)

    haversine_dist = haversine(p_lat_arr, p_lon_arr, d_lat_arr, d_lon_arr)
    is_rush        = ((dow < 5) & (hour >= 15) & (hour < 19)).astype("int8")

    return pd.DataFrame({
        "pickup_zone":        df["pickup_zone"].astype("int32"),
        "dropoff_zone":       df["dropoff_zone"].astype("int32"),
        "hour":               hour.astype("int8"),
        "dow":                dow.astype("int8"),
        "month":              ts.dt.month.astype("int8"),
        "is_same_zone":       (df["pickup_zone"] == df["dropoff_zone"]).astype("int8"),
        "is_rush_hour":       is_rush,
        "is_late_night":      ((hour >= 1) & (hour < 4)).astype("int8"),
        "is_major_holiday":   ts.dt.date.isin(HOLIDAYS).astype("int8"),
        "zone_pair_avg":      zone_pair_avg,
        "pickup_lat":         pickup_lat,
        "pickup_lon":         pickup_lon,
        "dropoff_lat":        dropoff_lat,
        "dropoff_lon":        dropoff_lon,
        "haversine_distance": haversine_dist,
        "is_weekend":         (dow >= 5).astype("int8"),
        "pickup_zone_avg":    [pickup_zone_avg.get(int(z), fallback_intercept) for z in df["pickup_zone"]],
        "dropoff_zone_avg":   [dropoff_zone_avg.get(int(z), fallback_intercept) for z in df["dropoff_zone"]],
        "zone_pair_count":    [pair_count.get((int(pz), int(dz)), 0) for pz, dz in zip(df["pickup_zone"], df["dropoff_zone"])],
    })[FEATURES]


def main() -> None:
    if not CENTROIDS_PATH.exists():
        raise SystemExit("Missing zone_centroids.csv. Run `python data/compute_zone_centroids.py` first.")

    train_path = DATA_DIR / "train.parquet"
    dev_path = DATA_DIR / "dev.parquet"
    for p in (train_path, dev_path):
        if not p.exists():
            raise SystemExit(f"Missing {p.name}. Run `python data/download_data.py` first.")

    print("Loading data...")
    train = pd.read_parquet(train_path)
    dev = pd.read_parquet(dev_path)

    if SAMPLE_FRAC < 1.0:
        train = train.sample(frac=SAMPLE_FRAC, random_state=42).reset_index(drop=True)
        print(f"  train: {len(train):,} rows (sampled {SAMPLE_FRAC:.0%} — run with FULL=1 for final)")
    else:
        print(f"  train: {len(train):,} rows (full dataset)")
    print(f"  dev:   {len(dev):,} rows")

    print("Loading zone centroids...")
    centroids = load_centroids()
    print(f"  {len(centroids)} zones loaded")

    print("Building zone-pair lookup from training data...")
    zone_pair_lookup, fallback_slope, fallback_intercept, pickup_zone_avg, dropoff_zone_avg, pair_count = build_zone_pair_lookup(train, centroids)
    print(f"  {len(zone_pair_lookup):,} unique zone pairs")

    X_train = engineer_features(train, zone_pair_lookup, centroids, fallback_slope, fallback_intercept, pickup_zone_avg, dropoff_zone_avg, pair_count)
    y_train = train["duration_seconds"].clip(upper=3600).to_numpy()
    X_dev = engineer_features(dev, zone_pair_lookup, centroids, fallback_slope, fallback_intercept, pickup_zone_avg, dropoff_zone_avg, pair_count)
    y_dev = dev["duration_seconds"].to_numpy()

    print("\nTraining XGBoost...")
    model = xgb.XGBRegressor(
        n_estimators=400,
        max_depth=8,
        learning_rate=0.08,
        subsample=0.8,
        colsample_bytree=0.8,
        tree_method="hist",
        n_jobs=-1,
        random_state=42,
    )
    t0 = time.time()
    model.fit(X_train, y_train, verbose=False)
    print(f"  trained in {time.time() - t0:.0f}s")

    preds = model.predict(X_dev)
    mae = float(np.mean(np.abs(preds - y_dev)))
    print(f"\nDev MAE: {mae:.1f} seconds")

    with open(MODEL_PATH, "wb") as f:
        pickle.dump({
            "model": model,
            "zone_pair_lookup": zone_pair_lookup,
            "centroids": centroids,
            "fallback_slope": fallback_slope,
            "fallback_intercept": fallback_intercept,
            "pickup_zone_avg": pickup_zone_avg,
            "dropoff_zone_avg": dropoff_zone_avg,
            "pair_count": pair_count,
        }, f)
    print(f"Saved model to {MODEL_PATH}")


if __name__ == "__main__":
    main()
