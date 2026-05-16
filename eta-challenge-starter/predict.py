"""Submission interface — this is what Gobblecube's grader imports."""

from __future__ import annotations

import pickle
from datetime import date, datetime
from pathlib import Path

import numpy as np

_MODEL_PATH = Path(__file__).parent / "model.pkl"

# Must match HOLIDAYS in train.py — feature order/values are coupled.
_HOLIDAYS = frozenset({
    date(2023, 2, 20),  date(2023, 5, 29), date(2023, 7, 4),
    date(2023, 9, 4),   date(2023, 11, 23), date(2023, 11, 24),
    date(2023, 12, 24), date(2023, 12, 25), date(2023, 12, 31),
    date(2024, 1, 1),   date(2024, 2, 19), date(2024, 5, 27),
    date(2024, 7, 4),   date(2024, 9, 2),  date(2024, 11, 28),
    date(2024, 11, 29), date(2024, 12, 24), date(2024, 12, 25),
    date(2024, 12, 31),
    date(2025, 1, 1),
})

with open(_MODEL_PATH, "rb") as _f:
    _BUNDLE = pickle.load(_f)

if isinstance(_BUNDLE, dict):
    _MODEL              = _BUNDLE["model"]
    _ZONE_PAIR_LOOKUP   = _BUNDLE.get("zone_pair_lookup", {})
    _CENTROIDS          = _BUNDLE.get("centroids", {})
    _FALLBACK_SLOPE     = _BUNDLE.get("fallback_slope", 0.0)
    _FALLBACK_INTERCEPT = _BUNDLE.get("fallback_intercept", 998.0)
    _PICKUP_ZONE_AVG    = _BUNDLE.get("pickup_zone_avg", {})
    _DROPOFF_ZONE_AVG   = _BUNDLE.get("dropoff_zone_avg", {})
    _PAIR_COUNT         = _BUNDLE.get("pair_count", {})
else:
    _MODEL              = _BUNDLE
    _ZONE_PAIR_LOOKUP   = {}
    _CENTROIDS          = {}
    _FALLBACK_SLOPE     = 0.0
    _FALLBACK_INTERCEPT = 998.0
    _PICKUP_ZONE_AVG    = {}
    _DROPOFF_ZONE_AVG   = {}
    _PAIR_COUNT         = {}

if hasattr(_MODEL, "get_booster"):
    _MODEL.get_booster().feature_names = None

_DEFAULT_LAT, _DEFAULT_LON = 40.7128, -74.0060  # NYC center fallback


def _haversine(lat1, lon1, lat2, lon2) -> float:
    R = 6371.0
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat, dlon = lat2 - lat1, lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return R * 2 * np.arcsin(np.sqrt(a))



def predict(request: dict) -> float:
    """Predict trip duration in seconds.

    Input schema:
        {
            "pickup_zone":     int,
            "dropoff_zone":    int,
            "requested_at":    str,   # ISO 8601 datetime
            "passenger_count": int,
        }
    """
    ts = datetime.fromisoformat(request["requested_at"])
    pz = int(request["pickup_zone"])
    dz = int(request["dropoff_zone"])
    hour = ts.hour
    dow = ts.weekday()

    if (pz, dz) in _ZONE_PAIR_LOOKUP:
        zone_pair_avg = _ZONE_PAIR_LOOKUP[(pz, dz)]
    else:
        p_lat, p_lon = _CENTROIDS.get(pz, (_DEFAULT_LAT, _DEFAULT_LON))
        d_lat, d_lon = _CENTROIDS.get(dz, (_DEFAULT_LAT, _DEFAULT_LON))
        dist = _haversine(p_lat, p_lon, d_lat, d_lon)
        zone_pair_avg = _FALLBACK_INTERCEPT + _FALLBACK_SLOPE * dist
    is_same_zone     = int(pz == dz)
    is_rush_hour     = int(dow < 5 and 15 <= hour < 19)
    is_late_night    = int(1 <= hour < 4)
    is_major_holiday = int(ts.date() in _HOLIDAYS)

    p_lat, p_lon = _CENTROIDS.get(pz, (_DEFAULT_LAT, _DEFAULT_LON))
    d_lat, d_lon = _CENTROIDS.get(dz, (_DEFAULT_LAT, _DEFAULT_LON))
    haversine_dist = _haversine(p_lat, p_lon, d_lat, d_lon)

    x = np.array([[
        pz, dz, hour, dow, ts.month,
        is_same_zone, is_rush_hour, is_late_night, is_major_holiday,
        zone_pair_avg,
        p_lat, p_lon, d_lat, d_lon,
        haversine_dist,
        int(dow >= 5),
        _PICKUP_ZONE_AVG.get(pz, _FALLBACK_INTERCEPT),
        _DROPOFF_ZONE_AVG.get(dz, _FALLBACK_INTERCEPT),
        _PAIR_COUNT.get((pz, dz), 0),
    ]], dtype=np.float32)

    return float(_MODEL.predict(x)[0])
