"""
features.py
Turns one full cycle (dict sensor_name -> array of 60 readings) into the
engineered feature set: for each sensor -> mean, std, min, max, median,
range, q25, q75, iqr.
"""
import numpy as np
import pandas as pd
from simulator import SENSORS

STATS = ["mean", "std", "min", "max", "median", "range", "q25", "q75", "iqr"]


def engineer_features(cycle: dict) -> dict:
    """cycle: {sensor_name: array-like of length 60} -> flat dict of engineered features."""
    row = {}
    for sensor in SENSORS:
        vals = np.asarray(cycle[sensor], dtype=float)
        mean = float(np.mean(vals))
        std = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        vmin = float(np.min(vals))
        vmax = float(np.max(vals))
        median = float(np.median(vals))
        vrange = vmax - vmin
        q25 = float(np.percentile(vals, 25))
        q75 = float(np.percentile(vals, 75))
        iqr = q75 - q25
        row[f"{sensor}_mean"] = mean
        row[f"{sensor}_std"] = std
        row[f"{sensor}_min"] = vmin
        row[f"{sensor}_max"] = vmax
        row[f"{sensor}_median"] = median
        row[f"{sensor}_range"] = vrange
        row[f"{sensor}_q25"] = q25
        row[f"{sensor}_q75"] = q75
        row[f"{sensor}_iqr"] = iqr
    return row


def engineer_features_df(cycle: dict) -> pd.DataFrame:
    return pd.DataFrame([engineer_features(cycle)])


ALL_FEATURE_NAMES = [f"{s}_{stat}" for s in SENSORS for stat in STATS]
