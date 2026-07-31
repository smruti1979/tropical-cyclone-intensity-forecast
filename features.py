"""
Feature engineering for the intensity-tendency ML model.

Target: delta_wind = wind_kt at t+horizon minus wind_kt at t
Features: current environmental predictors + recent trend (lag features)
"""

import numpy as np
import pandas as pd

ENV_COLS = ["sst", "shear", "rh_mid", "ocean_heat_content", "potential_intensity"]


def build_features(df: pd.DataFrame, horizon_steps: int = 4) -> pd.DataFrame:
    """
    horizon_steps: number of timesteps ahead for the tendency target
                   (default 4 steps * 6h = 24h ahead)
    """
    out = []
    for storm_id, g in df.groupby("storm_id"):
        g = g.sort_values("time").reset_index(drop=True)

        g["wind_lag1"] = g["wind_kt"].shift(1)
        g["wind_trend_12h"] = g["wind_kt"] - g["wind_kt"].shift(2)
        g["pressure_lag1"] = g["pressure_mb"].shift(1)

        g["target_wind_future"] = g["wind_kt"].shift(-horizon_steps)
        g["delta_wind"] = g["target_wind_future"] - g["wind_kt"]

        out.append(g)

    feat = pd.concat(out, ignore_index=True)
    always_required = ["wind_lag1", "wind_trend_12h", "pressure_lag1", "wind_kt", "delta_wind"]
    available_env = [c for c in ENV_COLS if c in feat.columns]
    missing_env = [c for c in ENV_COLS if c not in feat.columns]
    if missing_env:
        print(f"features.py: predictor column(s) not found, skipping: {missing_env}")
    feat = feat.dropna(subset=always_required + available_env).reset_index(drop=True)
    return feat


def storm_level_split(feat: pd.DataFrame, val_frac: float = 0.25, seed: int = 7):
    """Split by storm_id (not by row) so no storm leaks across train/val."""
    storms = np.array(feat["storm_id"].unique().tolist(), dtype=object)
    rng = np.random.default_rng(seed)
    rng.shuffle(storms)
    n_val = max(1, int(len(storms) * val_frac))
    val_storms = set(storms[:n_val])

    train = feat[~feat["storm_id"].isin(val_storms)].reset_index(drop=True)
    val = feat[feat["storm_id"].isin(val_storms)].reset_index(drop=True)
    return train, val


FEATURE_COLS = ENV_COLS + ["wind_lag1", "wind_trend_12h", "pressure_lag1", "wind_kt"]


def available_feature_cols(df: pd.DataFrame) -> list:
    """Use this instead of the fixed FEATURE_COLS when some predictor
    columns might be missing (e.g. real SHIPS data with unmapped fields)."""
    return [c for c in FEATURE_COLS if c in df.columns]
