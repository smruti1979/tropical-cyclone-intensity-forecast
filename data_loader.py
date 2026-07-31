"""
Data loading for the TC intensity POC.

Two paths are supported:

1. SYNTHETIC (default) - generates physically-plausible storm tracks with
   environmental predictors and intensity evolution, so the whole pipeline
   runs immediately without needing to download anything. Good enough for
   a hackathon demo and for sanity-checking the DA fusion logic.

2. REAL DATA - loaders that expect two simple CSV schemas (see below). To
   use real data:
     - IBTrACS: download the CSV from NOAA NCEI
       (https://www.ncei.noaa.gov/products/international-best-track-archive)
       and keep columns: SID, ISO_TIME, LAT, LON, WMO_WIND, WMO_PRES
     - SHIPS developmental predictors: download from CIRA/RAMMB
       (https://rammb2.cira.colostate.edu/research/tropical-cyclones/ships/)
       This is normally a fixed-width text format per storm; preprocess it
       (or write a small converter) into a CSV with columns matching
       SHIPS_COLUMNS below, keyed by storm id + timestamp.

Both paths return a single tidy DataFrame with one row per
(storm_id, timestamp), which is what features.py expects.
"""

import numpy as np
import pandas as pd

# Columns expected if you plug in real SHIPS-derived predictors.
SHIPS_COLUMNS = [
    "storm_id", "time", "lat", "lon",
    "sst", "shear", "rh_mid", "ocean_heat_content", "potential_intensity",
    "wind_kt", "pressure_mb",
]


def load_ibtracs(path: str) -> pd.DataFrame:
    """Load a raw IBTrACS CSV and return a tidy subset."""
    df = pd.read_csv(path, skiprows=[1], low_memory=False)
    df = df[["SID", "ISO_TIME", "LAT", "LON", "WMO_WIND", "WMO_PRES"]].copy()
    df.columns = ["storm_id", "time", "lat", "lon", "wind_kt", "pressure_mb"]
    df["time"] = pd.to_datetime(df["time"], errors="coerce")
    df["wind_kt"] = pd.to_numeric(df["wind_kt"], errors="coerce")
    df["pressure_mb"] = pd.to_numeric(df["pressure_mb"], errors="coerce")
    return df.dropna(subset=["time", "wind_kt"]).sort_values(["storm_id", "time"])


def load_ships(path: str) -> pd.DataFrame:
    """Load a preprocessed SHIPS-predictor CSV (see SHIPS_COLUMNS)."""
    df = pd.read_csv(path, parse_dates=["time"])
    missing = set(SHIPS_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"SHIPS csv missing expected columns: {missing}")
    return df.sort_values(["storm_id", "time"])


def generate_synthetic_data(
    n_storms: int = 25,
    n_steps: int = 40,
    step_hours: int = 6,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Generate synthetic storms with autocorrelated environmental predictors
    and intensity that responds to them (with noise), mimicking the rough
    shape of real TC evolution (intensify -> peak -> weaken) for a POC.
    """
    rng = np.random.default_rng(seed)
    rows = []

    for s in range(n_storms):
        storm_id = f"SYN{s:03d}"
        t0 = pd.Timestamp("2024-06-01") + pd.Timedelta(days=int(rng.integers(0, 150)))

        # Environmental fields as slowly-varying random walks (bounded).
        sst = np.clip(rng.normal(28.5, 1.0) + np.cumsum(rng.normal(0, 0.05, n_steps)), 24, 31)
        shear = np.clip(rng.normal(8, 4) + np.cumsum(rng.normal(0, 0.6, n_steps)), 0, 35)
        rh_mid = np.clip(rng.normal(60, 10) + np.cumsum(rng.normal(0, 1.5, n_steps)), 20, 95)
        ohc = np.clip(rng.normal(60, 20) + np.cumsum(rng.normal(0, 2.0, n_steps)), 5, 150)
        pot_intensity = np.clip(rng.normal(140, 15) + np.cumsum(rng.normal(0, 1.0, n_steps)), 80, 180)

        # Intensity evolves toward a "potential" set by the environment,
        # damped by shear, with noise -> gives a plausible life cycle.
        wind = np.zeros(n_steps)
        wind[0] = max(25, rng.normal(30, 5))
        for i in range(1, n_steps):
            target = 0.55 * pot_intensity[i] + 0.9 * (sst[i] - 26) * 8 - 1.8 * shear[i] + 0.25 * (rh_mid[i] - 50)
            target = np.clip(target, 15, 175)
            relax = 0.18  # how fast intensity chases the environmental target
            wind[i] = np.clip(wind[i - 1] + relax * (target - wind[i - 1]) + rng.normal(0, 3.5), 15, 180)

        pressure = 1010 - 0.75 * wind  # simple wind-pressure relationship + implied noise via wind noise
        lat = 15 + np.cumsum(rng.normal(0.15, 0.1, n_steps))
        lon = -50 - np.cumsum(rng.normal(0.2, 0.15, n_steps))
        times = [t0 + pd.Timedelta(hours=step_hours * i) for i in range(n_steps)]

        for i in range(n_steps):
            rows.append({
                "storm_id": storm_id, "time": times[i], "lat": lat[i], "lon": lon[i],
                "sst": sst[i], "shear": shear[i], "rh_mid": rh_mid[i],
                "ocean_heat_content": ohc[i], "potential_intensity": pot_intensity[i],
                "wind_kt": wind[i], "pressure_mb": pressure[i],
            })

    return pd.DataFrame(rows).sort_values(["storm_id", "time"]).reset_index(drop=True)


if __name__ == "__main__":
    df = generate_synthetic_data()
    df.to_csv("data/synthetic_storms.csv", index=False)
    print(f"Wrote {len(df)} rows across {df.storm_id.nunique()} synthetic storms to data/synthetic_storms.csv")
    print(df.head())
