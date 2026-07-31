"""
IBTrACS loader - validated against the documented IBTrACS v04r00/v04r01 CSV
format (NOAA NCEI):
  https://www.ncei.noaa.gov/data/international-best-track-archive-for-climate-stewardship-ibtracs/v04r01/access/csv/

Each "ibtracs.<BASIN>.list.v04r01.csv" (or the ALL-basin file) has:
  - row 0: column headers (SID, ISO_TIME, LAT, LON, WMO_WIND, WMO_PRES, USA_WIND, ...)
  - row 1: units row (skip it)
  - subsequent rows: one row per storm-observation, usually 6-hourly

Download from:
  https://www.ncei.noaa.gov/data/international-best-track-archive-for-climate-stewardship-ibtracs/v04r01/access/csv/
Pick e.g. ibtracs.NA.list.v04r01.csv (North Atlantic) or ibtracs.ALL.list.v04r01.csv
(global, much larger).

USA_WIND/USA_PRES (from NHC, 1-minute winds) are generally more complete for the
Atlantic/EastPac than WMO_WIND/WMO_PRES, which mix agencies globally. This loader
tries USA_* first and falls back to WMO_* where USA is missing.
"""

import pandas as pd


def load_ibtracs(path: str, basin: str | None = None) -> pd.DataFrame:
    df = pd.read_csv(path, skiprows=[1], low_memory=False)

    keep_cols = ["SID", "ISO_TIME", "LAT", "LON", "BASIN", "WMO_WIND", "WMO_PRES", "USA_WIND", "USA_PRES"]
    keep_cols = [c for c in keep_cols if c in df.columns]
    df = df[keep_cols].copy()

    for c in ["LAT", "LON", "WMO_WIND", "WMO_PRES", "USA_WIND", "USA_PRES"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    df["ISO_TIME"] = pd.to_datetime(df["ISO_TIME"], errors="coerce")

    # Prefer USA_* (1-minute, more complete for NA/EP) falling back to WMO_*
    wind = df["USA_WIND"] if "USA_WIND" in df.columns else pd.Series(index=df.index, dtype=float)
    pres = df["USA_PRES"] if "USA_PRES" in df.columns else pd.Series(index=df.index, dtype=float)
    if "WMO_WIND" in df.columns:
        wind = wind.fillna(df["WMO_WIND"])
    if "WMO_PRES" in df.columns:
        pres = pres.fillna(df["WMO_PRES"])

    out = pd.DataFrame({
        "storm_id": df["SID"],
        "time": df["ISO_TIME"],
        "lat": df["LAT"],
        "lon": df["LON"],
        "wind_kt": wind,
        "pressure_mb": pres,
    })

    if basin is not None and "BASIN" in df.columns:
        out = out[df["BASIN"] == basin]

    out = out.dropna(subset=["time", "wind_kt"]).sort_values(["storm_id", "time"]).reset_index(drop=True)
    return out


if __name__ == "__main__":
    import sys
    path = sys.argv[1] if len(sys.argv) > 1 else "data/ibtracs.NA.list.v04r01.csv"
    df = load_ibtracs(path)
    print(f"Loaded {len(df)} rows, {df.storm_id.nunique()} storms")
    print(df.head())
