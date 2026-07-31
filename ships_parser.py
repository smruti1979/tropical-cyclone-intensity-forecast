"""
Parser for SHIPS developmental predictor files (lsdiag*.dat), based on the
documented format:
  https://rammb-data.cira.colostate.edu/ships/data/ships_predictor_file.pdf

Download files (Atlantic example) from:
  https://rammb2.cira.colostate.edu/research/tropical-cyclones/ships/development_data/
  e.g. lsdiaga_1982_2023_sat_ts.dat  (Atlantic, 1982-2023)

FORMAT (as documented): the file is a sequence of storm "cases". Each case is
a block of lines starting with "HEAD" and ending with "LAST". Every line in a
block starts with a 4-letter field label (VMAX, MSLP, LAT, LON, SHRD, RHMD,
VMPI, COHC, RSST, DSST, ...) followed by whitespace-separated numeric values
at 6-hourly forecast times: -12, -6, 0, 6, 12, ... 120 (5-day files) or ...168
(7-day files). Missing values are coded as 9999.

Important: this parser is written directly from the documented spec, but I do
not have a sample file in front of me to byte-verify against. BEFORE trusting
it on your full dataset:
    1. Run `python ships_parser.py your_file.dat --peek 1`
    2. Compare the printed values for the first case against the raw text of
       that case in the .dat file, and against the PDF field descriptions.
    3. If a field looks shifted/wrong, the label-to-column matching is the
       thing to check first (see `parse_case_block`).

Once validated, `load_ships_dat(path)` returns a DataFrame in the same
schema used by the rest of the pipeline (storm_id, time, lat, lon, sst,
shear, rh_mid, ocean_heat_content, potential_intensity, wind_kt, pressure_mb),
built entirely from SHIPS' own embedded time series -- no separate IBTrACS
merge needed, because VMAX/MSLP in the SHIPS file already are the observed
best-track values at each forecast time in the developmental sample.
"""

import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

MISSING = 9999

# label -> our schema name, for the single-value-per-time lines we need.
# (SHIPS has ~100 possible lines; we only pull what our model schema uses.)
FIELD_MAP = {
    "VMAX": "wind_kt",
    "MSLP": "pressure_mb",
    "LAT": "lat_raw",
    "LON": "lon_raw",
    "RHMD": "rh_mid",
    "COHC": "ocean_heat_content",
    "CSST": "sst_raw",      # climatological SST -- consistently available,
                             # unlike RSST which needs a cloud-free satellite pass
    "U200": "shear_raw",
    "VMPI": "potential_intensity",
}


@dataclass
class ShipsCase:
    storm_name: str
    atcf_id: str
    case_time: pd.Timestamp
    series: dict = field(default_factory=dict)  # label -> {hour: value}


def _split_blocks(text: str):
    """Yields lists of raw lines for each storm block. Each physical line
    is one field; the block-ending header marker 'HEAD' is the LAST token
    on the header line."""
    lines = [ln.rstrip("\n") for ln in text.splitlines() if ln.strip()]
    block = []
    for line in lines:
        tokens = line.split()
        if not tokens:
            continue
        if tokens[-1] == "HEAD":
            if block:
                yield block
            block = [line]
        elif block:
            block.append(line)
    if block:
        yield block

def _parse_head(head_line: str):
    """
    Parses the header line format:
    ALBE 820602 12 20 21.7 87.1 1005 AL011982 HEAD
    """
    tokens = head_line.split()
    if len(tokens) < 9:
        return "UNKNOWN", "UNKNOWN", pd.NaT

    storm_name = tokens[0]          # e.g., "ALBE"
    yymmdd = tokens[1]              # e.g., "820602"
    hh = tokens[2]                  # e.g., "12"
    atcf_id = tokens[-2].lower()    # e.g., "al011982"

    case_time = pd.NaT
    if len(yymmdd) == 6 and hh.isdigit():
        yy, mm, dd = yymmdd[0:2], yymmdd[2:4], yymmdd[4:6]
        # Handle 1900s vs 2000s window safely
        year = 1900 + int(yy) if int(yy) >= 50 else 2000 + int(yy)
        try:
            case_time = pd.Timestamp(year=year, month=int(mm), day=int(dd), hour=int(hh), minute=0)
        except ValueError:
            case_time = pd.NaT
            
    return storm_name, atcf_id, case_time

def load_ships_dat(path: str) -> pd.DataFrame:
    with open(path, "r", errors="replace") as f:
        text = f.read()
    
    all_rows = []
    for block in _split_blocks(text):
        if not block:
            continue
        case = parse_case_block(block)
        all_rows.extend(case_to_rows(case))
        
    df = pd.DataFrame(all_rows)
    
    # Return empty safely if parsing found nothing to avoid crashes downstream
    if df.empty:
        print("CRITICAL WARNING: No rows were successfully extracted from the file text stream.")
        return pd.DataFrame(columns=["storm_id", "time", "lat", "lon", "sst", "shear", "rh_mid", "wind_kt", "pressure_mb"])

    dupes = df.duplicated(subset=["storm_id", "time"]).sum()
    if dupes:
        raise ValueError(f"{dupes} duplicate (storm_id, time) rows after parsing — "
                        "case-overlap leakage likely reintroduced.")

    # Unscale documented *10 encodings
    if "lat_raw" in df.columns:
        df["lat"] = df["lat_raw"] / 10.0
    if "lon_raw" in df.columns:
        df["lon"] = -df["lon_raw"] / 10.0
    if "shear_raw" in df.columns:
        df["shear"] = df["shear_raw"] / 10.0
    if "sst_raw" in df.columns:
        df["sst"] = df["sst_raw"] / 10.0

    keep = ["storm_id", "time", "lat", "lon", "sst", "shear", "rh_mid", "ocean_heat_content", "potential_intensity", "wind_kt", "pressure_mb"]
    keep = [c for c in keep if c in df.columns]
    return df[keep].sort_values(["storm_id", "time"]).reset_index(drop=True)


def _parse_value_line(line: str):
    tokens = line.split()
    if len(tokens) < 2:
        return None, []

    # Some fields carry an age-tag as a separate trailing token, e.g.
    # "... RSST    0" or "... DSST    1" -> label is "RSST0" / "DSST1".
    if len(tokens) >= 2 and tokens[-1].isdigit() and len(tokens[-1]) <= 2 and tokens[-2].isalpha():
        label = tokens[-2] + tokens[-1]
        value_tokens = tokens[:-2]
    else:
        label = tokens[-1]
        value_tokens = tokens[:-1]

    vals = []
    for t in value_tokens:
        try:
            v = float(t)
            vals.append(None if v == MISSING else v)
        except ValueError:
            vals.append(None)
    return label, vals


def parse_case_block(block_lines) -> ShipsCase:
    storm_name, atcf_id, case_time = _parse_head(block_lines[0])
    case = ShipsCase(storm_name=storm_name, atcf_id=atcf_id, case_time=case_time)

    for line in block_lines[1:]:
        stripped = line.strip()
        if not stripped or stripped.startswith("LAST"):
            continue
        label, vals = _parse_value_line(line)
        if label in FIELD_MAP:
            case.series[FIELD_MAP[label]] = vals
    return case


def _time_axis(n_values: int, dt_hours: int = 6, start_hour: int = -12):
    return [start_hour + i * dt_hours for i in range(n_values)]


def case_to_rows(case: ShipsCase):
    """Take only the lead-time-0 (nowcast) value from each case, so each
    real-world (storm_id, time) appears exactly once — no overlap across
    cases with different initialization times."""
    if pd.isna(case.case_time) or "wind_kt" not in case.series:
        return []

    hours = _time_axis(len(case.series["wind_kt"]))
    try:
        i0 = hours.index(0)
    except ValueError:
        return []

    row = {"storm_id": case.atcf_id, "time": case.case_time}
    for field_name, series in case.series.items():
        if i0 < len(series):
            row[field_name] = series[i0]
    return [row]


def peek(path: str, n_cases: int = 1):
    """Debug helper: print the raw block and the parsed result for the
    first n_cases so you can validate against the file/PDF by eye."""
    with open(path, "r", errors="replace") as f:
        text = f.read()

    for i, block in enumerate(_split_blocks(text)):
        if i >= n_cases:
            break
        print("=" * 70)
        print("RAW BLOCK:")
        print("\n".join(block[:6]), "\n  ...")
        case = parse_case_block(block)
        print(f"\nParsed -> name={case.storm_name} atcf_id={case.atcf_id} case_time={case.case_time}")
        for k, v in case.series.items():
            print(f"  {k}: {v[:6]} ...")


if __name__ == "__main__":
    import sys
    path = sys.argv[1] if len(sys.argv) > 1 else "data/lsdiaga_1982_2023_sat_ts.dat"
    if "--peek" in sys.argv:
        peek(path, n_cases=1)
    else:
        df = load_ships_dat(path)
        print(f"Parsed {len(df)} rows, {df.storm_id.nunique()} storms")
        print(df.head())
        # df["year"] = df["time"].dt.year
        # coverage_by_year = df.groupby("year")["sst"].apply(lambda s: s.notna().mean())
        # print(coverage_by_year)
