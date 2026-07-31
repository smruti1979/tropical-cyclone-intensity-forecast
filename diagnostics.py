"""
Diagnostic script: hard evidence (not eyeballing) that the pipeline's
known failure modes are actually fixed, before trusting evaluate.py's numbers.

Checks:
  (a) train/val storm_id disjointness (no storm leaks across the split)
  (b) no duplicate (storm_id, time) rows after parsing (case-overlap leakage)
  (c) fraction of rows with non-null sst (RSST label-mapping coverage)

Usage:
    python diagnostics.py data/lsdiaga_1982_2023_sat_ts.dat
"""

import sys

import pandas as pd

from ships_parser import load_ships_dat
from features import build_features, storm_level_split

HORIZON_STEPS = 4


def check_duplicate_rows(df: pd.DataFrame) -> bool:
    print("\n--- (b) Duplicate (storm_id, time) check ---")
    dupe_mask = df.duplicated(subset=["storm_id", "time"], keep=False)
    n_dupes = dupe_mask.sum()
    n_total = len(df)
    if n_dupes == 0:
        print(f"PASS: 0 duplicate (storm_id, time) rows out of {n_total} total rows.")
        return True
    else:
        print(f"FAIL: {n_dupes} of {n_total} rows share a (storm_id, time) with "
              f"another row ({n_dupes / n_total:.1%}).")
        example = df[dupe_mask].sort_values(["storm_id", "time"]).head(6)
        print("Example duplicated rows:")
        print(example[["storm_id", "time", "wind_kt", "pressure_mb"]].to_string(index=False))
        print("-> This is case-overlap leakage (bug #1 in the review): case_to_rows "
              "is likely still expanding full lead-time windows instead of taking "
              "only the lead-time-0 slot per case.")
        return False


def check_train_val_disjoint(feat: pd.DataFrame) -> bool:
    print("\n--- (a) Train/val storm disjointness check ---")
    n_storms = feat["storm_id"].nunique()
    if n_storms <= 1:
        print(f"FAIL: only {n_storms} unique storm_id present after feature "
              f"engineering -- storm_level_split cannot meaningfully separate "
              f"train/val. This is bug #2 from the review (train==val).")
        return False

    feat_train, feat_val = storm_level_split(feat, val_frac=0.25)
    train_storms = set(feat_train["storm_id"])
    val_storms = set(feat_val["storm_id"])
    overlap = train_storms & val_storms

    print(f"Total storms: {n_storms}  |  train storms: {len(train_storms)}  "
          f"|  val storms: {len(val_storms)}")

    if overlap:
        print(f"FAIL: {len(overlap)} storm(s) appear in BOTH train and val: "
              f"{sorted(overlap)[:10]}{' ...' if len(overlap) > 10 else ''}")
        return False
    else:
        print(f"PASS: train and val storm sets are fully disjoint "
              f"({len(feat_train)} train rows / {len(feat_val)} val rows).")
        return True


def check_sst_coverage(df: pd.DataFrame) -> bool:
    print("\n--- (c) SST field coverage check ---")
    if "sst" not in df.columns:
        print("FAIL: 'sst' column is entirely absent from the parsed DataFrame -- "
              "the RSST label in FIELD_MAP never matched anything in this file. "
              "Check ships_parser.py --peek output for the actual SST label "
              "(e.g. it may be age-tagged like RSST0/RSST1).")
        return False

    n_total = len(df)
    n_nonnull = df["sst"].notna().sum()
    frac = n_nonnull / n_total if n_total else 0.0
    print(f"{n_nonnull} of {n_total} rows ({frac:.1%}) have a non-null sst value.")

    if frac < 0.5:
        print("WARNING: majority of rows missing sst -- the ML model is likely "
              "training with a weakened or absent SST predictor. Check FIELD_MAP's "
              "RSST entry against the actual label present in your .dat file.")
        return False
    else:
        print("PASS: sst is present for a majority of rows.")
        return True


def main():
    if len(sys.argv) < 2:
        print("Usage: python diagnostics.py path/to/lsdiag_file.dat")
        sys.exit(1)

    path = sys.argv[1]
    print(f"Parsing {path} ...")
    df = load_ships_dat(path)
    print(f"Parsed {len(df)} rows, {df['storm_id'].nunique()} storms.")

    if df.empty:
        print("FAIL: parser returned 0 rows -- fix parsing before running "
              "any other diagnostic.")
        sys.exit(1)

    results = {}
    results["duplicate_rows"] = check_duplicate_rows(df)
    results["sst_coverage"] = check_sst_coverage(df)

    print("\nBuilding features for train/val check...")
    feat = build_features(df, horizon_steps=HORIZON_STEPS)
    if feat.empty:
        print("FAIL: build_features produced 0 rows -- cannot run train/val check.")
        results["train_val_disjoint"] = False
    else:
        results["train_val_disjoint"] = check_train_val_disjoint(feat)

    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    for name, passed in results.items():
        print(f"  [{'PASS' if passed else 'FAIL'}] {name}")

    if all(results.values()):
        print("\nAll checks passed -- the RMSE numbers from evaluate.py are "
              "backed by these guarantees, not just a plausible-looking number.")
    else:
        print("\nAt least one check FAILED -- do not present the current "
              "evaluate.py numbers until these are resolved.")
        sys.exit(1)


if __name__ == "__main__":
    main()
