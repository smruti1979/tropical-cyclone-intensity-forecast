"""
Run the real pipeline: parses a SHIPS lsdiag*.dat file (which already embeds
observed best-track VMAX/MSLP at each forecast time in the developmental
sample, so no separate IBTrACS merge is required), builds features, trains
XGBoost, and reports the same comparison as evaluate.py.

Usage:
    python run_real_data.py data/lsdiaga_1982_2023_sat_ts.dat

If you'd rather merge a real IBTrACS file (e.g. to cross-check SHIPS' own
VMAX/MSLP against an independent best-track source, or to add storms SHIPS
doesn't cover), use ibtracs_real_loader.load_ibtracs() and merge on
storm_id + nearest time -- see merge_with_ibtracs() below.
"""

import sys

import joblib
import pandas as pd

from features import build_features, storm_level_split, available_feature_cols
from ships_parser import load_ships_dat
from train_model import train, report_metrics, persistence_baseline, climatology_trend_baseline

HORIZON_STEPS = 4  # 4 * 6h = 24h ahead, must match the time spacing in your file


def merge_with_ibtracs(ships_df: pd.DataFrame, ibtracs_df: pd.DataFrame, tolerance_hours: int = 3) -> pd.DataFrame:
    """Optional: cross-check/replace SHIPS' own wind_kt/pressure_mb with an
    independent IBTrACS match (nearest time within tolerance, per storm)."""
    merged = []
    for storm_id, g_ships in ships_df.groupby("storm_id"):
        g_ib = ibtracs_df[ibtracs_df["storm_id"] == storm_id]
        if g_ib.empty:
            merged.append(g_ships)
            continue
        g = pd.merge_asof(
            g_ships.sort_values("time"), g_ib.sort_values("time")[["time", "wind_kt", "pressure_mb"]],
            on="time", direction="nearest", tolerance=pd.Timedelta(hours=tolerance_hours),
            suffixes=("", "_ibtracs"),
        )
        g["wind_kt"] = g["wind_kt_ibtracs"].fillna(g["wind_kt"])
        g["pressure_mb"] = g["pressure_mb_ibtracs"].fillna(g["pressure_mb"])
        merged.append(g.drop(columns=["wind_kt_ibtracs", "pressure_mb_ibtracs"]))
    return pd.concat(merged, ignore_index=True)


def main():
    if len(sys.argv) < 2:
        print("Usage: python run_real_data.py path/to/lsdiag_file.dat [path/to/ibtracs.csv]")
        sys.exit(1)

    ships_path = sys.argv[1]
    print(f"Parsing {ships_path} ...")
    df = load_ships_dat(ships_path)

    print("Columns found in df:", df.columns.tolist())
    print(df.head(2)) 
    
    print(f"Parsed {len(df)} rows across {df.storm_id.nunique()} storms")

    if len(sys.argv) > 2:
        from ibtracs_real_loader import load_ibtracs
        print(f"Cross-checking against IBTrACS file {sys.argv[2]} ...")
        ibtracs_df = load_ibtracs(sys.argv[2])
        df = merge_with_ibtracs(df, ibtracs_df)

    missing_env = [c for c in ["sst", "shear", "rh_mid", "ocean_heat_content", "potential_intensity"] if c not in df.columns]
    if missing_env:
        print(f"WARNING: missing predictor columns {missing_env} -- check FIELD_MAP in ships_parser.py "
              f"against your file's actual field labels (run --peek to inspect).")

    print("Building features...")
    feat = build_features(df, horizon_steps=HORIZON_STEPS)
    if feat.empty:
        print("No rows survived feature engineering -- likely a parsing mismatch. "
              "Run: python ships_parser.py <file> --peek 1  and compare against the raw text.")
        sys.exit(1)

    # feat_train, feat_val = storm_level_split(feat, val_frac=0.25)
    if feat["storm_id"].nunique() <= 1:
        raise ValueError(
        f"Only {feat['storm_id'].nunique()} unique storm_id found after parsing — "
        "cannot do a meaningful storm-level train/val split. This usually means "
        "the SHIPS parser is failing to distinguish storms (check atcf_id parsing "
        "in _parse_head), or your input file genuinely only has one storm in it. "
        "Run `python ships_parser.py <file> --peek 5` and inspect atcf_id across cases."
        )
    
    feat_train, feat_val = storm_level_split(feat, val_frac=0.25)

    # Hard assertion instead of trusting the split silently worked
    assert set(feat_train["storm_id"]).isdisjoint(set(feat_val["storm_id"])), \
    "Train/val storm leakage detected — storm_level_split is broken"

    print(f"Train rows: {len(feat_train)} ({feat_train.storm_id.nunique()} storms)")
    print(f"Val rows:   {len(feat_val)} ({feat_val.storm_id.nunique()} storms)")

    feature_cols = available_feature_cols(feat_train)
    print(f"Using feature columns: {feature_cols}")

    print("\nTraining XGBoost tendency model on real data...")
    model = train(feat_train, feat_val, feature_cols=feature_cols)
    joblib.dump(model, "outputs/xgb_tendency_model_real.joblib")

    y_val = feat_val["delta_wind"].values
    ml_pred = model.predict(feat_val[feature_cols])
    pers_pred = persistence_baseline(feat_val)
    clim_pred = climatology_trend_baseline(feat_val)

    print("\nValidation performance (predicting delta_wind over 24h) on REAL data:")
    report_metrics("Persistence", y_val, pers_pred)
    report_metrics("Climatology trend", y_val, clim_pred)
    report_metrics("ML (XGBoost)", y_val, ml_pred)

    feat_val = feat_val.copy()
    feat_val["ml_pred_delta"] = ml_pred
    feat_val["persistence_pred_delta"] = pers_pred
    feat_val["climatology_pred_delta"] = clim_pred
    feat_val.to_csv("outputs/val_predictions_real.csv", index=False)
    print("\nSaved outputs/val_predictions_real.csv -- run evaluate.py logic against this "
          "file (or point evaluate.py at it) to get the Kalman-fusion comparison on real data.")


if __name__ == "__main__":
    main()
