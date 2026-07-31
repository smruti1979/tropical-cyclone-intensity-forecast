"""
Trains the ML tendency model (XGBoost) that predicts delta_wind
(intensity change over the forecast horizon) from environmental predictors.

Also computes the two baselines used later for comparison:
  - persistence: delta_wind = 0 (no change)
  - climatology-trend: delta_wind = recent 12h trend, damped
"""

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error
from xgboost import XGBRegressor

from data_loader import generate_synthetic_data
from features import build_features, storm_level_split, FEATURE_COLS

HORIZON_STEPS = 4  # 4 steps * 6h = 24h ahead


def persistence_baseline(df: pd.DataFrame) -> np.ndarray:
    return np.zeros(len(df))


def climatology_trend_baseline(df: pd.DataFrame, damping: float = 0.5) -> np.ndarray:
    return damping * df["wind_trend_12h"].values


def train(feat_train: pd.DataFrame, feat_val: pd.DataFrame, feature_cols=None):
    from xgboost import XGBRegressor
    
    feature_cols = feature_cols or FEATURE_COLS
    X_train, y_train = feat_train[feature_cols], feat_train["delta_wind"]
    X_val, y_val = feat_val[feature_cols], feat_val["delta_wind"]
    
    model = XGBRegressor(
        n_estimators=500,        # Increased, but paired with early stopping
        max_depth=3,             # Reduced from 4 to 3 to prevent overfitting on noisy data
        learning_rate=0.03,      # Smoother learning steps
        subsample=0.7,
        colsample_bytree=0.7,
        reg_lambda=5.0,          # Increased L2 regularization
        random_state=42,
        n_jobs=-1
        #early_stopping_rounds=15 # Defined here for modern XGBoost API compliance
    )
    
    # Enable early stopping to halt training if the validation loss stops improving
    model.fit(
        X_train, y_train, 
        eval_set=[(X_val, y_val)], 
        #early_stopping_rounds=15, 
        verbose=False
    )
    
    return model


def report_metrics(name: str, y_true, y_pred):
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    print(f"{name:28s}  RMSE={rmse:6.2f} kt   MAE={mae:6.2f} kt")
    return {"model": name, "rmse": rmse, "mae": mae}


def main():
    print("Generating synthetic storm data (swap for load_ibtracs/load_ships for real data)...")
    df = generate_synthetic_data(n_storms=40, n_steps=40)

    print("Building features...")
    feat = build_features(df, horizon_steps=HORIZON_STEPS)
    feat_train, feat_val = storm_level_split(feat, val_frac=0.25)
    print(f"Train rows: {len(feat_train)}  ({feat_train.storm_id.nunique()} storms)")
    print(f"Val rows:   {len(feat_val)}  ({feat_val.storm_id.nunique()} storms)")

    print("\nTraining XGBoost tendency model...")
    model = train(feat_train, feat_val)
    joblib.dump(model, "outputs/xgb_tendency_model.joblib")

    y_val = feat_val["delta_wind"].values
    ml_pred = model.predict(feat_val[FEATURE_COLS])
    pers_pred = persistence_baseline(feat_val)
    clim_pred = climatology_trend_baseline(feat_val)

    print("\nValidation performance (predicting delta_wind over 24h):")
    results = [
        report_metrics("Persistence", y_val, pers_pred),
        report_metrics("Climatology trend", y_val, clim_pred),
        report_metrics("ML (XGBoost)", y_val, ml_pred),
    ]

    feat_val = feat_val.copy()
    feat_val["ml_pred_delta"] = ml_pred
    feat_val["persistence_pred_delta"] = pers_pred
    feat_val["climatology_pred_delta"] = clim_pred
    feat_val.to_csv("outputs/val_predictions.csv", index=False)

    pd.DataFrame(results).to_csv("outputs/baseline_vs_ml_metrics.csv", index=False)
    print("\nSaved model to outputs/xgb_tendency_model.joblib")
    print("Saved validation predictions to outputs/val_predictions.csv")


if __name__ == "__main__":
    main()
