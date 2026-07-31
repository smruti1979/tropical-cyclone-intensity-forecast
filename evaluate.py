"""
End-to-end evaluation: loads the trained model's validation predictions,
runs the Kalman fusion (DA) step against simulated observations, and
compares RMSE/MAE across:
    1. Persistence
    2. Climatology trend
    3. ML only (XGBoost tendency model)
    4. ML + Kalman fusion (DA step)   <-- the POC's main contribution
"""

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error

from kalman_fusion import ScalarKalmanFusion, estimate_background_error_variance, simulate_observation

# OBS_ERROR_VAR = 5.0 ** 2  # ~5 kt observation uncertainty (Dvorak-estimate-like)
OBS_ERROR_VAR = 10.0 ** 2  # # ~10 kt observation uncertainty 


def rmse_mae(y_true, y_pred):
    return (
        np.sqrt(mean_squared_error(y_true, y_pred)),
        mean_absolute_error(y_true, y_pred),
    )


def main():
    # val = pd.read_csv("outputs/val_predictions.csv")
    val = pd.read_csv("outputs/val_predictions_real.csv")

    # True future intensity and each method's background forecast of it.
    y_true_future = val["target_wind_future"].values
    ml_background = val["wind_kt"].values + val["ml_pred_delta"].values
    persistence_background = val["wind_kt"].values + val["persistence_pred_delta"].values
    climatology_background = val["wind_kt"].values + val["climatology_pred_delta"].values

    # Estimate the ML background's error variance from its own residuals,
    # then simulate an observation of the true future intensity (OSSE-style)
    # to assimilate.
    P_b = estimate_background_error_variance(y_true_future, ml_background)
    obs = simulate_observation(y_true_future, OBS_ERROR_VAR, seed=1)

    fusion = ScalarKalmanFusion(background_error_var=P_b, obs_error_var=OBS_ERROR_VAR)
    result = fusion.fuse(background=ml_background, obs=obs)

    rows = []
    for name, pred in [
        ("Persistence", persistence_background),
        ("Climatology trend", climatology_background),
        ("ML only (XGBoost)", ml_background),
        ("Observation alone", obs),
        ("ML + Kalman fusion (DA)", result.analysis),
    ]:
        rmse, mae = rmse_mae(y_true_future, pred)
        rows.append({"method": name, "rmse_kt": round(rmse, 2), "mae_kt": round(mae, 2)})

    summary = pd.DataFrame(rows)
    print(f"Estimated background error variance (P_b): {P_b:.2f}  (std ~{np.sqrt(P_b):.2f} kt)")
    print(f"Assumed observation error variance (R):     {OBS_ERROR_VAR:.2f}  (std ~{np.sqrt(OBS_ERROR_VAR):.2f} kt)")
    print(f"Mean Kalman gain: {result.kalman_gain.mean():.2f}\n")
    print(summary.to_string(index=False))

    summary.to_csv("outputs/final_comparison.csv", index=False)
    print("\nSaved outputs/final_comparison.csv")


if __name__ == "__main__":
    main()
