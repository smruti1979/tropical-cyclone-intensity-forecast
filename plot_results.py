import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from kalman_fusion import ScalarKalmanFusion, estimate_background_error_variance, simulate_observation

OBS_ERROR_VAR = 5.0 ** 2


def bar_chart():
    summary = pd.read_csv("outputs/final_comparison.csv")
    fig, ax = plt.subplots(figsize=(7, 4))
    colors = ["#888780", "#B4B2A9", "#7F77DD", "#F0997B", "#1D9E75"]
    ax.bar(summary["method"], summary["rmse_kt"], color=colors)
    ax.set_ylabel("RMSE (kt)")
    ax.set_title("24h intensity forecast error by method")
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    plt.savefig("outputs/comparison_bar_chart.png", dpi=150)
    plt.close()
    print("Saved outputs/comparison_bar_chart.png")


def storm_timeseries():
    val = pd.read_csv("outputs/val_predictions.csv")
    storm_id = val["storm_id"].iloc[0]
    s = val[val["storm_id"] == storm_id].sort_values("time").reset_index(drop=True)

    y_true_future = s["target_wind_future"].values
    ml_background = s["wind_kt"].values + s["ml_pred_delta"].values
    P_b = estimate_background_error_variance(val["target_wind_future"], val["wind_kt"] + val["ml_pred_delta"])
    obs = simulate_observation(y_true_future, OBS_ERROR_VAR, seed=2)
    fusion = ScalarKalmanFusion(background_error_var=P_b, obs_error_var=OBS_ERROR_VAR)
    analysis = fusion.fuse(ml_background, obs).analysis

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(s["time"], y_true_future, label="Truth (best track)", color="#2C2C2A", linewidth=2)
    ax.plot(s["time"], ml_background, label="ML background", color="#7F77DD", linestyle="--")
    ax.scatter(s["time"], obs, label="Simulated observation", color="#F0997B", s=20)
    ax.plot(s["time"], analysis, label="ML + Kalman fusion (analysis)", color="#1D9E75", linewidth=2)
    ax.set_ylabel("Max wind (kt), 24h ahead")
    ax.set_title(f"Storm {storm_id}: background vs fused analysis")
    ax.legend(fontsize=8)
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    plt.savefig("outputs/storm_timeseries_example.png", dpi=150)
    plt.close()
    print("Saved outputs/storm_timeseries_example.png")


if __name__ == "__main__":
    bar_chart()
    storm_timeseries()
