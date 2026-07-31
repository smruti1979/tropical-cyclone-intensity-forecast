"""
Scalar Kalman fusion ("DA step") for the TC intensity POC.

This is the data-assimilation analogue: instead of trusting the ML/background
forecast alone, we treat it as a *prior* with an estimated error variance,
treat an incoming observation as noisy with its own error variance, and
combine them optimally (minimum-variance) the way a real DA system combines
a background forecast with observations.

    K = P_b / (P_b + R)                    # Kalman gain
    analysis = background + K * (obs - background)
    P_a = (1 - K) * P_b                    # posterior (analysis) variance

Where:
    background : the prior estimate (here: current intensity + ML-predicted
                 tendency, i.e. background = wind_kt + ml_pred_delta)
    P_b        : background error variance (estimated from validation
                 residuals of the background forecast)
    obs        : an observation of the true intensity (real or OSSE-simulated,
                 with injected noise of variance R)
    R          : observation error variance (assumed instrument/estimate
                 uncertainty, e.g. ~5 kt for Dvorak-based intensity estimates)
"""

from dataclasses import dataclass

import numpy as np


@dataclass
class KalmanFusionResult:
    analysis: np.ndarray
    kalman_gain: np.ndarray
    analysis_variance: np.ndarray


class ScalarKalmanFusion:
    """
    A minimal sequential DA step. P_b can be a fixed scalar (simplest case)
    or a per-sample array (e.g. larger P_b when the ML model is known to be
    less confident, such as at higher lead times or for rapidly intensifying
    storms) -- pass an array of the same length as `background` if you have
    per-sample uncertainty estimates.
    """

    def __init__(self, background_error_var: float, obs_error_var: float):
        self.P_b = background_error_var
        self.R = obs_error_var

    def fuse(self, background: np.ndarray, obs: np.ndarray) -> KalmanFusionResult:
        background = np.asarray(background, dtype=float)
        obs = np.asarray(obs, dtype=float)

        P_b = np.asarray(self.P_b, dtype=float)
        R = np.asarray(self.R, dtype=float)

        K = P_b / (P_b + R)
        analysis = background + K * (obs - background)
        P_a = (1 - K) * P_b

        return KalmanFusionResult(
            analysis=analysis,
            kalman_gain=np.broadcast_to(K, background.shape),
            analysis_variance=np.broadcast_to(P_a, background.shape),
        )


def estimate_background_error_variance(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Estimate P_b from background-forecast residuals on a validation set."""
    residuals = np.asarray(y_true) - np.asarray(y_pred)
    return float(np.var(residuals))


def simulate_observation(true_value: np.ndarray, obs_error_var: float, seed: int = 0) -> np.ndarray:
    """OSSE-style synthetic observation: truth + Gaussian noise of variance R."""
    rng = np.random.default_rng(seed)
    noise = rng.normal(0, np.sqrt(obs_error_var), size=np.asarray(true_value).shape)
    return np.asarray(true_value) + noise
