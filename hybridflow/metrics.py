"""
Uncertainty quantification evaluation metrics.

Implements the metrics used in the HybridFlow paper (Appendix D):
  - RMSE
  - NLL (Negative Log-Likelihood, assuming Gaussian predictive distribution)
  - ECE  (Expected Calibration Error)
  - PICP (Prediction Interval Coverage Probability)
  - MPIW (Mean Prediction Interval Width)
  - Winkler Score
  - CRPS (Continuous Ranked Probability Score)

All functions accept plain numpy arrays.
"""

import numpy as np
from scipy import stats


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root Mean Squared Error."""
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def nll_gaussian(
    y_true: np.ndarray, mean: np.ndarray, std: np.ndarray, eps: float = 1e-6
) -> float:
    """
    Negative log-likelihood under a Gaussian predictive distribution.

    NLL = (1/N) Σ  [0.5 * log(2π σ²) + (y - μ)² / (2σ²)]
    """
    std = np.clip(std, eps, None)
    nll = 0.5 * np.log(2 * np.pi * std**2) + (y_true - mean) ** 2 / (2 * std**2)
    return float(nll.mean())


def ece(
    y_true: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    n_bins: int = 15,
    eps: float = 1e-6,
) -> float:
    """
    Expected Calibration Error for a Gaussian predictive distribution.

    Partitions confidence levels into bins and measures the average gap
    between nominal coverage and empirical coverage.

    Args:
        y_true: Ground-truth targets, shape (N,).
        mean: Predicted means, shape (N,).
        std: Predicted standard deviations, shape (N,).
        n_bins: Number of equal-width confidence bins.
        eps: Numerical stability floor for std.

    Returns:
        ECE scalar (lower is better; 0 = perfect calibration).
    """
    std = np.clip(std, eps, None)
    ece_val = 0.0
    confidence_levels = np.linspace(0.01, 0.99, n_bins)

    for conf in confidence_levels:
        # Symmetric interval at the given confidence level
        z_score = stats.norm.ppf((1 + conf) / 2)
        lower = mean - z_score * std
        upper = mean + z_score * std
        coverage = np.mean((y_true >= lower) & (y_true <= upper))
        ece_val += abs(coverage - conf)

    return float(ece_val / n_bins)


def picp(
    y_true: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    confidence: float = 0.95,
    eps: float = 1e-6,
) -> float:
    """
    Prediction Interval Coverage Probability.

    Fraction of true values falling within the `confidence`-level interval.

    Args:
        y_true: Ground-truth targets, shape (N,).
        mean: Predicted means, shape (N,).
        std: Predicted standard deviations, shape (N,).
        confidence: Nominal coverage level. Default: 0.95.

    Returns:
        Empirical coverage fraction.
    """
    std = np.clip(std, eps, None)
    z_score = stats.norm.ppf((1 + confidence) / 2)
    lower = mean - z_score * std
    upper = mean + z_score * std
    return float(np.mean((y_true >= lower) & (y_true <= upper)))


def mpiw(
    mean: np.ndarray,
    std: np.ndarray,
    confidence: float = 0.95,
    eps: float = 1e-6,
) -> float:
    """
    Mean Prediction Interval Width.

    Average width of the `confidence`-level symmetric Gaussian interval.
    """
    std = np.clip(std, eps, None)
    z_score = stats.norm.ppf((1 + confidence) / 2)
    return float(np.mean(2 * z_score * std))


def winkler_score(
    y_true: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    confidence: float = 0.95,
    eps: float = 1e-6,
) -> float:
    """
    Winkler Score — penalises both wide intervals and mis-coverage.

    Lower scores indicate sharper, better-calibrated predictive intervals.
    """
    std = np.clip(std, eps, None)
    alpha = 1 - confidence
    z_score = stats.norm.ppf(1 - alpha / 2)
    lower = mean - z_score * std
    upper = mean + z_score * std
    width = upper - lower

    penalty = np.where(
        y_true < lower,
        (2 / alpha) * (lower - y_true),
        np.where(y_true > upper, (2 / alpha) * (y_true - upper), 0.0),
    )
    return float((width + penalty).mean())


def crps(
    y_true: np.ndarray, mean: np.ndarray, std: np.ndarray, eps: float = 1e-6
) -> float:
    """
    Continuous Ranked Probability Score for a Gaussian predictive distribution.

    CRPS(N(μ, σ²), y) = σ [y_std (2Φ(y_std) − 1) + 2φ(y_std) − 1/√π]

    where y_std = (y − μ) / σ.  Lower CRPS is better.
    """
    std = np.clip(std, eps, None)
    y_std = (y_true - mean) / std
    phi = stats.norm.pdf(y_std)
    Phi = stats.norm.cdf(y_std)
    score = std * (y_std * (2 * Phi - 1) + 2 * phi - 1 / np.sqrt(np.pi))
    return float(score.mean())


def evaluate_all(
    y_true: np.ndarray,
    prediction: np.ndarray,
    total_std: np.ndarray,
    aleatoric_std: "np.ndarray | None" = None,
    epistemic_std: "np.ndarray | None" = None,
    confidence: float = 0.95,
) -> dict:
    """
    Compute the full suite of metrics used in the HybridFlow paper.

    Args:
        y_true: Ground-truth targets, shape (N,).
        prediction: Point predictions, shape (N,).
        total_std: Total uncertainty (σ_al + σ_ep), shape (N,).
        aleatoric_std: Aleatoric component (optional), shape (N,).
        epistemic_std: Epistemic component (optional), shape (N,).
        confidence: Coverage level for interval metrics. Default: 0.95.

    Returns:
        dict with keys: rmse, nll, ece, picp, mpiw, winkler, crps.
        If aleatoric_std / epistemic_std are provided, the dict also
        contains 'aleatoric' and 'epistemic' sub-dicts with the same keys.
    """
    y_true = y_true.squeeze()
    prediction = prediction.squeeze()
    total_std = total_std.squeeze()

    results = {
        "rmse": rmse(y_true, prediction),
        "nll": nll_gaussian(y_true, prediction, total_std),
        "ece": ece(y_true, prediction, total_std),
        "picp": picp(y_true, prediction, total_std, confidence),
        "mpiw": mpiw(prediction, total_std, confidence),
        "winkler": winkler_score(y_true, prediction, total_std, confidence),
        "crps": crps(y_true, prediction, total_std),
    }

    for name, comp_std in [
        ("aleatoric", aleatoric_std),
        ("epistemic", epistemic_std),
    ]:
        if comp_std is not None:
            comp_std = comp_std.squeeze()
            results[name] = {
                "nll": nll_gaussian(y_true, prediction, comp_std),
                "ece": ece(y_true, prediction, comp_std),
                "picp": picp(y_true, prediction, comp_std, confidence),
                "mpiw": mpiw(prediction, comp_std, confidence),
                "winkler": winkler_score(y_true, prediction, comp_std, confidence),
                "crps": crps(y_true, prediction, comp_std),
            }

    return results