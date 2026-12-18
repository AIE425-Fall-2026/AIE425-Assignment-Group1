# AIE425 Assignment 1 - Shared utilities (utils/metrics.py)
# Group 1 - Track D (Whole Group)
#   Member 1: Mazen Hossam          ID: 221100514
#   Member 2: Ahmed Wael Tayea      ID: B2000006
#   Member 3: Ibrahim El Gaaly      ID: A20000011
#
# Accuracy and coverage metrics. MAE and RMSE are computed ONLY over test pairs
# that actually received a prediction; coverage is reported SEPARATELY, so
# methods with different coverage are never ranked by MAE/RMSE alone.

import math

import numpy as np


def _aligned(actual, predicted):
    """Return actual/predicted arrays restricted to positions where a prediction
    exists (not NaN)."""
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    mask = ~np.isnan(predicted)
    return actual[mask], predicted[mask]


def mae(actual, predicted) -> float:
    """Mean absolute error over successfully predicted pairs."""
    a, p = _aligned(actual, predicted)
    if len(a) == 0:
        return float("nan")
    return float(np.mean(np.abs(a - p)))


def rmse(actual, predicted) -> float:
    """Root mean squared error over successfully predicted pairs."""
    a, p = _aligned(actual, predicted)
    if len(a) == 0:
        return float("nan")
    return float(math.sqrt(np.mean((a - p) ** 2)))


def coverage(predicted, n_eligible: int | None = None) -> float:
    """Prediction coverage as a percentage: |P| / |E| * 100.

    |P| = number of eligible pairs that received a prediction (non-NaN).
    |E| = number of eligible pairs requested (defaults to len(predicted)).
    """
    predicted = np.asarray(predicted, dtype=float)
    requested = len(predicted) if n_eligible is None else n_eligible
    if requested == 0:
        return float("nan")
    successful = int(np.sum(~np.isnan(predicted)))
    return successful / requested * 100.0


def evaluate(actual, predicted, n_eligible: int | None = None) -> dict:
    """All three metrics at once, plus the raw success/request counts."""
    predicted = np.asarray(predicted, dtype=float)
    requested = len(predicted) if n_eligible is None else n_eligible
    successful = int(np.sum(~np.isnan(predicted)))
    return {
        "MAE": mae(actual, predicted),
        "RMSE": rmse(actual, predicted),
        "coverage_pct": coverage(predicted, requested),
        "n_predicted": successful,
        "n_requested": requested,
    }
