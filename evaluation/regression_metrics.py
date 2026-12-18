from __future__ import annotations

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def regression_metrics(actual, predicted) -> dict[str, float]:
    actual_array = np.asarray(actual, dtype=float)
    predicted_array = np.asarray(predicted, dtype=float)
    if actual_array.size == 0 or actual_array.shape != predicted_array.shape:
        raise ValueError("Actual and predicted values must have matching, non-empty shapes.")
    mse = float(mean_squared_error(actual_array, predicted_array))
    return {
        "MAE": float(mean_absolute_error(actual_array, predicted_array)),
        "MSE": mse,
        "RMSE": float(np.sqrt(mse)),
        "R2": float(r2_score(actual_array, predicted_array)),
    }