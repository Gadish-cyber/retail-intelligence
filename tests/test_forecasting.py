import numpy as np
import pandas as pd
import pytest

from evaluation.regression_metrics import regression_metrics
from models.sales_forecasting.regression import (
    chronological_split,
    experiment_polynomial_degrees,
    forecast_future,
    rolling_origin_evaluation,
)
from preprocessing.feature_engineering import forecasting_features


def test_forecast_features_use_only_prior_observations():
    sales = pd.DataFrame(
        {"Date": pd.date_range("2020-01-01", periods=30), "Sales": np.arange(30, dtype=float)}
    )
    features = forecasting_features(sales)
    assert features.iloc[0]["lag_1"] == 13
    assert features.iloc[0]["rolling_mean_7"] == 10


def test_chronological_split_preserves_time_order():
    frame = pd.DataFrame({"Date": pd.date_range("2020-01-01", periods=100)})
    train, validation, test = chronological_split(frame)
    assert train["Date"].max() < validation["Date"].min()
    assert validation["Date"].max() < test["Date"].min()


def test_regression_metrics_include_requested_measures():
    metrics = regression_metrics([1, 2, 3], [1, 3, 2])
    assert metrics["MAE"] == pytest.approx(2 / 3)
    assert metrics["MSE"] == pytest.approx(2 / 3)
    assert metrics["RMSE"] == pytest.approx(np.sqrt(2 / 3))
    assert metrics["R2"] == pytest.approx(0)


def test_future_forecast_advances_dates_and_uses_recursive_lag():
    class PreviousDayModel:
        def predict(self, features):
            return features["lag_1"].to_numpy()

    sales = pd.DataFrame(
        {"Date": pd.date_range("2020-01-01", periods=30), "Sales": np.arange(30, dtype=float)}
    )
    future = forecast_future(sales, PreviousDayModel(), days=3)
    assert future["Date"].tolist() == list(pd.date_range("2020-01-31", periods=3))
    assert future["Forecast"].tolist() == [29.0, 29.0, 29.0]


def test_polynomial_experiment_reports_validation_and_holdout_metrics():
    sales = pd.DataFrame(
        {"Date": pd.date_range("2020-01-01", periods=120), "Sales": np.arange(120, dtype=float)}
    )
    results = experiment_polynomial_degrees(sales, degrees=(2, 3))
    assert results["Degree"].tolist() == [2, 3]
    assert results["ValidationRMSE"].notna().all()
    assert results["TestRMSE"].notna().all()


def test_rolling_origin_uses_expanding_training_windows():
    sales = pd.DataFrame(
        {"Date": pd.date_range("2020-01-01", periods=120), "Sales": np.arange(120, dtype=float)}
    )
    results = rolling_origin_evaluation(sales, test_size=10, n_splits=2, min_train_size=50)
    assert len(results) == 4
    assert results.groupby("Fold")["TrainRows"].first().is_monotonic_increasing