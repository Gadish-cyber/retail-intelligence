from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from evaluation.regression_metrics import regression_metrics
from preprocessing.feature_engineering import FORECAST_FEATURES, forecasting_features


def chronological_split(frame: pd.DataFrame, train_fraction: float = 0.7, validation_fraction: float = 0.15):
    if train_fraction <= 0 or validation_fraction <= 0 or train_fraction + validation_fraction >= 1:
        raise ValueError("Train and validation fractions must be positive and sum to less than one.")
    train_end = int(len(frame) * train_fraction)
    validation_end = int(len(frame) * (train_fraction + validation_fraction))
    if train_end < 1 or validation_end <= train_end or validation_end >= len(frame):
        raise ValueError("Not enough daily observations for chronological train/validation/test splits.")
    return frame.iloc[:train_end], frame.iloc[train_end:validation_end], frame.iloc[validation_end:]


def compare_forecasters(sales: pd.DataFrame, *, polynomial_degree: int = 2, ann_epochs: int = 60) -> dict:
    featured = forecasting_features(sales)
    train, validation, test = chronological_split(featured)
    train_validation = pd.concat([train, validation])
    x_train = train[FORECAST_FEATURES]
    y_train = train["Sales"]
    x_validation = validation[FORECAST_FEATURES]
    y_validation = validation["Sales"]
    x_final = train_validation[FORECAST_FEATURES]
    y_final = train_validation["Sales"]
    x_test = test[FORECAST_FEATURES]
    y_test = test["Sales"]
    predictions: dict[str, np.ndarray] = {}
    validation_scores = {}
    execution_times = {}
    models = {
        "Linear Regression": make_pipeline(StandardScaler(), LinearRegression()),
        "Polynomial Regression": make_pipeline(
            StandardScaler(), PolynomialFeatures(degree=polynomial_degree, include_bias=False), LinearRegression()
        ),
    }
    for name, model in models.items():
        started = time.perf_counter()
        model.fit(x_train, y_train)
        validation_prediction = model.predict(x_validation)
        validation_scores[name] = regression_metrics(y_validation, validation_prediction)["RMSE"]
        model.fit(x_final, y_final)
        predictions[name] = model.predict(x_test)
        execution_times[name] = time.perf_counter() - started

    from tensorflow import keras

    keras.utils.set_random_seed(42)
    scaler = StandardScaler().fit(x_train)
    target_scaler = StandardScaler().fit(y_train.to_numpy().reshape(-1, 1))
    ann = _build_ann()
    started = time.perf_counter()
    history = ann.fit(
        scaler.transform(x_train),
        target_scaler.transform(y_train.to_numpy().reshape(-1, 1)),
        validation_data=(
            scaler.transform(x_validation),
            target_scaler.transform(y_validation.to_numpy().reshape(-1, 1)),
        ),
        epochs=ann_epochs,
        batch_size=32,
        callbacks=[keras.callbacks.EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True)],
        verbose=0,
    )
    validation_ann = target_scaler.inverse_transform(
        ann.predict(scaler.transform(x_validation), verbose=0)
    ).reshape(-1)
    validation_scores["Artificial Neural Network"] = regression_metrics(y_validation, validation_ann)["RMSE"]
    tuning_epochs_run = len(history.history["loss"])
    validation_best_epoch = int(np.argmin(history.history["val_loss"])) + 1

    final_scaler = StandardScaler().fit(x_final)
    final_target_scaler = StandardScaler().fit(y_final.to_numpy().reshape(-1, 1))
    keras.utils.set_random_seed(42)
    ann = _build_ann()
    ann.fit(
        final_scaler.transform(x_final),
        final_target_scaler.transform(y_final.to_numpy().reshape(-1, 1)),
        epochs=tuning_epochs_run,
        batch_size=32,
        shuffle=False,
        verbose=0,
    )
    ann_prediction = final_target_scaler.inverse_transform(
        ann.predict(final_scaler.transform(x_test), verbose=0)
    ).reshape(-1)
    predictions["Artificial Neural Network"] = ann_prediction
    execution_times["Artificial Neural Network"] = time.perf_counter() - started

    naive_prediction = test["lag_1"].to_numpy()
    predictions["Naive (previous day)"] = naive_prediction
    validation_scores["Naive (previous day)"] = regression_metrics(
        y_validation, validation["lag_1"].to_numpy()
    )["RMSE"]
    execution_times["Naive (previous day)"] = 0.0
    results = [
        {
            "Algorithm": name,
            **regression_metrics(y_test, prediction),
            "ExecutionSeconds": execution_times[name],
        }
        for name, prediction in predictions.items()
    ]
    return {
        "metrics": pd.DataFrame(results).sort_values("RMSE").reset_index(drop=True),
        "validation_metrics": pd.DataFrame(
            [{"Algorithm": name, "ValidationRMSE": value} for name, value in validation_scores.items()]
        ).sort_values("ValidationRMSE").reset_index(drop=True),
        "predictions": {
            name: pd.DataFrame({"Date": test["Date"].to_numpy(), "Actual": y_test.to_numpy(), "Predicted": value})
            for name, value in predictions.items()
        },
        "splits": {"train": len(train), "validation": len(validation), "test": len(test)},
        "model": ann,
        "scaler": final_scaler,
        "target_scaler": final_target_scaler,
        "ann_training": {
            "max_epochs": ann_epochs,
            "tuning_epochs_run": tuning_epochs_run,
            "validation_best_epoch": validation_best_epoch,
            "final_refit_epochs": tuning_epochs_run,
            "batch_size": 32,
            "learning_rate": 0.001,
            "random_state": 42,
        },
        "selected_algorithm": min(validation_scores, key=validation_scores.get),
        "forecast_model": (
            ann
            if min(validation_scores, key=validation_scores.get) == "Artificial Neural Network"
            else models[min(validation_scores, key=validation_scores.get)]
        ),
        "forecast_scaler": (
            final_scaler
            if min(validation_scores, key=validation_scores.get) == "Artificial Neural Network"
            else None
        ),
        "forecast_target_scaler": (
            final_target_scaler
            if min(validation_scores, key=validation_scores.get) == "Artificial Neural Network"
            else None
        ),
        "features": featured,
    }


def experiment_polynomial_degrees(sales: pd.DataFrame, degrees=(2, 3, 4)) -> pd.DataFrame:
    featured = forecasting_features(sales)
    train, validation, test = chronological_split(featured)
    train_validation = pd.concat([train, validation])
    results = []
    for degree in degrees:
        if degree < 1 or degree > 5:
            raise ValueError("Polynomial degrees must be between 1 and 5.")
        model = make_pipeline(
            StandardScaler(),
            PolynomialFeatures(degree=degree, include_bias=False),
            LinearRegression(),
        )
        started = time.perf_counter()
        model.fit(train[FORECAST_FEATURES], train["Sales"])
        validation_prediction = model.predict(validation[FORECAST_FEATURES])
        validation_metrics = regression_metrics(validation["Sales"], validation_prediction)
        model.fit(train_validation[FORECAST_FEATURES], train_validation["Sales"])
        test_prediction = model.predict(test[FORECAST_FEATURES])
        results.append(
            {
                "Algorithm": "Polynomial Regression",
                "Degree": degree,
                "ValidationRMSE": validation_metrics["RMSE"],
                **{f"Test{key}": value for key, value in regression_metrics(test["Sales"], test_prediction).items()},
                "ExecutionSeconds": time.perf_counter() - started,
            }
        )
    return pd.DataFrame(results)


def rolling_origin_evaluation(
    sales: pd.DataFrame,
    *,
    test_size: int = 30,
    n_splits: int = 3,
    min_train_size: int = 180,
) -> pd.DataFrame:
    featured = forecasting_features(sales)
    first_test_start = len(featured) - test_size * n_splits
    if test_size < 1 or n_splits < 1 or first_test_start < min_train_size:
        raise ValueError("Insufficient observations for the requested expanding-window evaluation.")
    results = []
    for fold in range(n_splits):
        test_start = first_test_start + fold * test_size
        train = featured.iloc[:test_start]
        test = featured.iloc[test_start : test_start + test_size]
        model = make_pipeline(StandardScaler(), LinearRegression())
        started = time.perf_counter()
        model.fit(train[FORECAST_FEATURES], train["Sales"])
        prediction = model.predict(test[FORECAST_FEATURES])
        results.append(
            {
                "Fold": fold + 1,
                "Algorithm": "Linear Regression",
                "TrainRows": len(train),
                "TestStart": test["Date"].min(),
                "TestEnd": test["Date"].max(),
                **regression_metrics(test["Sales"], prediction),
                "ExecutionSeconds": time.perf_counter() - started,
            }
        )
        results.append(
            {
                "Fold": fold + 1,
                "Algorithm": "Naive (previous day)",
                "TrainRows": len(train),
                "TestStart": test["Date"].min(),
                "TestEnd": test["Date"].max(),
                **regression_metrics(test["Sales"], test["lag_1"]),
                "ExecutionSeconds": 0.0,
            }
        )
    return pd.DataFrame(results)


def _build_ann():
    from tensorflow import keras

    ann = keras.Sequential(
        [
            keras.layers.Input(shape=(len(FORECAST_FEATURES),)),
            keras.layers.Dense(32, activation="relu"),
            keras.layers.Dense(16, activation="relu"),
            keras.layers.Dense(1),
        ]
    )
    ann.compile(optimizer="adam", loss="mse", metrics=["mae"])
    return ann


def forecast_future(
    sales: pd.DataFrame,
    model,
    scaler=None,
    target_scaler=None,
    *,
    days: int = 14,
) -> pd.DataFrame:
    if days < 1 or days > 365:
        raise ValueError("Forecast horizon must be between 1 and 365 days.")
    history = sales.copy().sort_values("Date").reset_index(drop=True)
    output = []
    for _ in range(days):
        next_date = pd.to_datetime(history["Date"].iloc[-1]) + pd.Timedelta(days=1)
        row = pd.DataFrame({"Date": [next_date], "Sales": [0.0]})
        combined = pd.concat([history, row], ignore_index=True)
        features = forecasting_features(combined).tail(1)
        if features.empty:
            raise ValueError("Insufficient history to compute forecast lag features.")
        model_input = scaler.transform(features[FORECAST_FEATURES]) if scaler is not None else features[FORECAST_FEATURES]
        prediction = model.predict(model_input, verbose=0) if target_scaler is not None else model.predict(model_input)
        if target_scaler is not None:
            prediction = target_scaler.inverse_transform(np.asarray(prediction).reshape(-1, 1))
        value = float(np.asarray(prediction).reshape(-1)[0])
        output.append({"Date": next_date, "Forecast": value})
        history = pd.concat([history, pd.DataFrame({"Date": [next_date], "Sales": [value]})], ignore_index=True)
    return pd.DataFrame(output)