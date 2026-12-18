from __future__ import annotations

import json
import hashlib
import importlib.metadata
import logging
import os
import platform
import sys
import time
import argparse
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from evaluation.model_comparison import save_experiment_results
from models.anomaly_detection.detection import compare_anomaly_detectors, experiment_contamination_settings
from models.customer_segmentation.clustering import compare_segments
from models.market_basket.apriori import experiment_support_thresholds, mine_associations
from models.sales_forecasting.regression import (
    compare_forecasters,
    experiment_polynomial_degrees,
    forecast_future,
    rolling_origin_evaluation,
)
from preprocessing.feature_engineering import daily_sales
from utils.configuration import PROJECT_ROOT, RESULTS_DIR, SAVED_MODELS_DIR, configure_logging
from utils.data_loader import load_retail_data


def resolve_dataset_source(name: str) -> Path:
    root = PROJECT_ROOT / "data" / "raw"
    choices = {
        "online-retail": root / "online+retail" / "Online Retail.xlsx",
        "olist": root / "archive",
        "rossmann": root / "rossmann-store-sales",
    }
    source = choices[name]
    if not source.exists():
        raise FileNotFoundError(f"Selected dataset source does not exist: {source}")
    return source


def dataset_sha256(source: Path) -> str:
    digest = hashlib.sha256()
    files = sorted(source.rglob("*")) if source.is_dir() else [source]
    for path in files:
        if path.is_file():
            digest.update(path.relative_to(source if source.is_dir() else path.parent).as_posix().encode("utf-8"))
            digest.update(path.read_bytes())
    return digest.hexdigest()


def main() -> None:
    global RESULTS_DIR, SAVED_MODELS_DIR
    parser = argparse.ArgumentParser(description="Run reproducible smart-retail experiments.")
    parser.add_argument("--dataset", choices=("online-retail", "olist", "rossmann"), default="online-retail")
    parser.add_argument("--results-dir", type=Path)
    parser.add_argument("--saved-models-dir", type=Path)
    args = parser.parse_args()
    if args.results_dir:
        RESULTS_DIR = args.results_dir
    else:
        RESULTS_DIR = RESULTS_DIR / args.dataset
    if args.saved_models_dir:
        SAVED_MODELS_DIR = args.saved_models_dir
    else:
        SAVED_MODELS_DIR = SAVED_MODELS_DIR / args.dataset

    configure_logging()
    logger = logging.getLogger("experiments")
    started = time.perf_counter()
    dataset_path = resolve_dataset_source(args.dataset)
    data = load_retail_data(dataset_path)
    import tensorflow as tf

    source_sha256 = None
    if dataset_path is not None:
        source_sha256 = dataset_sha256(dataset_path)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    SAVED_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    metadata = {
        "run_utc": datetime.now(timezone.utc).isoformat(),
        "random_state": 42,
        "environment": {
            "os": platform.platform(),
            "python": sys.version.split()[0],
            "cpu": platform.processor(),
            "logical_processors": os.cpu_count(),
            "tensorflow_gpu_devices": [device.name for device in tf.config.list_physical_devices("GPU")],
            "libraries": {
                name: importlib.metadata.version(name)
                for name in (
                    "streamlit",
                    "pandas",
                    "numpy",
                    "scikit-learn",
                    "tensorflow",
                    "mlxtend",
                    "plotly",
                    "openpyxl",
                    "joblib",
                    "pytest",
                )
            },
        },
        "traceability": {
            "dataset_filename": dataset_path.name if dataset_path is not None else None,
            "dataset_sha256": source_sha256,
            "version_control": "No Git repository was present in the workspace at experiment time.",
        },
        "dataset": {
            "rows_after_cleaning": len(data),
            "distinct_invoices": int(data["InvoiceNo"].nunique()),
            "identified_customers": int(data["CustomerID"].nunique()),
            "cancellations": int(data["IsCancellation"].sum()),
            "returns": int(data["IsReturn"].sum()),
            "signed_revenue": float(data["Revenue"].sum()),
            "cleaning": "deduplicate exact rows; parse dates/numerics; retain negative quantities and cancellation lines",
        },
        "experiments": {},
    }

    logger.info("Running chronological sales forecast comparison.")
    forecast = compare_forecasters(daily_sales(data))
    save_experiment_results(forecast["metrics"], RESULTS_DIR / "sales_forecasting.csv")
    save_experiment_results(forecast["validation_metrics"], RESULTS_DIR / "sales_forecasting_validation.csv")
    forecast_predictions = pd.concat(
        [frame.assign(Algorithm=name) for name, frame in forecast["predictions"].items()],
        ignore_index=True,
    )
    forecast_predictions.to_csv(RESULTS_DIR / "sales_forecast_holdout_predictions.csv", index=False)
    selected_holdout = forecast["predictions"][forecast["selected_algorithm"]].copy()
    selected_holdout["Residual"] = selected_holdout["Predicted"] - selected_holdout["Actual"]
    selected_holdout["AbsoluteError"] = selected_holdout["Residual"].abs()
    selected_holdout["Weekday"] = pd.to_datetime(selected_holdout["Date"]).dt.day_name()
    error_by_weekday = selected_holdout.groupby("Weekday", as_index=False).agg(
        Observations=("Residual", "size"),
        MeanError=("Residual", "mean"),
        MAE=("AbsoluteError", "mean"),
        RMSE=("Residual", lambda values: float((values.pow(2).mean()) ** 0.5)),
    )
    save_experiment_results(error_by_weekday, RESULTS_DIR / "sales_forecast_error_by_weekday.csv")
    polynomial_experiments = experiment_polynomial_degrees(daily_sales(data))
    save_experiment_results(polynomial_experiments, RESULTS_DIR / "sales_polynomial_degrees.csv")
    rolling_experiments = rolling_origin_evaluation(daily_sales(data))
    save_experiment_results(rolling_experiments, RESULTS_DIR / "sales_rolling_origin.csv")
    future_forecast = forecast_future(
        daily_sales(data),
        forecast["forecast_model"],
        forecast["forecast_scaler"],
        forecast["forecast_target_scaler"],
        days=14,
    )
    future_forecast.to_csv(RESULTS_DIR / "sales_future_forecast.csv", index=False)
    forecast["model"].save(SAVED_MODELS_DIR / "sales_ann.keras")
    import joblib

    joblib.dump(forecast["scaler"], SAVED_MODELS_DIR / "sales_scaler.joblib")
    joblib.dump(forecast["target_scaler"], SAVED_MODELS_DIR / "sales_target_scaler.joblib")
    if forecast["selected_algorithm"] != "Artificial Neural Network":
        joblib.dump(forecast["forecast_model"], SAVED_MODELS_DIR / "sales_selected_forecaster.joblib")
    metadata["experiments"]["sales_forecasting"] = {
        "split": forecast["splits"],
        "features": ["calendar", "lags 1/7/14", "prior 7-day rolling mean"],
        "polynomial_degree": 2,
        "polynomial_degree_experiments": [2, 3, 4],
        "rolling_origin": {"folds": 3, "test_window_days": 30, "models": ["Linear Regression", "Naive (previous day)"]},
        "error_analysis": "holdout residual summary by weekday for the validation-selected model",
        "selected_for_forecasting": forecast["selected_algorithm"],
        "future_horizon_days": len(future_forecast),
        "ann": {
            "hidden_layers": [32, 16],
            "activation": "relu",
            "optimizer": "Adam",
            **forecast["ann_training"],
            "early_stopping_patience": 8,
            "early_stopping_monitor": "validation_loss",
            "restore_best_weights_during_tuning": True,
        },
        "test_period": [
            str(forecast["predictions"]["Naive (previous day)"]["Date"].min().date()),
            str(forecast["predictions"]["Naive (previous day)"]["Date"].max().date()),
        ],
    }

    logger.info("Running customer segmentation comparison.")
    segmentation = compare_segments(data)
    save_experiment_results(segmentation["experiments"], RESULTS_DIR / "customer_segmentation.csv")
    segmentation["profiles"].to_csv(RESULTS_DIR / "customer_segment_profiles.csv", index=False)
    metadata["experiments"]["customer_segmentation"] = {
        "features": ["Recency", "Frequency", "Monetary"],
        "transform": "log1p followed by RobustScaler",
        "cluster_counts": [2, 3, 4, 5, 6],
        "selected": {name: {"clusters": row["Clusters"], "silhouette": row["Silhouette"]} for name, row in segmentation["selected"].items()},
    }

    logger.info("Running Apriori support-threshold comparison.")
    basket_experiments = experiment_support_thresholds(data)
    save_experiment_results(basket_experiments, RESULTS_DIR / "market_basket_thresholds.csv")
    basket = mine_associations(data, min_support=0.03, min_confidence=0.3)
    basket_rules = basket["rules"].copy()
    for column in ("antecedents", "consequents"):
        basket_rules[column] = basket_rules[column].map(lambda items: ", ".join(sorted(items)))
    save_experiment_results(basket_rules, RESULTS_DIR / "market_basket_rules.csv")
    metadata["experiments"]["market_basket"] = {
        "transactions": basket["transactions"],
        "default_configuration": basket["configuration"],
        "thresholds": [0.02, 0.03, 0.05],
    }

    logger.info("Running anomaly detector comparison.")
    anomaly = compare_anomaly_detectors(data, contamination=0.02, max_samples=50000)
    save_experiment_results(anomaly["metrics"], RESULTS_DIR / "anomaly_detection.csv")
    contamination_experiments = experiment_contamination_settings(
        data, contamination_values=(0.01, 0.02, 0.05), max_samples=50000
    )
    save_experiment_results(
        contamination_experiments, RESULTS_DIR / "anomaly_contamination_sensitivity.csv"
    )
    flagged = anomaly["records"].loc[
        anomaly["records"]["IsolationForestAnomaly"] | anomaly["records"]["LocalOutlierFactorAnomaly"]
    ]
    flagged.to_csv(RESULTS_DIR / "anomaly_flagged_records.csv", index=False)
    metadata["experiments"]["anomaly_detection"] = {
        **anomaly["configuration"],
        "sampled_rows": anomaly["sampled_rows"],
        "source_rows": anomaly["source_rows"],
        "flag_overlap_jaccard": anomaly["overlap_jaccard"],
        "contamination_sensitivity": [0.01, 0.02, 0.05],
        "interpretation": "screening flags are not confirmed fraud labels",
    }
    metadata["total_execution_seconds"] = time.perf_counter() - started
    (RESULTS_DIR / "experiment_metadata.json").write_text(json.dumps(metadata, indent=2, default=str), encoding="utf-8")
    logger.info("Saved experiment results to %s", RESULTS_DIR)


if __name__ == "__main__":
    main()
