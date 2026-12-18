from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import RobustScaler

from preprocessing.feature_engineering import transaction_features

FEATURE_COLUMNS = ["QuantityLog", "UnitPriceLog", "RevenueLog", "Hour", "DayOfWeek", "IsCancellation"]


def compare_anomaly_detectors(
    data: pd.DataFrame,
    *,
    contamination: float = 0.02,
    max_samples: int = 50000,
    random_state: int = 42,
) -> dict:
    if not 0 < contamination <= 0.5:
        raise ValueError("Contamination must be greater than 0 and at most 0.5.")
    if max_samples < 3:
        raise ValueError("At least three rows are required.")
    frame = transaction_features(data)
    source_rows = len(frame)
    if source_rows > max_samples:
        frame = frame.sample(n=max_samples, random_state=random_state).sort_index()
    if len(frame) < 3:
        raise ValueError("At least three transactions are required for anomaly detection.")
    features = frame[FEATURE_COLUMNS].replace([np.inf, -np.inf], np.nan).fillna(0)
    scaled = RobustScaler().fit_transform(features)
    neighbors = min(20, len(frame) - 1)
    models = {
        "Isolation Forest": IsolationForest(
            n_estimators=200, contamination=contamination, random_state=random_state, n_jobs=-1
        ),
        "Local Outlier Factor": LocalOutlierFactor(
            n_neighbors=max(1, neighbors), contamination=contamination, n_jobs=-1
        ),
    }
    results = []
    scored = frame.copy()
    label_columns = {}
    for name, model in models.items():
        started = time.perf_counter()
        if name == "Local Outlier Factor":
            unique_scaled, inverse = np.unique(scaled, axis=0, return_inverse=True)
            if len(unique_scaled) == 1:
                labels = np.ones(len(scaled), dtype=int)
                scores = np.zeros(len(scaled), dtype=float)
            else:
                unique_neighbors = min(model.n_neighbors, len(unique_scaled) - 1)
                model.set_params(n_neighbors=unique_neighbors)
                unique_labels = model.fit_predict(unique_scaled)
                unique_scores = -model.negative_outlier_factor_
                labels = unique_labels[inverse]
                scores = unique_scores[inverse]
        else:
            labels = model.fit_predict(scaled)
        if name == "Isolation Forest":
            scores = -model.decision_function(scaled)
        column = "IsolationForest" if name == "Isolation Forest" else "LocalOutlierFactor"
        scored[f"{column}Anomaly"] = labels == -1
        scored[f"{column}Score"] = scores
        label_columns[name] = labels == -1
        results.append(
            {
                "Algorithm": name,
                "Flagged": int(np.sum(labels == -1)),
                "FlaggedRate": float(np.mean(labels == -1)),
                "ExecutionSeconds": time.perf_counter() - started,
            }
        )
    overlap = float(np.mean(label_columns["Isolation Forest"] & label_columns["Local Outlier Factor"]))
    union = float(np.mean(label_columns["Isolation Forest"] | label_columns["Local Outlier Factor"]))
    stability = float(overlap / union) if union else 1.0
    return {
        "metrics": pd.DataFrame(results),
        "records": scored,
        "overlap_jaccard": stability,
        "sampled_rows": len(frame),
        "source_rows": source_rows,
        "features": FEATURE_COLUMNS,
        "configuration": {"contamination": contamination, "max_samples": max_samples},
    }


def experiment_contamination_settings(
    data: pd.DataFrame,
    contamination_values=(0.01, 0.02, 0.05),
    *,
    max_samples: int = 50000,
    random_state: int = 42,
) -> pd.DataFrame:
    values = tuple(float(value) for value in contamination_values)
    if not values or any(not 0 < value <= 0.5 for value in values):
        raise ValueError("Contamination settings must be non-empty values in (0, 0.5].")
    runs = {
        value: compare_anomaly_detectors(
            data,
            contamination=value,
            max_samples=max_samples,
            random_state=random_state,
        )
        for value in values
    }
    reference = min(values, key=lambda value: abs(value - 0.02))
    rows = []
    for contamination, result in runs.items():
        records = result["records"]
        for algorithm, column in (
            ("Isolation Forest", "IsolationForestAnomaly"),
            ("Local Outlier Factor", "LocalOutlierFactorAnomaly"),
        ):
            reference_flags = runs[reference]["records"][column].to_numpy(dtype=bool)
            current_flags = records[column].to_numpy(dtype=bool)
            intersection = int(np.sum(reference_flags & current_flags))
            union = int(np.sum(reference_flags | current_flags))
            rows.append(
                {
                    "Contamination": contamination,
                    "Algorithm": algorithm,
                    "Flagged": int(current_flags.sum()),
                    "FlaggedRate": float(current_flags.mean()),
                    "JaccardVsReference": float(intersection / union) if union else 1.0,
                    "CrossModelJaccard": result["overlap_jaccard"],
                    "ReferenceContamination": reference,
                }
            )
    return pd.DataFrame(rows)