from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import adjusted_rand_score, davies_bouldin_score, silhouette_score
from sklearn.preprocessing import RobustScaler

from preprocessing.feature_engineering import customer_rfm


def compare_segments(
    data: pd.DataFrame,
    *,
    cluster_range=range(2, 7),
    random_state: int = 42,
    max_customers: int = 5000,
) -> dict:
    rfm = customer_rfm(data)
    if len(rfm) < 3:
        raise ValueError("At least three identifiable customers are required for segmentation.")
    if max_customers < 3:
        raise ValueError("At least three customers are required for segmentation.")
    if len(rfm) > max_customers:
        rfm = rfm.sample(n=max_customers, random_state=random_state).sort_values("CustomerID").reset_index(drop=True)
    transformed = np.log1p(rfm[["Recency", "Frequency", "Monetary"]].clip(lower=0))
    scaler = RobustScaler()
    scaled = scaler.fit_transform(transformed)
    upper = min(max(cluster_range), len(rfm) - 1)
    lower = max(2, min(cluster_range))
    experiments = []
    selected = {}
    for k in range(lower, upper + 1):
        for algorithm in ("K-Means", "Agglomerative"):
            started = time.perf_counter()
            if algorithm == "K-Means":
                model = KMeans(n_clusters=k, n_init=10, random_state=random_state)
            else:
                model = AgglomerativeClustering(n_clusters=k, linkage="ward")
            labels = model.fit_predict(scaled)
            if len(np.unique(labels)) < 2:
                continue
            silhouette = float(silhouette_score(scaled, labels, sample_size=min(5000, len(rfm)), random_state=random_state))
            dbi = float(davies_bouldin_score(scaled, labels))
            row = {
                "Algorithm": algorithm,
                "Clusters": k,
                "Silhouette": silhouette,
                "Davies-Bouldin": dbi,
                "Inertia": float(model.inertia_) if algorithm == "K-Means" else np.nan,
                "ExecutionSeconds": time.perf_counter() - started,
            }
            experiments.append(row)
            if algorithm not in selected or silhouette > selected[algorithm]["Silhouette"]:
                selected[algorithm] = row
    sample_size = min(len(rfm), max(upper + 1, int(len(rfm) * 0.8)))
    for k in range(lower, upper + 1):
        rng = np.random.default_rng(random_state + k)
        first_sample = rng.choice(len(rfm), size=sample_size, replace=False)
        second_sample = rng.choice(len(rfm), size=sample_size, replace=False)
        common, first_positions, second_positions = np.intersect1d(
            first_sample, second_sample, return_indices=True
        )
        for algorithm in ("K-Means", "Agglomerative"):
            if algorithm == "K-Means":
                first_model = KMeans(n_clusters=k, n_init=10, random_state=random_state)
                second_model = KMeans(n_clusters=k, n_init=10, random_state=random_state + 1)
            else:
                first_model = AgglomerativeClustering(n_clusters=k, linkage="ward")
                second_model = AgglomerativeClustering(n_clusters=k, linkage="ward")
            first_labels = first_model.fit_predict(scaled[first_sample])[first_positions]
            second_labels = second_model.fit_predict(scaled[second_sample])[second_positions]
            for row in experiments:
                if row["Algorithm"] == algorithm and row["Clusters"] == k:
                    row["StabilityARI"] = float(adjusted_rand_score(first_labels, second_labels))
    if not selected:
        raise ValueError("Unable to form valid customer clusters for this dataset.")
    assignments = rfm.copy()
    profiles = []
    for algorithm, best in selected.items():
        k = best["Clusters"]
        model = KMeans(n_clusters=k, n_init=10, random_state=random_state) if algorithm == "K-Means" else AgglomerativeClustering(n_clusters=k, linkage="ward")
        labels = model.fit_predict(scaled)
        assignments[f"{algorithm}Cluster"] = labels
        profile = assignments.groupby(f"{algorithm}Cluster")[["Recency", "Frequency", "Monetary"]].median().reset_index()
        profile.insert(0, "Algorithm", algorithm)
        profiles.append(profile)
    return {
        "rfm": rfm,
        "experiments": pd.DataFrame(experiments),
        "selected": selected,
        "assignments": assignments,
        "profiles": pd.concat(profiles, ignore_index=True),
        "scaler": scaler,
    }