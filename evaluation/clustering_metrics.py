from __future__ import annotations

from sklearn.metrics import davies_bouldin_score, silhouette_score


def clustering_metrics(features, labels) -> dict[str, float]:
    unique = set(labels)
    if len(unique) < 2 or len(unique) >= len(labels):
        return {"Silhouette": float("nan"), "Davies-Bouldin": float("nan")}
    return {
        "Silhouette": float(silhouette_score(features, labels)),
        "Davies-Bouldin": float(davies_bouldin_score(features, labels)),
    }