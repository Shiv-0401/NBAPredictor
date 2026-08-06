"""
clustering.py

Segments player-seasons into archetypes using K-Means on the engineered
feature matrix (feature_engineer.py's output). Cluster count is chosen
data-driven (elbow method + silhouette score, not hardcoded), and
clusters are then mapped to human-readable archetype names by ranking
their centroids on overall impact, defensive contribution, minutes/role,
and stat "peakiness" — not by cluster index, which is arbitrary and can
flip between runs.

Outputs:
  data/cleaned/player_clusters.csv   — PLAYER_ID, SEASON, cluster_id,
                                        archetype, + source features
  models/kmeans_pipeline.joblib      — {"scaler", "kmeans", "feature_columns"}
  app/static/img/cluster_elbow.png   — inertia + silhouette vs. K
"""

import os

import joblib
import matplotlib
matplotlib.use("Agg")  # headless rendering — this runs outside a GUI/Flask request
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from src.config import CLEANED_DATA_DIR, MODELS_DIR, STATIC_IMG_DIR
from src.feature_engineer import FEATURE_COLUMNS

CLUSTER_FEATURE_COLUMNS = [c for c in FEATURE_COLUMNS if c != "GP"]  # GP is role/health, not archetype
K_SEARCH_RANGE = range(2, 9)  # 2..8 clusters considered

# Priority-ordered archetype names, best-impact first. If K < 5 only the
# first K are used; if K > 5, extras are labeled "Depth Players N".
ARCHETYPE_PRIORITY = [
    "Star Players",
    "Elite Two-Way Players",
    "Role Players",
    "Specialists",
    "Bench Players",
]


def _load_feature_matrix():
    path = os.path.join(CLEANED_DATA_DIR, "player_features.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path} not found — run `python -m src.feature_engineer` first."
        )
    return pd.read_csv(path)


def find_optimal_k(X_scaled, k_range=K_SEARCH_RANGE):
    """
    Fit K-Means for every K in `k_range`, recording inertia (for the
    elbow method) and silhouette score. Returns
    (optimal_k, inertias_dict, silhouette_dict). Optimal K is the one
    maximizing silhouette score — a more decisive rule than eyeballing
    the elbow, though the elbow curve is still saved for visual sanity
    checking.
    """
    inertias, silhouettes = {}, {}
    for k in k_range:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = kmeans.fit_predict(X_scaled)
        inertias[k] = kmeans.inertia_
        silhouettes[k] = silhouette_score(X_scaled, labels)

    optimal_k = max(silhouettes, key=silhouettes.get)
    return optimal_k, inertias, silhouettes


def _plot_elbow_and_silhouette(inertias, silhouettes, chosen_k):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    fig.patch.set_facecolor("#0f1117")
    for ax in (ax1, ax2):
        ax.set_facecolor("#0f1117")
        ax.tick_params(colors="#c8c9d4")
        for spine in ax.spines.values():
            spine.set_color("#3a3b4a")
        ax.title.set_color("#f4f4f8")
        ax.xaxis.label.set_color("#c8c9d4")
        ax.yaxis.label.set_color("#c8c9d4")

    ks = sorted(inertias)
    ax1.plot(ks, [inertias[k] for k in ks], marker="o", color="#ff8a3d")
    ax1.axvline(chosen_k, color="#3ddc84", linestyle="--", linewidth=1, label=f"chosen K={chosen_k}")
    ax1.set_title("Elbow Method (Inertia vs. K)")
    ax1.set_xlabel("K")
    ax1.set_ylabel("Inertia")
    ax1.legend(facecolor="#1a1c26", edgecolor="#3a3b4a", labelcolor="#f4f4f8")

    ax2.plot(ks, [silhouettes[k] for k in ks], marker="o", color="#5b8def")
    ax2.axvline(chosen_k, color="#3ddc84", linestyle="--", linewidth=1, label=f"chosen K={chosen_k}")
    ax2.set_title("Silhouette Score vs. K")
    ax2.set_xlabel("K")
    ax2.set_ylabel("Silhouette Score")
    ax2.legend(facecolor="#1a1c26", edgecolor="#3a3b4a", labelcolor="#f4f4f8")

    fig.tight_layout()
    out_path = os.path.join(STATIC_IMG_DIR, "cluster_elbow.png")
    fig.savefig(out_path, dpi=140, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"[clustering] saved elbow/silhouette plot -> {out_path}")


def _archetype_names_for_centroids(centroids_df):
    """
    Rank cluster centroids (already in standardized/z-score space) onto
    archetype names using simple, explainable heuristics rather than
    arbitrary cluster-index order:

      impact       : overall production/efficiency composite
      defense      : steals + blocks
      peakiness    : how much one stat dominates relative to the rest
                     (max z-score minus mean z-score) — specialists are
                     defined by a narrow, spiky skill set
      GP is excluded from clustering itself but MIN/GP-style "role"
      isn't in this z-scored centroid frame either — bench players are
      identified as simply the lowest-impact cluster among what's left.

    Returns {cluster_id: archetype_name}.
    """
    impact = centroids_df[["PER_APPROX", "BPM_APPROX", "WS_APPROX", "VORP_APPROX", "PTS"]].mean(axis=1)
    defense = centroids_df[["STL", "BLK"]].mean(axis=1)
    peakiness = centroids_df.max(axis=1) - centroids_df.mean(axis=1)

    remaining = set(centroids_df.index)
    assignment = {}
    names = list(ARCHETYPE_PRIORITY)

    def _take(name, series, ascending=False):
        if name not in names or not remaining:
            return
        names.remove(name)
        candidate = series.loc[list(remaining)].sort_values(ascending=ascending).index[0]
        assignment[candidate] = name
        remaining.discard(candidate)

    _take("Star Players", impact, ascending=False)
    _take("Elite Two-Way Players", defense, ascending=False)
    _take("Bench Players", impact, ascending=True)
    _take("Specialists", peakiness, ascending=False)
    # Whatever's left (should just be one cluster in the K=5 case) is "Role Players".
    for cluster_id in remaining:
        assignment[cluster_id] = "Role Players" if "Role Players" not in assignment.values() else f"Depth Players {cluster_id}"

    # Any clusters beyond the 5 named archetypes (K > 5): label generically,
    # ranked by impact so the naming stays at least ordinally meaningful.
    return assignment


def run_clustering(feature_df=None):
    """
    Full clustering pipeline: scale features, pick K via silhouette
    score, fit final K-Means, name clusters, and save labels + model +
    diagnostic plot. Returns the labeled DataFrame.
    """
    feature_df = feature_df if feature_df is not None else _load_feature_matrix()

    X = feature_df[CLUSTER_FEATURE_COLUMNS].fillna(0.0)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    optimal_k, inertias, silhouettes = find_optimal_k(X_scaled)
    print(f"[clustering] optimal K = {optimal_k} (silhouette={silhouettes[optimal_k]:.3f})")
    _plot_elbow_and_silhouette(inertias, silhouettes, optimal_k)

    kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
    cluster_ids = kmeans.fit_predict(X_scaled)

    centroids_df = pd.DataFrame(kmeans.cluster_centers_, columns=CLUSTER_FEATURE_COLUMNS)
    archetype_map = _archetype_names_for_centroids(centroids_df)

    labeled_df = feature_df.copy()
    labeled_df["cluster_id"] = cluster_ids
    labeled_df["archetype"] = labeled_df["cluster_id"].map(archetype_map)

    out_path = os.path.join(CLEANED_DATA_DIR, "player_clusters.csv")
    labeled_df.to_csv(out_path, index=False)
    print(f"[clustering] saved {len(labeled_df)} labeled player-seasons -> {out_path}")

    model_path = os.path.join(MODELS_DIR, "kmeans_pipeline.joblib")
    joblib.dump(
        {
            "scaler": scaler,
            "kmeans": kmeans,
            "feature_columns": CLUSTER_FEATURE_COLUMNS,
            "archetype_map": archetype_map,
        },
        model_path,
    )
    print(f"[clustering] saved K-Means pipeline -> {model_path}")

    return labeled_df


def load_cluster_pipeline():
    """Load the saved {"scaler", "kmeans", "feature_columns", "archetype_map"} bundle."""
    model_path = os.path.join(MODELS_DIR, "kmeans_pipeline.joblib")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"{model_path} not found — run `python -m src.clustering` first.")
    return joblib.load(model_path)


def assign_archetype(feature_row, pipeline=None):
    """
    Assign a single player-season (dict or 1-row DataFrame of
    CLUSTER_FEATURE_COLUMNS) to its nearest cluster/archetype using a
    saved pipeline. Used by the Flask app for on-demand predictions.
    """
    pipeline = pipeline or load_cluster_pipeline()
    row_df = pd.DataFrame([feature_row]) if isinstance(feature_row, dict) else feature_row
    X = row_df[pipeline["feature_columns"]].fillna(0.0)
    X_scaled = pipeline["scaler"].transform(X)
    cluster_id = int(pipeline["kmeans"].predict(X_scaled)[0])
    return cluster_id, pipeline["archetype_map"].get(cluster_id, f"Cluster {cluster_id}")


if __name__ == "__main__":
    run_clustering()
