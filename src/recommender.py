"""
recommender.py

"Find similar players" recommendation engine: cosine similarity over
every player-season's engineered stat profile (points, rebounds,
assists, true shooting %, usage %, the approximated advanced metrics,
plus their K-Means archetype as a one-hot "cluster label") — the same
feature set predictor.py trains on, minus GP (health/role, not shooting
profile) and plus the archetype dummies build_design_matrix() also adds.

Unlike app.py's existing _comparable_players() (nearest-neighbor by
Euclidean distance against an unscaled live CSV read, computed fresh
per request), this precomputes and saves the standardized similarity
feature matrix once, offline — so /recommend never re-reads
player_clusters.csv or refits a scaler on the request path. Turning
that into one player's top-10 is then a single cosine-similarity call
of their row against the whole precomputed matrix.

Output: data/cleaned/similarity_matrix.pkl —
  {"X_scaled": float32 [n_players, n_features] standardized feature
              matrix, row-aligned with `meta`,
   "meta": DataFrame of identity/display columns (meta.iloc[i]
           describes X_scaled[i]),
   "feature_columns": the numeric + archetype-dummy columns used}
"""

import os

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler

from src.config import CLEANED_DATA_DIR

# Numeric inputs to similarity — box score production plus the
# efficiency/advanced metrics. GP is deliberately excluded (durability,
# not playing style) the same way clustering.py excludes it.
SIMILARITY_NUMERIC_COLUMNS = [
    "PTS", "REB", "AST", "TS_PCT", "USG_PCT",
    "PER_APPROX", "WS_APPROX", "BPM_APPROX", "VORP_APPROX",
]

META_COLUMNS = [
    "PLAYER_ID", "PLAYER_NAME", "TEAM_ABBREVIATION", "POSITION",
    "SEASON", "SEASON_START_YEAR", "archetype", "all_star",
]

SIMILARITY_MATRIX_PATH = os.path.join(CLEANED_DATA_DIR, "similarity_matrix.pkl")


def _load_clusters_df():
    path = os.path.join(CLEANED_DATA_DIR, "player_clusters.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found — run `python -m src.clustering` first.")
    return pd.read_csv(path)


def build_similarity_features(df):
    """
    Standardized numeric stats + one-hot "cluster label" (archetype)
    dummies, all scaled together (matching predictor.py's
    build_design_matrix(), which is what its Logistic Regression pipeline
    scales too) so no single feature's raw units dominate the cosine
    angle. Returns (X_scaled ndarray, feature_columns list).
    """
    numeric = df[SIMILARITY_NUMERIC_COLUMNS].fillna(0.0)
    archetype_dummies = pd.get_dummies(df["archetype"], prefix="archetype", dtype=int)

    X = pd.concat([numeric.reset_index(drop=True), archetype_dummies.reset_index(drop=True)], axis=1)
    feature_columns = list(X.columns)

    X_scaled = StandardScaler().fit_transform(X)
    return X_scaled, feature_columns


def build_similarity_matrix(df=None):
    """
    Full offline pipeline: load labeled player-seasons, build the
    similarity feature matrix, compute pairwise cosine similarity for
    every player-season against every other, and save it.

    The saved artifact holds the standardized feature matrix (n_players
    x n_features, a few hundred KB) rather than the full n x n pairwise
    similarity matrix (n≈5,400 -> ~115MB at float32) — recomputing one
    row of cosine similarity against an already-standardized matrix at
    request time is a single fast matrix-vector product (see
    recommend_similar_players()), so nothing expensive happens on the
    request path either way; this version just skips persisting a
    matrix 200x bigger than the one line of math it takes to reproduce
    a single row of it. Returns the saved bundle dict.
    """
    df = df if df is not None else _load_clusters_df()
    df = df.reset_index(drop=True)

    X_scaled, feature_columns = build_similarity_features(df)
    meta = df[[c for c in META_COLUMNS if c in df.columns]].reset_index(drop=True)

    bundle = {"X_scaled": X_scaled.astype(np.float32), "meta": meta, "feature_columns": feature_columns}
    os.makedirs(CLEANED_DATA_DIR, exist_ok=True)
    joblib.dump(bundle, SIMILARITY_MATRIX_PATH)
    print(
        f"[recommender] saved {X_scaled.shape[0]}-player-season similarity feature matrix "
        f"-> {SIMILARITY_MATRIX_PATH}"
    )
    return bundle


def load_similarity_matrix():
    """Load the saved {"X_scaled", "meta", "feature_columns"} bundle."""
    if not os.path.exists(SIMILARITY_MATRIX_PATH):
        raise FileNotFoundError(
            f"{SIMILARITY_MATRIX_PATH} not found — run `python -m src.recommender` first."
        )
    return joblib.load(SIMILARITY_MATRIX_PATH)


def _position_set(position_str):
    """"PG, SG" -> {"PG", "SG"}; blank/NaN -> empty set."""
    if not position_str or pd.isna(position_str):
        return set()
    return {p.strip() for p in str(position_str).split(",") if p.strip()}


def recommend_similar_players(
    player_id, season, bundle, predictions_df=None, top_n=10,
    era="all", same_position_only=False,
):
    """
    Top `top_n` most similar player-seasons to (player_id, season) by
    precomputed cosine similarity, excluding every season of the player
    themself (so the list is genuinely *other* players).

    era: "all" | "pre2020" | "modern" (2020-present, i.e.
         SEASON_START_YEAR >= 2020).
    same_position_only: if True, keep only candidates whose POSITION
         shares at least one position token with the query player's
         (e.g. "PG, SG" matches "SG, SF" on "SG"). Silently falls back
         to no position filter if that would leave zero candidates.

    Returns a list of dicts (most similar first), each with
    PLAYER_NAME, TEAM_ABBREVIATION, POSITION, SEASON, archetype,
    similarity_pct, and all_star_probability (0-100, or None if no
    precomputed prediction exists for that player-season).
    """
    meta = bundle["meta"]
    X_scaled = bundle["X_scaled"]

    query_matches = meta.index[(meta["PLAYER_ID"] == player_id) & (meta["SEASON"] == season)]
    if len(query_matches) == 0:
        return []
    query_idx = int(query_matches[0])

    # One row of cosine similarity against the precomputed, already-
    # standardized feature matrix — a single fast matrix-vector product,
    # not a refit or a full pairwise recompute.
    scores = cosine_similarity(X_scaled[query_idx : query_idx + 1], X_scaled)[0]
    candidates = meta.copy()
    candidates["similarity"] = scores
    candidates = candidates[candidates["PLAYER_ID"] != player_id]  # exclude every season of the searched player

    if era == "pre2020":
        candidates = candidates[candidates["SEASON_START_YEAR"] < 2020]
    elif era == "modern":
        candidates = candidates[candidates["SEASON_START_YEAR"] >= 2020]

    if same_position_only:
        query_positions = _position_set(meta.loc[query_idx, "POSITION"])
        if query_positions:
            filtered = candidates[
                candidates["POSITION"].apply(lambda p: bool(_position_set(p) & query_positions))
            ]
            if not filtered.empty:
                candidates = filtered

    top = candidates.sort_values("similarity", ascending=False).head(top_n)

    if predictions_df is not None:
        top = top.merge(
            predictions_df[["PLAYER_ID", "SEASON", "predicted_probability"]],
            on=["PLAYER_ID", "SEASON"], how="left",
        )

    results = []
    for _, row in top.iterrows():
        prob = row.get("predicted_probability")
        results.append({
            "player_id": row["PLAYER_ID"],
            "name": row["PLAYER_NAME"],
            "team": row["TEAM_ABBREVIATION"],
            "position": row["POSITION"],
            "season": row["SEASON"],
            "archetype": row["archetype"],
            "similarity_pct": round(float(row["similarity"]) * 100, 1),
            "all_star_probability": None if pd.isna(prob) else round(float(prob) * 100, 1),
        })
    return results


if __name__ == "__main__":
    build_similarity_matrix()
