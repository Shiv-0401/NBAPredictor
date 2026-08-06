"""
app.py

Flask web interface for NBAPredictor. Everything here reads from the
CSVs the offline pipeline (data_collector -> feature_engineer ->
clustering -> predictor -> explainer/visualizer) already produced —
no scraping, clustering, or model training happens on a request. SHAP
explanations and nearest-neighbor "comparable players" are the only
things computed live, since they're per-player and cheap once the
model/background data are loaded.

Routes:
    GET  /            Landing page with a player search bar.
    POST /predict      All-Star probability, archetype, SHAP explanation,
                       and comparable players for one searched player.
    GET  /leaderboard  Top 50 players by predicted All-Star probability
                       for the most recent season in the dataset.
    GET  /clusters     Every archetype, its key stats, and example players.
"""

import os
import sys

import numpy as np
import pandas as pd
from flask import Flask, render_template, request

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.clustering import CLUSTER_FEATURE_COLUMNS, load_cluster_pipeline
from src.config import CLEANED_DATA_DIR
from src.explainer import build_explainer, explain_player
from src.feature_engineer import FEATURE_COLUMNS
from src.predictor import load_best_model

app = Flask(__name__)

EXAMPLE_PLAYERS = [
    "LeBron James", "Stephen Curry", "Giannis Antetokounmpo", "Nikola Jokic",
    "Luka Doncic", "Jayson Tatum", "Shai Gilgeous-Alexander", "Anthony Edwards",
]
TOP_N_COMPARABLES = 5
LEADERBOARD_SIZE = 50


class PipelineNotReady(Exception):
    """Raised when a route needs pipeline output that hasn't been generated yet."""


# --- Cached pipeline artifacts ---------------------------------------------
# Loaded once, lazily, on first request rather than at import time, so
# `flask run` still starts even before the offline pipeline has been run —
# every route can then fail with one friendly, actionable error page
# instead of the whole app refusing to boot.

_cache = {}

REQUIRED_FILES = {
    "clusters": os.path.join(CLEANED_DATA_DIR, "player_clusters.csv"),
    "predictions": os.path.join(CLEANED_DATA_DIR, "all_star_predictions.csv"),
}


def _load_pipeline_data():
    if "clusters_df" in _cache:
        return _cache

    missing = [name for name, path in REQUIRED_FILES.items() if not os.path.exists(path)]
    if missing:
        raise PipelineNotReady(
            "Missing pipeline output: " + ", ".join(REQUIRED_FILES[m] for m in missing)
        )

    clusters_df = pd.read_csv(REQUIRED_FILES["clusters"])
    predictions_df = pd.read_csv(REQUIRED_FILES["predictions"])

    # One row per player = their most recent season on record, used for
    # search results and "comparable players" so results reflect current form.
    latest_per_player = (
        clusters_df.sort_values("SEASON_START_YEAR")
        .groupby("PLAYER_ID", as_index=False)
        .tail(1)
        .reset_index(drop=True)
    )

    cluster_pipeline = load_cluster_pipeline()
    model_bundle = load_best_model()
    shap_explainer, shap_feature_names = build_explainer(model_bundle, clusters_df)

    _cache.update({
        "clusters_df": clusters_df,
        "predictions_df": predictions_df,
        "latest_per_player": latest_per_player,
        "cluster_pipeline": cluster_pipeline,
        "model_bundle": model_bundle,
        "shap_explainer": shap_explainer,
        "shap_feature_names": shap_feature_names,
    })
    return _cache


@app.errorhandler(PipelineNotReady)
def _handle_pipeline_not_ready(exc):
    return render_template("pipeline_not_ready.html", detail=str(exc)), 503


# --- Player lookup -----------------------------------------------------------

def _find_player(name, latest_per_player):
    """
    Look up `name` in latest_per_player (case-insensitive). Returns
    (row_or_None, suggestion_names). Exact (case-insensitive) match wins
    outright; otherwise a substring match is returned only if it's
    unambiguous, else the ambiguous matches come back as suggestions.
    """
    name_key = name.strip().lower()
    if not name_key:
        return None, []

    exact = latest_per_player[latest_per_player["PLAYER_NAME"].str.lower() == name_key]
    if len(exact) == 1:
        return exact.iloc[0], []

    contains = latest_per_player[latest_per_player["PLAYER_NAME"].str.lower().str.contains(name_key, na=False)]
    if len(contains) == 1:
        return contains.iloc[0], []
    if len(contains) > 1:
        return None, sorted(contains["PLAYER_NAME"].tolist())[:10]

    return None, []


def _comparable_players(player_row, latest_per_player, cluster_pipeline):
    """
    Nearest neighbors to `player_row` in standardized archetype-feature
    space (the same scaler clustering.py trained on), excluding the
    player themself. Returns a DataFrame of the top TOP_N_COMPARABLES.
    """
    feature_cols = CLUSTER_FEATURE_COLUMNS
    X = latest_per_player[feature_cols].fillna(0.0)
    X_scaled = cluster_pipeline["scaler"].transform(X)

    target_scaled = cluster_pipeline["scaler"].transform(
        pd.DataFrame([player_row[feature_cols].fillna(0.0)])
    )[0]

    distances = np.linalg.norm(X_scaled - target_scaled, axis=1)
    comparison_df = latest_per_player.copy()
    comparison_df["_distance"] = distances
    comparison_df = comparison_df[comparison_df["PLAYER_ID"] != player_row["PLAYER_ID"]]

    return comparison_df.sort_values("_distance").head(TOP_N_COMPARABLES)


def _prediction_for(player_row, predictions_df):
    """Look up the precomputed prediction for this player's most recent season."""
    match = predictions_df[
        (predictions_df["PLAYER_ID"] == player_row["PLAYER_ID"])
        & (predictions_df["SEASON"] == player_row["SEASON"])
    ]
    if match.empty:
        return None
    return float(match.iloc[0]["predicted_probability"])


# --- Routes --------------------------------------------------------------

@app.route("/", methods=["GET"])
def index():
    return render_template("index.html", example_players=EXAMPLE_PLAYERS)


@app.route("/predict", methods=["POST"])
def predict():
    data = _load_pipeline_data()
    player_name = request.form.get("player", "").strip()

    if not player_name:
        return render_template("index.html", example_players=EXAMPLE_PLAYERS, error="Enter a player name to search.")

    player_row, suggestions = _find_player(player_name, data["latest_per_player"])

    if player_row is None and suggestions:
        return render_template(
            "index.html", example_players=EXAMPLE_PLAYERS,
            error=f'Multiple players match "{player_name}" — did you mean one of these?',
            suggestions=suggestions,
        )
    if player_row is None:
        return render_template(
            "index.html", example_players=EXAMPLE_PLAYERS,
            error=f'No player found matching "{player_name}".',
        )

    probability = _prediction_for(player_row, data["predictions_df"])
    feature_row = player_row[FEATURE_COLUMNS].to_dict()
    explanation = explain_player(
        feature_row, player_row["archetype"],
        bundle=data["model_bundle"],
        explainer_bundle=(data["shap_explainer"], data["shap_feature_names"]),
    )
    if probability is None:
        probability = explanation["probability"]

    max_abs_shap = max((abs(c["shap_value"]) for c in explanation["contributions"]), default=1.0) or 1.0
    contributions = [
        {
            **c,
            "display_feature": c["feature"].replace("archetype_", "Archetype: ").replace("_", " "),
            "width_pct": round(min(abs(c["shap_value"]) / max_abs_shap * 100, 100), 1),
        }
        for c in explanation["contributions"]
    ]

    comparables = _comparable_players(player_row, data["latest_per_player"], data["cluster_pipeline"])

    return render_template(
        "results.html",
        player=player_row.to_dict(),
        probability=probability,
        contributions=contributions,
        comparables=comparables.to_dict(orient="records"),
    )


@app.route("/leaderboard", methods=["GET"])
def leaderboard():
    data = _load_pipeline_data()
    predictions_df = data["predictions_df"]

    latest_season = predictions_df["SEASON"].max()
    season_df = predictions_df[predictions_df["SEASON"] == latest_season]
    top_players = season_df.sort_values("predicted_probability", ascending=False).head(LEADERBOARD_SIZE)

    return render_template(
        "leaderboard.html",
        season=latest_season,
        players=top_players.to_dict(orient="records"),
    )


@app.route("/clusters", methods=["GET"])
def clusters():
    data = _load_pipeline_data()
    clusters_df = data["clusters_df"]
    predictions_df = data["predictions_df"]

    stat_cols = ["PTS", "REB", "AST", "STL", "BLK", "TS_PCT", "USG_PCT"]
    archetypes = []
    for archetype, group in clusters_df.groupby("archetype"):
        merged = group.merge(
            predictions_df[["PLAYER_ID", "SEASON", "predicted_probability"]],
            on=["PLAYER_ID", "SEASON"], how="left",
        )
        examples = (
            merged.sort_values("predicted_probability", ascending=False)
            .drop_duplicates(subset=["PLAYER_ID"])
            .head(6)["PLAYER_NAME"].tolist()
        )
        archetypes.append({
            "name": archetype,
            "player_season_count": len(group),
            "avg_stats": group[stat_cols].mean().round(2).to_dict(),
            "example_players": examples,
        })

    archetypes.sort(key=lambda a: a["avg_stats"]["PTS"], reverse=True)
    return render_template("clusters.html", archetypes=archetypes)


if __name__ == "__main__":
    app.run(debug=True, port=5002)
