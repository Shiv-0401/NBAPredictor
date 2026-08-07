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
                       and comparable players (across all seasons) for
                       one searched player.
    GET  /search       Autocomplete: JSON list of player names matching
                       ?q=, used by the landing/results/compare search bars.
    GET  /leaderboard  Top 50 players by predicted All-Star probability
                       for a selected season (defaults to the most recent).
    GET  /clusters     Every archetype, its key stats, and example players.
    GET  /compare      Two players side by side: stats, probability,
                       archetype, and SHAP explanation for each.
    GET  /random-star-player  JSON payload for one random Star Players
                       archetype player-season, used by the landing
                       page's "Guess Who?" panel.
    GET  /recommend    Cosine-similarity "find similar players": the
                       searched player's stats plus their top 10 most
                       similar player-seasons, filterable by era and
                       position.
"""

import json
import os
import random
import sys

import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.clustering import CLUSTER_FEATURE_COLUMNS, load_cluster_pipeline
from src.config import CLEANED_DATA_DIR, all_season_labels
from src.explainer import build_explainer, explain_player
from src.feature_engineer import FEATURE_COLUMNS
from src.predictor import load_best_model
from src.recommender import load_similarity_matrix, recommend_similar_players

app = Flask(__name__)


def format_team_name(raw):
    """
    Team names are stored underscore-joined the way
    basketball_reference_web_scraper's Team enum names them (e.g.
    "SACRAMENTO_KINGS", or "TOT" for a player's combined stat line
    across teams after a mid-season trade). Render them the way a user
    expects: "Sacramento Kings" / "Multiple Teams".
    """
    if not raw:
        return raw
    if raw == "TOT":
        return "Multiple Teams"
    return raw.replace("_", " ").title()


app.jinja_env.filters["team_name"] = format_team_name

EXAMPLE_PLAYERS = [
    "LeBron James", "Stephen Curry", "Giannis Antetokounmpo", "Nikola Jokic",
    "Luka Doncic", "Jayson Tatum", "Shai Gilgeous-Alexander", "Anthony Edwards",
]
TOP_N_COMPARABLES = 5
TOP_N_RECOMMENDATIONS = 10
LEADERBOARD_SIZE = 50
SEARCH_RESULTS_LIMIT = 25
GUESS_WHO_ARCHETYPE = "Star Players"  # highest-composite archetype, see clustering.py

# Trivia unrelated to on-court stats, for the landing page's "Did You
# Know?" panel — deliberately hardcoded rather than data-derived, since
# none of this is in (or derivable from) the stats pipeline. Only
# well-documented, verifiable facts.
FUN_FACTS = [
    "Shaquille O'Neal earned a Doctor of Education degree from Barry University in 2012.",
    "Kareem Abdul-Jabbar played co-pilot Roger Murdock in the 1980 movie Airplane!",
    "Manu Ginóbili once caught a bat that flew onto the court with his bare hand during a live game.",
    "Muggsy Bogues (5'3\") and Manute Bol (7'7\") were NBA teammates — the shortest and tallest players in league history shared a locker room.",
    "Dennis Rodman showed up to a signing in a wedding dress to promote his autobiography \"Bad As I Wanna Be.\"",
    "Kobe Bryant grew up partly in Italy and spoke fluent Italian.",
    "Yao Ming needed custom-made beds, cars, and furniture built to fit his 7'6\" frame.",
    "Klay Thompson's father, Mychal Thompson, won two NBA titles with the Lakers in the 1980s — years before Klay was born.",
    "Giannis Antetokounmpo sold sunglasses, watches, and bags on the streets of Athens as a kid to help support his family.",
    "Steph Curry was so lightly recruited out of high school that he walked on at Davidson College instead of getting major-program offers.",
]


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
    "similarity": os.path.join(CLEANED_DATA_DIR, "similarity_matrix.pkl"),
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
    # search-by-name lookup so results reflect current form. Comparable
    # players are instead drawn from all of clusters_df — see
    # _comparable_players().
    latest_per_player = (
        clusters_df.sort_values("SEASON_START_YEAR")
        .groupby("PLAYER_ID", as_index=False)
        .tail(1)
        .reset_index(drop=True)
    )

    all_player_names = sorted(clusters_df["PLAYER_NAME"].unique().tolist())

    cluster_pipeline = load_cluster_pipeline()
    model_bundle = load_best_model()
    shap_explainer, shap_feature_names = build_explainer(model_bundle, clusters_df)
    similarity_bundle = load_similarity_matrix()

    _cache.update({
        "clusters_df": clusters_df,
        "predictions_df": predictions_df,
        "latest_per_player": latest_per_player,
        "all_player_names": all_player_names,
        "cluster_pipeline": cluster_pipeline,
        "model_bundle": model_bundle,
        "similarity_bundle": similarity_bundle,
        "shap_explainer": shap_explainer,
        "shap_feature_names": shap_feature_names,
    })
    return _cache


def _random_star_player_payload(data, exclude_names=None):
    """
    One random player-season from the highest-composite archetype
    (GUESS_WHO_ARCHETYPE), with its stats/position/team and predicted
    probability — backs the landing page's "Guess Who?" game.

    `exclude_names` (case-insensitive player names already used this
    session) are filtered out first so the game doesn't repeat a
    player; if that would empty the pool (every Star Players-archetype
    player has been used), the exclusion is dropped rather than erroring.
    """
    star_df = data["clusters_df"][data["clusters_df"]["archetype"] == GUESS_WHO_ARCHETYPE]
    if exclude_names:
        exclude_set = {n.strip().lower() for n in exclude_names if n.strip()}
        remaining = star_df[~star_df["PLAYER_NAME"].str.lower().isin(exclude_set)]
        if not remaining.empty:
            star_df = remaining

    row = star_df.sample(n=1).iloc[0]
    probability = _prediction_for(row, data["predictions_df"])
    if probability is None:
        probability = 0.0

    return {
        "name": row["PLAYER_NAME"],
        "season": row["SEASON"],
        "team": format_team_name(row["TEAM_ABBREVIATION"]),
        "position": row.get("POSITION") or "Unknown",
        "pts": round(float(row["PTS"]), 1),
        "reb": round(float(row["REB"]), 1),
        "ast": round(float(row["AST"]), 1),
        "probability": round(probability * 100, 1),
        "all_star": bool(row["all_star"]),
    }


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


def _comparable_players(player_row, clusters_df, cluster_pipeline):
    """
    Nearest neighbors to `player_row` in standardized archetype-feature
    space (the same scaler clustering.py trained on), searched across
    every player-season in the dataset (not just each player's most
    recent season) so historical comparisons surface too — e.g. a
    current player's stat line landing near a past season of a
    different player. Excludes every season of the searched player
    themself. Returns a DataFrame of the top TOP_N_COMPARABLES, each
    with its own SEASON so the UI can show e.g. "LeBron James 2018-19".
    """
    feature_cols = CLUSTER_FEATURE_COLUMNS
    X = clusters_df[feature_cols].fillna(0.0)
    X_scaled = cluster_pipeline["scaler"].transform(X)

    target_scaled = cluster_pipeline["scaler"].transform(
        pd.DataFrame([player_row[feature_cols]]).astype(float).fillna(0.0)
    )[0]

    distances = np.linalg.norm(X_scaled - target_scaled, axis=1)
    comparison_df = clusters_df.copy()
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


def _build_player_context(player_row, data):
    """
    Full prediction context for one player-season: probability,
    archetype, SHAP contributions (with display-ready bar widths), and
    comparable players. Shared by /predict and /compare so both routes
    render the exact same analysis per player.
    """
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

    comparables = _comparable_players(player_row, data["clusters_df"], data["cluster_pipeline"])

    return {
        "player": player_row.to_dict(),
        "probability": probability,
        "contributions": contributions,
        "comparables": comparables.to_dict(orient="records"),
    }


def _interesting_findings(data):
    """
    Three data-driven highlights for the landing page's "Interesting
    Findings" section, each a specific player-season a user can click
    straight into a full prediction breakdown for:

      most_likely_all_star — highest predicted probability this
                              (most recent) season.
      biggest_snub          — highest predicted probability across every
                              season among players who were NOT actually
                              selected (all_star == 0) — the model's
                              strongest disagreement with the voters.
      biggest_surprise       — lowest predicted probability across every
                              season among players who WERE actually
                              selected (all_star == 1) — the pick the
                              model would have least expected.

    Returns None for any finding that can't be computed (e.g. an
    unlabeled dataset), so the template can skip that card rather than
    error.
    """
    predictions_df = data["predictions_df"]

    def _row_to_finding(row):
        return {
            "PLAYER_NAME": row["PLAYER_NAME"],
            "SEASON": row["SEASON"],
            "predicted_probability": float(row["predicted_probability"]),
        }

    latest_season = predictions_df["SEASON"].max()
    season_df = predictions_df[predictions_df["SEASON"] == latest_season]
    most_likely_all_star = (
        _row_to_finding(season_df.loc[season_df["predicted_probability"].idxmax()])
        if not season_df.empty else None
    )

    non_all_stars = predictions_df[predictions_df["all_star"] == 0]
    biggest_snub = (
        _row_to_finding(non_all_stars.loc[non_all_stars["predicted_probability"].idxmax()])
        if not non_all_stars.empty else None
    )

    all_stars = predictions_df[predictions_df["all_star"] == 1]
    biggest_surprise = (
        _row_to_finding(all_stars.loc[all_stars["predicted_probability"].idxmin()])
        if not all_stars.empty else None
    )

    return {
        "most_likely_all_star": most_likely_all_star,
        "biggest_snub": biggest_snub,
        "biggest_surprise": biggest_surprise,
    }


# --- Routes --------------------------------------------------------------

@app.route("/", methods=["GET"])
def index():
    # Unlike the other routes, the landing page still renders (minus the
    # "Interesting Findings"/"Guess Who?" sections) even if the offline
    # pipeline hasn't been run yet — the search form and fun facts don't
    # need pipeline output, only these player-data-driven sections do.
    fun_facts = random.sample(FUN_FACTS, len(FUN_FACTS))
    try:
        data = _load_pipeline_data()
        findings = _interesting_findings(data)
        guess_who = _random_star_player_payload(data)
    except PipelineNotReady:
        findings = None
        guess_who = None
    return render_template(
        "index.html", example_players=EXAMPLE_PLAYERS,
        findings=findings, fun_facts=fun_facts, guess_who=guess_who,
    )


@app.route("/random-star-player", methods=["GET"])
def random_star_player():
    """
    JSON payload for the "Guess Who?" game's next mystery player.
    ?exclude=Name+One|Name+Two — pipe-separated player names (already
    seen this session) to avoid repeating.
    """
    data = _load_pipeline_data()
    exclude_raw = request.args.get("exclude", "")
    exclude_names = [n for n in exclude_raw.split("|") if n.strip()]
    return jsonify(_random_star_player_payload(data, exclude_names))


@app.route("/search", methods=["GET"])
def search():
    """
    Autocomplete endpoint: {"results": ["Player Name", ...]} for names
    where the (case-insensitive) query string `q` appears anywhere in
    the full name — first name, last name, or a middle/suffix token —
    e.g. "james" matches "LeBron James", "James Harden", "James
    Anderson", and "Bronny James" alike. Used by the search bars on the
    landing, results, and compare pages. Returns an empty list for
    queries under 2 characters rather than erroring, so a stray
    keystroke doesn't 400.

    Ranked so word-boundary matches (some name token starts with the
    query — covers first/last/middle name and suffixes) surface before
    a match that's only a substring mid-word, since those are the more
    useful autocomplete hits and would otherwise get crowded out by a
    common first name filling the whole results cap before any
    last-name matches got a chance (see: "james").
    """
    data = _load_pipeline_data()
    query = request.args.get("q", "").strip().lower()
    if len(query) < 2:
        return jsonify({"results": []})

    names = data["all_player_names"]

    def _rank(name):
        lower = name.lower()
        if any(token.startswith(query) for token in lower.split()):
            return 0  # first/last/middle name or suffix starts with the query
        if query in lower:
            return 1  # substring match elsewhere (e.g. mid-word)
        return None

    ranked = sorted(
        ((rank, name) for name in names if (rank := _rank(name)) is not None),
        key=lambda pair: (pair[0], pair[1]),
    )
    results = [name for _, name in ranked[:SEARCH_RESULTS_LIMIT]]
    return jsonify({"results": results})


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

    context = _build_player_context(player_row, data)
    return render_template("results.html", **context)


@app.route("/leaderboard", methods=["GET"])
def leaderboard():
    data = _load_pipeline_data()
    predictions_df = data["predictions_df"]

    all_seasons = all_season_labels()
    latest_season = predictions_df["SEASON"].max()
    requested_season = request.args.get("season", latest_season)
    if requested_season not in all_seasons:
        requested_season = latest_season

    season_df = predictions_df[predictions_df["SEASON"] == requested_season]
    top_players = season_df.sort_values("predicted_probability", ascending=False).head(LEADERBOARD_SIZE)

    return render_template(
        "leaderboard.html",
        season=requested_season,
        seasons=all_seasons,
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


@app.route("/compare", methods=["GET"])
def compare():
    data = _load_pipeline_data()
    player1_name = request.args.get("player1", "").strip()
    player2_name = request.args.get("player2", "").strip()

    errors = []
    players = []
    for label, name in (("player1", player1_name), ("player2", player2_name)):
        if not name:
            continue
        row, suggestions = _find_player(name, data["latest_per_player"])
        if row is None:
            if suggestions:
                errors.append(f'Multiple players match "{name}" — try: {", ".join(suggestions[:5])}.')
            else:
                errors.append(f'No player found matching "{name}".')
            players.append(None)
        else:
            players.append(_build_player_context(row, data))

    return render_template(
        "compare.html",
        player1_name=player1_name,
        player2_name=player2_name,
        players=players,
        errors=errors,
    )


@app.route("/recommend", methods=["GET"])
def recommend():
    data = _load_pipeline_data()
    player_name = request.args.get("player", "").strip()
    era = request.args.get("era", "all")
    if era not in ("all", "modern"):
        era = "all"
    same_position_only = request.args.get("position", "all") == "same"

    error = None
    suggestions = []
    query_player = None
    recommendations = []

    if player_name:
        row, suggestions = _find_player(player_name, data["latest_per_player"])
        if row is None:
            error = (
                f'Multiple players match "{player_name}" — did you mean one of these?'
                if suggestions else f'No player found matching "{player_name}".'
            )
        else:
            probability = _prediction_for(row, data["predictions_df"])
            query_player = row.to_dict()
            query_player["probability_pct"] = None if probability is None else round(probability * 100, 1)
            recommendations = recommend_similar_players(
                row["PLAYER_ID"], row["SEASON"], data["similarity_bundle"],
                predictions_df=data["predictions_df"], top_n=TOP_N_RECOMMENDATIONS,
                era=era, same_position_only=same_position_only,
            )

    return render_template(
        "recommend.html",
        player_name=player_name,
        query_player=query_player,
        recommendations=recommendations,
        era=era,
        same_position_only=same_position_only,
        error=error,
        suggestions=suggestions,
    )


if __name__ == "__main__":
    app.run(debug=True, port=5002)
