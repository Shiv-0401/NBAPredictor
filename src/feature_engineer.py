"""
feature_engineer.py

Builds the clean per-player-season feature matrix that clustering.py and
predictor.py train on, from the raw JSON data_collector.py wrote to
data/raw/.

Two kinds of features:

  * Pulled straight from stats.nba.com's own "Advanced" dashboard:
    true shooting % (TS_PCT) and usage rate (USG_PCT). These are the
    league's own numbers, not approximations.

  * PER, Win Shares, Box Plus/Minus (BPM) and VORP are Basketball-
    Reference proprietary metrics with methodology (league-average and
    pace adjustments, possession estimates) that isn't reproducible from
    nba_api's box-score-level data alone. Rather than silently fabricate
    numbers that look like the real thing, this module computes clearly
    labeled *approximations* from box score totals — see
    `_approximate_advanced_metrics()` for the exact formulas. They're
    internally consistent (good for clustering/ranking within this
    dataset) but will NOT match Basketball-Reference's published values.
    Swap in a real source (e.g. a Basketball-Reference scrape) for
    anything beyond a demo.

Output: data/cleaned/player_features.csv (+ .json), one row per
player-season, indexed by (PLAYER_ID, SEASON).
"""

import json
import os

import numpy as np
import pandas as pd

from src.config import RAW_DATA_DIR, CLEANED_DATA_DIR

FEATURE_COLUMNS = [
    "GP", "PTS", "REB", "AST", "STL", "BLK",   # box score per-game basics
    "TS_PCT", "USG_PCT",                        # pulled directly from nba_api Advanced
    "PER_APPROX", "WS_APPROX", "BPM_APPROX", "VORP_APPROX",  # approximated, see docstring
]


def _load_raw(name):
    path = os.path.join(RAW_DATA_DIR, f"{name}.json")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path} not found — run `python -m src.data_collector` first to populate data/raw/."
        )
    with open(path, "r", encoding="utf-8") as f:
        return pd.DataFrame(json.load(f))


def _dedupe_traded_players(df):
    """
    LeagueDashPlayerStats gives one row per player per team they played
    for that season, plus (for players traded mid-season) a combined
    "TOT" row. Keep one row per (PLAYER_ID, SEASON): prefer the "TOT"
    row when present, otherwise the row with the most games played.
    """
    df = df.copy()
    df["_is_total_row"] = (df["TEAM_ABBREVIATION"] == "TOT").astype(int)
    df = df.sort_values(
        by=["PLAYER_ID", "SEASON", "_is_total_row", "GP"],
        ascending=[True, True, False, False],
    )
    return df.drop_duplicates(subset=["PLAYER_ID", "SEASON"], keep="first").drop(columns=["_is_total_row"])


def _merge_per_game_and_advanced(per_game_df, advanced_df):
    """Join Base + Advanced stats on (PLAYER_ID, SEASON)."""
    per_game_df = _dedupe_traded_players(per_game_df)
    advanced_df = _dedupe_traded_players(advanced_df)

    advanced_cols = ["PLAYER_ID", "SEASON", "TS_PCT", "USG_PCT", "PIE", "NET_RATING"]
    advanced_cols = [c for c in advanced_cols if c in advanced_df.columns]

    merged = pd.merge(
        per_game_df,
        advanced_df[advanced_cols],
        on=["PLAYER_ID", "SEASON"],
        how="left",
    )
    return merged


def _approximate_advanced_metrics(df):
    """
    Compute approximate PER / Win Shares / BPM / VORP from box score
    totals. See module docstring for why these are approximations
    rather than the official Basketball-Reference metrics.

    Formulas (all deliberately simple, monotonic, and season-relative —
    optimized for being useful clustering/prediction inputs, not for
    matching published values):

      raw_per_min : a Game-Score-style linear combination of box score
                    stats, per minute played.
      PER_APPROX  : raw_per_min z-scored *within its season* and mapped
                    onto the real metric's convention that league-average
                    PER is ~15.
      BPM_APPROX  : linear rescale of PER_APPROX onto roughly BPM's
                    real-world range (~-8 to +13).
      VORP_APPROX : applies the real VORP structural formula —
                    (BPM - (-2.0)) * (share of team minutes played) *
                    (team games / 82) — to BPM_APPROX. Team total minutes
                    aren't in this table, so minutes share is
                    approximated as MIN*GP relative to a full 82-game,
                    48-minutes-a-game season.
      WS_APPROX   : a bounded composite of per-game production scaled by
                    minutes and games played, monotonic with the other
                    approximations.
    """
    df = df.copy()
    minutes = df["MIN"].replace(0, np.nan)

    raw_per_min = (
        df["PTS"]
        + 0.7 * df["REB"]
        + 0.7 * df["AST"]
        + 1.0 * df["STL"]
        + 1.0 * df["BLK"]
        - 0.7 * (df["FGA"] - df["FGM"])
        - 0.4 * (df["FTA"] - df["FTM"])
        - 1.0 * df["TOV"]
    ) / minutes

    def _zscore_by_season(series, season_series):
        grouped = series.groupby(season_series)
        mean = grouped.transform("mean")
        std = grouped.transform("std").replace(0, np.nan)
        return (series - mean) / std

    per_z = _zscore_by_season(raw_per_min, df["SEASON"]).fillna(0.0)
    df["PER_APPROX"] = (15.0 + per_z * 5.0).round(2)

    df["BPM_APPROX"] = (per_z * 4.0).round(2)  # ~league-average PER (z=0) -> BPM 0

    team_games = 82.0
    minutes_share = ((df["MIN"] * df["GP"]) / (team_games * 48.0)).clip(upper=1.0)
    df["VORP_APPROX"] = ((df["BPM_APPROX"] + 2.0) * minutes_share * (df["GP"] / team_games)).round(2)

    production = (
        df["PTS"] + 0.7 * df["REB"] + 0.7 * df["AST"] + df["STL"] + df["BLK"] - df["TOV"]
    ).clip(lower=0)
    df["WS_APPROX"] = (production * df["MIN"] * df["GP"] / 10_000).round(2)

    return df


def _season_start_year(season_label):
    """"2015-16" -> 2015"""
    return int(season_label.split("-")[0])


def _attach_all_star_labels(df, all_star_df):
    """
    Join the manually curated All-Star reference table onto `df` by
    (season start year, player name), matched case-insensitively.
    Players/seasons not in the table default to all_star=0.
    """
    df = df.copy()
    df["SEASON_START_YEAR"] = df["SEASON"].apply(_season_start_year)
    df["_name_key"] = df["PLAYER_NAME"].str.strip().str.lower()

    all_star_df = all_star_df.copy()
    all_star_df["_name_key"] = all_star_df["player_name"].str.strip().str.lower()
    all_star_df = all_star_df.rename(columns={"season_start_year": "SEASON_START_YEAR"})

    merged = pd.merge(
        df,
        all_star_df[["SEASON_START_YEAR", "_name_key", "all_star"]],
        on=["SEASON_START_YEAR", "_name_key"],
        how="left",
    )
    merged["all_star"] = merged["all_star"].fillna(0).astype(int)
    return merged.drop(columns=["_name_key"])


def build_feature_matrix():
    """
    Load raw per-game/advanced/career/all-star data, engineer features,
    and save the clean feature matrix to data/cleaned/. Returns the
    resulting DataFrame.
    """
    per_game_df = _load_raw("player_per_game_stats")
    advanced_df = _load_raw("player_advanced_stats")
    all_star_df = _load_raw("all_star_selections")

    merged = _merge_per_game_and_advanced(per_game_df, advanced_df)
    merged = _approximate_advanced_metrics(merged)
    merged = _attach_all_star_labels(merged, all_star_df)

    identity_cols = ["PLAYER_ID", "PLAYER_NAME", "TEAM_ABBREVIATION", "POSITION", "SEASON", "SEASON_START_YEAR"]
    keep_cols = identity_cols + FEATURE_COLUMNS + ["all_star"]
    keep_cols = [c for c in keep_cols if c in merged.columns]

    feature_df = merged[keep_cols].dropna(subset=["GP"])
    feature_df = feature_df[feature_df["GP"] > 0].reset_index(drop=True)

    os.makedirs(CLEANED_DATA_DIR, exist_ok=True)
    csv_path = os.path.join(CLEANED_DATA_DIR, "player_features.csv")
    json_path = os.path.join(CLEANED_DATA_DIR, "player_features.json")
    feature_df.to_csv(csv_path, index=False)
    feature_df.to_json(json_path, orient="records", indent=2)
    print(f"[feature_engineer] saved {len(feature_df)} player-seasons -> {csv_path}")

    return feature_df


if __name__ == "__main__":
    build_feature_matrix()
