"""
data_collector.py

Pulls the raw NBA player data the rest of the pipeline is built on, for
every season from config.FIRST_SEASON_START_YEAR through
config.LAST_SEASON_START_YEAR, via `basketball_reference_web_scraper`
(scrapes basketball-reference.com):

  1. Per-game stats   — players_season_totals(), converted from season
                         totals to per-game averages
  2. Advanced stats    — players_advanced_season_totals(): true shooting
                         %, usage rate, and (as a bonus over the old
                         nba_api source) *real* PER/Win Shares/BPM/VORP
                         rather than approximations

basketball-reference.com is far less aggressively bot-gated than
stats.nba.com (no Akamai black-holing observed), so this module no
longer needs nba_api's heavy retry/backoff machinery — a lightweight
retry wrapper is kept only for ordinary network hiccups.

There is no bulk or per-player "career totals" endpoint in this
library, and nothing downstream (feature_engineer.py, the Flask app)
actually reads data/raw/player_career_totals.json — that artifact was
vestigial under the old nba_api-based collector, so it's dropped here
rather than reimplemented against a data source that doesn't offer it.

A fourth artifact, All-Star selections, still isn't available from any
free bulk scrape — `data/raw/all_star_selections.csv` remains a
manually curated reference table (see `_ALL_STAR_SELECTIONS` below),
checked season by season against Basketball-Reference's All-Star
rosters, including injured players and their replacements.

Each dataset is saved to data/raw/ as both JSON (source of truth,
preserves nested/None values cleanly) and CSV (convenient for quick
inspection / spreadsheet use). Downstream modules (feature_engineer.py)
read the JSON back in, and expect the same column names the old
nba_api-based collector produced (PLAYER_ID, PLAYER_NAME,
TEAM_ABBREVIATION, SEASON, GP, MIN, PTS, REB, AST, STL, BLK, FGM, FGA,
FTM, FTA, TOV, TS_PCT, USG_PCT, ...) so this swap doesn't require
touching the rest of the pipeline.
"""

import json
import os
import sys
import time
import unicodedata

import pandas as pd

from src.config import RAW_DATA_DIR, all_season_labels

try:
    from basketball_reference_web_scraper import client
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "basketball_reference_web_scraper is required for data_collector.py "
        "— install it with `pip install -r requirements.txt`."
    ) from exc

REQUEST_SLEEP_SECONDS = 0.3  # basketball-reference is much less rate-limit-sensitive than stats.nba.com
MAX_RETRIES = 3
RETRY_BACKOFF_SECONDS = 3

# Season totals -> per-game columns downstream expects (nba_api's PerGame
# convention). Counting stats are summed across teams for players traded
# mid-season, then divided by games played, same as nba_api did natively.
_SUM_FIELDS = [
    "games_played", "games_started", "minutes_played",
    "made_field_goals", "attempted_field_goals",
    "made_three_point_field_goals", "attempted_three_point_field_goals",
    "made_free_throws", "attempted_free_throws",
    "offensive_rebounds", "defensive_rebounds",
    "assists", "steals", "blocks", "turnovers", "personal_fouls", "points",
]


def _get_with_retries(fetch_fn, *, label):
    """
    Call `fetch_fn()` up to MAX_RETRIES times, backing off between
    attempts, so an ordinary network hiccup doesn't sink a full
    2015-2025 pull.
    """
    last_exc = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            return fetch_fn()
        except Exception as exc:
            last_exc = exc
            print(f"[data_collector] {label} failed (attempt {attempt}/{MAX_RETRIES}): {exc}", file=sys.stderr)
            if attempt < MAX_RETRIES:
                time.sleep(RETRY_BACKOFF_SECONDS * attempt)
    raise RuntimeError(f"{label} failed after {MAX_RETRIES} attempts") from last_exc


def _save(df, name):
    """Save `df` to data/raw/<name>.json and data/raw/<name>.csv."""
    os.makedirs(RAW_DATA_DIR, exist_ok=True)
    json_path = os.path.join(RAW_DATA_DIR, f"{name}.json")
    csv_path = os.path.join(RAW_DATA_DIR, f"{name}.csv")

    df.to_json(json_path, orient="records", indent=2)
    df.to_csv(csv_path, index=False)
    print(f"[data_collector] saved {len(df)} rows -> {json_path}, {csv_path}")
    return json_path, csv_path


def _to_ascii_name(name):
    """
    basketball-reference.com returns names with diacritics ("Luka
    Dončić", "Nikola Jokić") where the curated _ALL_STAR_SELECTIONS
    table (and nba_api, the old source) use plain ASCII ("Luka Doncic",
    "Nikola Jokic"). Strip diacritics so the name-based All-Star label
    join in feature_engineer.py keeps matching correctly.
    """
    return unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode("ascii")


def _season_end_year(season_label):
    """"2015-16" -> 2016 (basketball_reference_web_scraper keys seasons by end year)."""
    start_year = int(season_label.split("-")[0])
    return start_year + 1


# --- Per-game stats ----------------------------------------------------------

def fetch_per_game_stats(season):
    """
    Fetch per-game Base-equivalent stats for one season via
    players_season_totals(), which returns season *totals*. Traded
    players get one row per team plus a synthesized TOT (combined) row,
    mirroring nba_api's original TEAM_ABBREVIATION="TOT" convention so
    feature_engineer.py's existing dedup logic keeps working unchanged.
    Returns per-game averages (totals / games_played), with a "SEASON"
    column added.
    """
    def _fetch():
        return client.players_season_totals(season_end_year=_season_end_year(season))

    records = _get_with_retries(_fetch, label=f"players_season_totals({season})")
    time.sleep(REQUEST_SLEEP_SECONDS)

    by_slug = {}
    for r in records:
        slug = r["slug"]
        if slug not in by_slug:
            by_slug[slug] = []
        by_slug[slug].append(r)

    rows = []
    for slug, player_rows in by_slug.items():
        traded = len(player_rows) > 1
        for r in player_rows:
            rows.append(_row_to_per_game_dict(r, team_abbreviation=r["team"].name, season=season))
        if traded:
            combined = dict(player_rows[0])
            for field in _SUM_FIELDS:
                combined[field] = sum(pr.get(field) or 0 for pr in player_rows)
            rows.append(_row_to_per_game_dict(combined, team_abbreviation="TOT", season=season))

    return pd.DataFrame(rows)


_POSITION_ABBREVIATIONS = {
    "POINT_GUARD": "PG",
    "SHOOTING_GUARD": "SG",
    "SMALL_FORWARD": "SF",
    "POWER_FORWARD": "PF",
    "CENTER": "C",
    "FORWARD": "F",
    "GUARD": "G",
}


def _format_positions(positions):
    """[Position.POINT_GUARD, Position.SHOOTING_GUARD] -> "PG, SG"."""
    return ", ".join(_POSITION_ABBREVIATIONS.get(p.name, p.name) for p in (positions or []))


def _row_to_per_game_dict(r, *, team_abbreviation, season):
    gp = r["games_played"] or 0
    minutes = r["minutes_played"] or 0
    per_game = (lambda total: round(total / gp, 3)) if gp else (lambda total: 0.0)

    oreb = r["offensive_rebounds"] or 0
    dreb = r["defensive_rebounds"] or 0

    return {
        "PLAYER_ID": r["slug"],
        "PLAYER_NAME": _to_ascii_name(r["name"]),
        "TEAM_ABBREVIATION": team_abbreviation,
        "POSITION": _format_positions(r.get("positions")),
        "SEASON": season,
        "GP": gp,
        "MIN": per_game(minutes),
        "FGM": per_game(r["made_field_goals"] or 0),
        "FGA": per_game(r["attempted_field_goals"] or 0),
        "FG3M": per_game(r["made_three_point_field_goals"] or 0),
        "FG3A": per_game(r["attempted_three_point_field_goals"] or 0),
        "FTM": per_game(r["made_free_throws"] or 0),
        "FTA": per_game(r["attempted_free_throws"] or 0),
        "OREB": per_game(oreb),
        "DREB": per_game(dreb),
        "REB": per_game(oreb + dreb),
        "AST": per_game(r["assists"] or 0),
        "STL": per_game(r["steals"] or 0),
        "BLK": per_game(r["blocks"] or 0),
        "TOV": per_game(r["turnovers"] or 0),
        "PF": per_game(r["personal_fouls"] or 0),
        "PTS": per_game(r["points"] or 0),
    }


def collect_all_season_stats(seasons=None):
    """
    Fetch and save per-game + advanced stats for every season in
    `seasons` (defaults to all_season_labels()). Returns
    (per_game_df, advanced_df) concatenated across seasons.
    """
    seasons = seasons or all_season_labels()

    per_game_frames, advanced_frames = [], []
    for season in seasons:
        print(f"[data_collector] fetching {season} per-game stats...")
        per_game_frames.append(fetch_per_game_stats(season))
        print(f"[data_collector] fetching {season} advanced stats...")
        advanced_frames.append(fetch_advanced_stats(season))

    per_game_df = pd.concat(per_game_frames, ignore_index=True)
    advanced_df = pd.concat(advanced_frames, ignore_index=True)

    _save(per_game_df, "player_per_game_stats")
    _save(advanced_df, "player_advanced_stats")
    return per_game_df, advanced_df


# --- Advanced stats ------------------------------------------------------

def fetch_advanced_stats(season):
    """
    Fetch advanced stats for one season via players_advanced_season_totals(),
    with include_combined_values=True so traded players get a real
    combined ("TOT"-equivalent) row from Basketball-Reference itself,
    plus their individual per-team rows — same shape feature_engineer.py
    already dedupes via TEAM_ABBREVIATION == "TOT".
    """
    def _fetch():
        return client.players_advanced_season_totals(
            season_end_year=_season_end_year(season), include_combined_values=True
        )

    records = _get_with_retries(_fetch, label=f"players_advanced_season_totals({season})")
    time.sleep(REQUEST_SLEEP_SECONDS)

    rows = []
    for r in records:
        team_abbreviation = "TOT" if r.get("is_combined_totals") else r["team"].name
        rows.append({
            "PLAYER_ID": r["slug"],
            "PLAYER_NAME": _to_ascii_name(r["name"]),
            "TEAM_ABBREVIATION": team_abbreviation,
            "SEASON": season,
            "GP": r["games_played"] or 0,
            "TS_PCT": r["true_shooting_percentage"],
            "USG_PCT": r["usage_percentage"],
            # Bonus over the old nba_api source: these are Basketball-
            # Reference's real published metrics, not approximations.
            "PER_BREF": r["player_efficiency_rating"],
            "WS_BREF": r["win_shares"],
            "BPM_BREF": r["box_plus_minus"],
            "VORP_BREF": r["value_over_replacement_player"],
        })

    return pd.DataFrame(rows)


# --- All-Star selections (manually curated reference table) ----------------

# Keyed by the CALENDAR YEAR the All-Star Game was actually played in
# (e.g. the Feb 2017 game -> key 2017), not season_start_year — the game
# is always played in the second half of a season, so the 2017 game
# happened during the 2016-17 season (season_start_year=2016).
# build_all_star_selection_table() converts key -> season_start_year by
# subtracting 1.
#
# Rule: a player is an All-Star for a season if he was named to that
# season's official All-Star roster — starters, reserves, injury
# replacements, AND players named but held out (injury, illness, COVID
# protocol, coach's decision). Rising Stars / celebrity participants in
# the 2025 tournament format are NOT All-Stars.
#
# Verified (Dec 2026) against Basketball-Reference's All-Star box score
# pages, https://www.basketball-reference.com/allstar/NBA_<key>.html,
# including the "did not play / replaced by" notes under each box score.
# 2025 used Wikipedia's "2025 NBA All-Star Game" rosters table instead,
# because B-Ref's NBA_2025 page only shows the tournament final.
#
# Covers config's season range only (2015-16 .. 2024-25): the old
# 2014-15 block was removed because no stats exist for that season, so
# it could never match a player-season. tests/test_all_star_labels.py
# fails if any name here has no matching player-season in the saved stats.
_ALL_STAR_SELECTIONS = {
    2016: [
        "Kobe Bryant", "Stephen Curry", "Kevin Durant", "Kawhi Leonard", "Anthony Davis",
        "Russell Westbrook", "James Harden", "LaMarcus Aldridge", "DeMarcus Cousins", "Draymond Green",
        "Chris Paul", "Klay Thompson",
        "LeBron James", "Carmelo Anthony", "Jimmy Butler", "Paul George", "Dwyane Wade",
        "Andre Drummond", "DeMar DeRozan", "Paul Millsap", "Chris Bosh", "Isaiah Thomas",
        "John Wall", "Al Horford", "Kyle Lowry", "Pau Gasol",
    ],
    2017: [
        "Stephen Curry", "James Harden", "Kevin Durant", "Anthony Davis", "Kawhi Leonard",
        "Russell Westbrook", "DeMarcus Cousins", "Draymond Green", "Klay Thompson",
        "Marc Gasol", "Gordon Hayward", "DeAndre Jordan",
        "LeBron James", "Giannis Antetokounmpo", "Jimmy Butler", "DeMar DeRozan", "Isaiah Thomas",
        "Kyle Lowry", "John Wall", "Kevin Love", "Carmelo Anthony", "Kemba Walker",
        "Paul Millsap", "Kyrie Irving", "Paul George",
    ],
    2018: [
        "Stephen Curry", "Kevin Durant", "LeBron James", "Anthony Davis", "DeMarcus Cousins",
        "Damian Lillard", "Russell Westbrook", "Klay Thompson", "Draymond Green", "LaMarcus Aldridge",
        "Jimmy Butler", "Paul George", "Karl-Anthony Towns",
        "Giannis Antetokounmpo", "Kyrie Irving", "DeMar DeRozan", "Joel Embiid", "Kevin Love",
        "Bradley Beal", "Kyle Lowry", "Victor Oladipo", "Kristaps Porzingis", "Kemba Walker",
        "John Wall", "Al Horford", "James Harden", "Andre Drummond", "Goran Dragic",
    ],
    2019: [
        "Giannis Antetokounmpo", "Kevin Durant", "LeBron James", "Joel Embiid", "Stephen Curry",
        "Paul George", "Damian Lillard", "James Harden", "Nikola Jokic", "Klay Thompson",
        "Russell Westbrook", "Karl-Anthony Towns", "LaMarcus Aldridge",
        "Kemba Walker", "Kyrie Irving", "Kawhi Leonard", "Blake Griffin",
        "Bradley Beal", "Victor Oladipo", "Nikola Vucevic", "Ben Simmons", "Khris Middleton",
        "D'Angelo Russell", "Kyle Lowry", "Anthony Davis",
        # Special roster additions named by the commissioner as farewell
        # honors — still on the official roster, so they count.
        "Dwyane Wade", "Dirk Nowitzki",
    ],
    2020: [
        "LeBron James", "Giannis Antetokounmpo", "Luka Doncic", "James Harden", "Anthony Davis",
        "Kawhi Leonard", "Damian Lillard", "Nikola Jokic", "Chris Paul", "Rudy Gobert",
        "Russell Westbrook", "Brandon Ingram", "Donovan Mitchell",
        "Kemba Walker", "Pascal Siakam", "Trae Young", "Joel Embiid", "Jimmy Butler",
        "Bam Adebayo", "Ben Simmons", "Domantas Sabonis", "Khris Middleton", "Kyle Lowry",
        "Jayson Tatum", "Devin Booker",
    ],
    2021: [
        "LeBron James", "Kevin Durant", "Giannis Antetokounmpo", "Luka Doncic", "Nikola Jokic",
        "Stephen Curry", "Damian Lillard", "Kawhi Leonard", "Paul George", "Chris Paul",
        "Zach LaVine", "Julius Randle", "Rudy Gobert",
        "Joel Embiid", "Kyrie Irving", "James Harden", "Nikola Vucevic", "Ben Simmons",
        "Jaylen Brown", "Bradley Beal", "Jayson Tatum", "Domantas Sabonis",
        "Mike Conley", "Donovan Mitchell", "Zion Williamson", "Devin Booker", "Anthony Davis",
    ],
    2022: [
        "Giannis Antetokounmpo", "Kevin Durant", "DeMar DeRozan", "Nikola Jokic", "Luka Doncic",
        "Devin Booker", "Ja Morant", "Stephen Curry", "Chris Paul", "Andrew Wiggins",
        "Draymond Green", "Karl-Anthony Towns", "Dejounte Murray",
        "Joel Embiid", "Jayson Tatum", "James Harden", "Trae Young",
        "Khris Middleton", "Jimmy Butler", "LaMelo Ball", "Fred VanVleet", "Zach LaVine",
        "Darius Garland", "LeBron James", "Rudy Gobert", "Donovan Mitchell", "Jarrett Allen",
    ],
    2023: [
        "Giannis Antetokounmpo", "Kevin Durant", "Kyrie Irving", "Jayson Tatum", "Luka Doncic",
        "Stephen Curry", "Ja Morant", "Nikola Jokic", "Shai Gilgeous-Alexander", "LeBron James",
        "Damian Lillard", "Domantas Sabonis",
        "Joel Embiid", "Jaylen Brown", "DeMar DeRozan", "Donovan Mitchell", "Julius Randle",
        "Jrue Holiday", "Bam Adebayo", "Tyrese Haliburton", "Pascal Siakam",
        "De'Aaron Fox", "Zion Williamson", "Lauri Markkanen", "Paul George", "Jaren Jackson Jr.",
        "Anthony Edwards",
    ],
    2024: [
        "Giannis Antetokounmpo", "Jayson Tatum", "Joel Embiid", "Luka Doncic", "Shai Gilgeous-Alexander",
        "Kevin Durant", "LeBron James", "Stephen Curry", "Nikola Jokic", "Anthony Edwards",
        "Devin Booker", "Kawhi Leonard", "Damian Lillard",
        "Jalen Brunson", "Tyrese Haliburton", "Donovan Mitchell", "Jaylen Brown", "Paolo Banchero",
        "Julius Randle", "Bam Adebayo", "Scottie Barnes", "Trae Young", "Karl-Anthony Towns",
        "Tyrese Maxey", "Anthony Davis", "Paul George",
    ],
    2025: [
        # Starters
        "Jalen Brunson", "Donovan Mitchell", "Karl-Anthony Towns", "Jayson Tatum", "Giannis Antetokounmpo",
        "Shai Gilgeous-Alexander", "Stephen Curry", "Nikola Jokic", "Kevin Durant", "LeBron James",
        # Reserves (East)
        "Jaylen Brown", "Cade Cunningham", "Darius Garland", "Tyler Herro", "Damian Lillard",
        "Evan Mobley", "Pascal Siakam",
        # Reserves (West)
        "Anthony Davis", "Anthony Edwards", "James Harden", "Jaren Jackson Jr.", "Alperen Sengun",
        "Victor Wembanyama", "Jalen Williams",
        # Injury replacements (for Giannis Antetokounmpo and Anthony Davis)
        "Trae Young", "Kyrie Irving",
    ],
}


def build_all_star_selection_table():
    """
    Flatten _ALL_STAR_SELECTIONS into a long DataFrame
    (season_start_year, player_name, all_star=1) and save it to
    data/raw/all_star_selections.csv. Dict keys are the calendar year
    the All-Star Game was played in, so season_start_year = key - 1
    (the Feb 2017 game -> season_start_year 2016, i.e. the 2016-17
    season).
    """
    rows = [
        {"season_start_year": year - 1, "player_name": name, "all_star": 1}
        for year, names in _ALL_STAR_SELECTIONS.items()
        for name in names
    ]
    df = pd.DataFrame(rows).drop_duplicates(subset=["season_start_year", "player_name"])
    _save(df, "all_star_selections")
    return df


# --- Orchestration -------------------------------------------------------

def scrape_all(seasons=None):
    """
    Run the full collection pipeline: per-game + advanced stats for
    every season in scope, plus the All-Star selection reference table.
    """
    per_game_df, advanced_df = collect_all_season_stats(seasons)
    all_star_df = build_all_star_selection_table()

    return {
        "per_game": per_game_df,
        "advanced": advanced_df,
        "all_star": all_star_df,
    }


if __name__ == "__main__":
    # A full 2015-2025 pull is two basketball-reference.com calls per
    # season (one for season totals, one for advanced totals) — far
    # fewer and far less rate-limit-sensitive than the old nba_api path,
    # but still meant to be run once, offline, ahead of time.
    scrape_all()
