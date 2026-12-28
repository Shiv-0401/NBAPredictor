"""
Guards the hand-curated All-Star table in src/data_collector.py.

Every name in _ALL_STAR_SELECTIONS must match at least one player-season
in the saved per-game stats, using the same (season start year,
case-insensitive stripped name) key that feature_engineer.py joins on.
A typo, a missing diacritic strip, or a season outside the stats range
would otherwise silently become an all_star=0 label.

Runs with either `python -m unittest` or pytest. The stats live in
data/raw/ (gitignored), so on a fresh clone run `python -m
src.data_collector` first; without them the test is skipped, not passed.
"""

import json
import os
import unittest

from src.config import RAW_DATA_DIR
from src.data_collector import _ALL_STAR_SELECTIONS

PER_GAME_PATH = os.path.join(RAW_DATA_DIR, "player_per_game_stats.json")


def _name_key(name):
    # Must stay identical to feature_engineer._attach_all_star_labels.
    return name.strip().lower()


class AllStarLabelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not os.path.exists(PER_GAME_PATH):
            raise unittest.SkipTest(f"{PER_GAME_PATH} missing — run `python -m src.data_collector` first")
        with open(PER_GAME_PATH, encoding="utf-8") as f:
            rows = json.load(f)
        cls.player_seasons = {
            (int(r["SEASON"].split("-")[0]), _name_key(r["PLAYER_NAME"])) for r in rows
        }

    def test_every_listed_all_star_has_a_player_season(self):
        missing = [
            f"{game_year - 1}-{str(game_year)[-2:]}: {name}"
            for game_year, names in _ALL_STAR_SELECTIONS.items()
            for name in names
            # keys are the All-Star Game's calendar year; season starts the year before
            if (game_year - 1, _name_key(name)) not in self.player_seasons
        ]
        self.assertEqual(missing, [], f"{len(missing)} All-Star(s) with no matching player-season")

    def test_no_duplicate_names_within_a_season(self):
        for game_year, names in _ALL_STAR_SELECTIONS.items():
            keys = [_name_key(n) for n in names]
            dupes = sorted({k for k in keys if keys.count(k) > 1})
            self.assertEqual(dupes, [], f"duplicates in {game_year} list")


if __name__ == "__main__":
    unittest.main()
