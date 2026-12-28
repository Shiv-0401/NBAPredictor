# NBAPredictor

A sports analytics tool that predicts NBA All-Star selection from a
player's box score profile, segments players into archetypes with
K-Means clustering, and explains every prediction with SHAP. Built as
an end-to-end pipeline (scrape → engineer → cluster → train → explain →
visualize) plus a Flask app to search any player, browse a leaderboard,
and explore the archetypes.

> Educational / portfolio project. Predictions are a statistical read on
> box score production, not a real All-Star selection process (which
> also weighs team record, media narrative, and coach/fan voting).

---

## Design

The site is styled like an arena at night, under the lights: a deep navy
arena, hardwood panels for content, light printed boards for box scores,
and a jumbotron with amber LED numbers for probabilities and stats. Red is
kept for the All-Star call, primary buttons and the better stat on the
compare page. Every number is set in Teko, and players appear as trading
cards that earn a red ALL-STAR ribbon when the model says yes. Charts from
`src/visualizer.py`, `src/explainer.py` and `src/clustering.py` share the
palette through `src/chart_style.py`.

| Search | Player card |
|---|---|
| ![Landing page](docs/screenshots/home.png) | ![Results page trading card](docs/screenshots/results.png) |
| **Leaderboard** | **Compare** |
| ![Leaderboard box score](docs/screenshots/leaderboard.png) | ![Compare page](docs/screenshots/compare.png) |
| **Archetypes** | |
| ![Archetypes page with PCA chart](docs/screenshots/archetypes.png) | |

<p>
  <img src="docs/screenshots/results-mobile.png" alt="Player card at 375px" width="220">
  <img src="docs/screenshots/compare-mobile.png" alt="Compare page at 375px" width="220">
</p>

---

## How it works

```
data_collector.py  →  feature_engineer.py  →  clustering.py  →  predictor.py  →  explainer.py / visualizer.py
(Basketball-Reference)    (feature matrix)      (K-Means)         (XGBoost/RF/LR)      (SHAP + plots)
```

### 1. Data collection (`src/data_collector.py`)

Pulls, for every season 2015–16 through 2024–25, from
[Basketball-Reference](https://www.basketball-reference.com) via
[`basketball_reference_web_scraper`](https://github.com/jaebradley/basketball_reference_web_scraper):

- **Per-game stats** — `players_season_totals()`, converted from season
  totals to per-game averages (traded players get one row per team plus
  a combined `TOT` row)
- **Advanced stats** — `players_advanced_season_totals()`: true shooting
  %, usage rate, and Basketball-Reference's published PER, Win Shares,
  BPM and VORP

Both are saved to `data/raw/` as both JSON and CSV.

**All-Star labels** aren't available from any bulk endpoint, so
`data_collector.py` ships a curated reference table
(`_ALL_STAR_SELECTIONS` in that file, written out to
`data/raw/all_star_selections.csv`). Every season was checked against
that year's official roster on Basketball-Reference's All-Star pages
(and Wikipedia for the 2025 tournament format, whose Basketball-Reference
page only shows the final). A player counts as an All-Star if he was
named to the roster: starters, reserves, injury replacements, and
players named but held out (injury, illness, coach's decision), plus
special additions such as Dwyane Wade and Dirk Nowitzki in 2018–19.
`tests/test_all_star_labels.py` fails if any listed name has no
matching player-season in the saved stats.

A full pull is two Basketball-Reference requests per season. Run it
once, offline, not on every app boot.

### 2. Feature engineering (`src/feature_engineer.py`)

Builds one row per player-season with:

| Feature | Source |
|---|---|
| GP, PTS, REB, AST, STL, BLK | Basketball-Reference per-game stats |
| TS%, USG% | Basketball-Reference advanced stats |
| PER, Win Shares, BPM, VORP | **approximated** — see below |

**Why "approximated"?** The model's PER, Win Shares, BPM, and VORP
features are not Basketball-Reference's published values (those are
collected as `PER_BREF`, `WS_BREF`, `BPM_BREF` and `VORP_BREF` in
`data/raw/player_advanced_stats.*` but aren't used as features yet).
Instead `feature_engineer.py` computes clearly labeled approximations
from box score totals (a Game-Score-style linear combination, season-
normalized so league-average PER ≈ 15, with BPM/VORP derived from that
using the same structural formula Basketball-Reference publishes for
VORP). They're internally consistent — good for ranking/clustering
within this dataset — but **will not match published Basketball-
Reference values**. Swap in a real scrape of those figures if you need
that.

### 3. Clustering (`src/clustering.py`)

K-Means over the standardized feature set with **K fixed at 5**, one
cluster per named archetype. Silhouette score on this feature set peaks
at K=2 (a crude "stars vs. everyone else" split), so it doesn't pick K.
The elbow/silhouette scan across K=2..8 is still saved as a diagnostic:
`app/static/img/cluster_elbow.png`.

Clusters are named by ranking their centroids — not by arbitrary
cluster index — on a single composite: the average of points per game,
Win Shares, BPM and VORP (standardized). The highest-ranked cluster gets
the first name, the lowest the last:

1. **Star Players**
2. **Elite Two-Way Players**
3. **Role Players**
4. **Specialists**
5. **Bench Players**

### 4. Prediction (`src/predictor.py`)

Trains **Logistic Regression**, **Random Forest**, and **XGBoost** on
the engineered features *plus* the one-hot encoded archetype label, and
picks the best of the three by AUC-ROC.

**Strict temporal split** — no shuffled cross-validation:

- Train: seasons through 2021-22
- Test: seasons 2022-23 through 2024-25

This measures "could this have predicted next season's All-Stars",
never letting the model see the future during training. Class
imbalance (All-Stars are a small minority of player-seasons) is handled
with `class_weight="balanced"` / `scale_pos_weight`, not resampling, so
every row of the small training set stays in play.

Metrics reported: AUC-ROC, F1, precision, recall — saved to
`data/cleaned/model_evaluation.json`.

Current results on the test seasons (1,680 player-seasons, 79 of them
All-Stars), with precision and recall at a 0.5 probability threshold.
Random Forest wins on AUC-ROC:

| Model | AUC-ROC | Precision | Recall | F1 |
|---|---|---|---|---|
| Logistic Regression | 0.9917 | 0.351 | 1.000 | 0.520 |
| **Random Forest** | **0.9920** | 0.580 | 0.962 | 0.724 |
| XGBoost | 0.9908 | 0.571 | 0.962 | 0.717 |

These are from after the December 2026 label fix, which corrected 38
player-season labels across 2015–16 to 2024–25 (27 missing All-Stars
added, 11 non-All-Stars removed). The features, archetypes, split and
model settings were unchanged by that fix.

### 5. Does clustering actually help? (ablation study)

`predictor.run_ablation_study()` (run automatically as part of
`python -m src.predictor`) trains all three models twice on the
*identical* temporal split — once on numeric features alone, once with
the archetype one-hot columns added — and diffs AUC-ROC/F1 between the
two. Results are saved to `data/cleaned/ablation_study.json`.

**Current answer: not measurably.** With the corrected labels, adding
the archetype columns changes results only at the third or fourth
decimal place, in both directions:

| Model | AUC-ROC without → with | F1 without → with |
|---|---|---|
| Logistic Regression | 0.9916 → 0.9917 (+0.0001) | −0.0035 |
| Random Forest | 0.9917 → 0.9920 (+0.0003) | ±0.0000 |
| XGBoost | 0.9911 → 0.9908 (−0.0003) | +0.0061 |

These differences are too small to call an improvement on a test set
with 79 All-Stars. The archetypes are mainly useful for the app (badges,
the /clusters page, similar-player search), not for predicting
All-Stars. The idea that they *could* help was that box score stats
mix up "plays a lot because they're good" with "plays a lot because
the team is thin", and an archetype gives the model a rough idea of
*role*. On this data the numeric features already carry that signal.

### 6. Explainability (`src/explainer.py`)

SHAP (`shap.Explainer` against `predict_proba`, so it works generically
regardless of which of the 3 models won) explains:

- **Global**: mean(|SHAP value|) across a sample of players →
  `app/static/img/shap_feature_importance.png`
- **Per-player**: top contributing features for one prediction, shown
  as directional bars on the player's results page — computed live per
  request (fast: background sample of 100 rows, one row to explain).

> **Note:** `shap_feature_importance.png` and
> `data/cleaned/shap_global_importance.json` were generated before the
> December 2026 All-Star label fix and haven't been rebuilt yet. Re-run
> `python -m src.explainer` to bring them in line with the current model.
> (Per-player explanations are computed live, so they already use it.)

### 7. Visualization (`src/visualizer.py`)

- `pca_clusters.png` — 2D PCA projection of player archetypes
- `model_feature_importance.png` — each model's native feature importance
- `roc_curves.png` — ROC curve for all 3 candidate models
- `prediction_confidence.png` — predicted probability distribution for
  the latest season, split by actual outcome

All written straight into `app/static/img/` so the Flask templates
reference them directly.

---

## Web app (`app/app.py`)

| Route | Description |
|---|---|
| `GET /` | Search bar, example player chips |
| `POST /predict` | Player trading card (All-Star probability, key stats, archetype), SHAP explanation, 5 most similar players |
| `GET /leaderboard` | Top 50 players by predicted probability, current season |
| `GET /clusters` | Every archetype with key stats + example players |

The app reads only from `data/cleaned/` CSVs the offline pipeline
produced — no scraping, clustering, or training happens on a request.
SHAP explanations and nearest-neighbor "comparable players" are
computed live (cheap, per-player). If the pipeline hasn't been run yet,
every route shows a clear setup page instead of crashing.

---

## Running it

```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt

# Offline pipeline — run once (data collection is the only step that
# hits the network: two Basketball-Reference requests per season).
python -m src.data_collector
python -m src.feature_engineer
python -m src.clustering
python -m src.predictor           # also runs the ablation study
python -m src.explainer
python -m src.visualizer

# Web app
python app/app.py                 # http://localhost:5002

# Tests (need data/raw/ from the collector; skipped without it)
python -m unittest discover -s tests -t .
```

## Project layout

```
data/raw/          scraped Basketball-Reference output (JSON + CSV) + the curated All-Star reference table
data/cleaned/       engineered features, cluster labels, predictions, evaluation/ablation reports
models/             saved K-Means pipeline + best classifier (joblib)
src/                pipeline modules (config, data_collector, feature_engineer,
                    clustering, predictor, explainer, visualizer)
app/                Flask app, templates, static assets (incl. generated plots)
notebooks/          exploratory analysis
tests/              data checks (All-Star labels match real player-seasons)
```

## Tech stack

Flask · basketball_reference_web_scraper · pandas / numpy · scikit-learn · XGBoost · SHAP ·
matplotlib / seaborn · Bootstrap 5 (custom light theme)
