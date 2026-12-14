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
   (nba_api)             (feature matrix)      (K-Means)         (XGBoost/RF/LR)      (SHAP + plots)
```

### 1. Data collection (`src/data_collector.py`)

Pulls, for every season 2015–16 through 2024–25, via
[`nba_api`](https://github.com/swar/nba_api) (an unofficial wrapper
around stats.nba.com):

- **Per-game stats** — `LeagueDashPlayerStats` (Base)
- **Advanced stats** — `LeagueDashPlayerStats` (Advanced): true shooting
  %, usage rate, PIE, net rating
- **Career totals** — `PlayerCareerStats`, one call per player

All three are saved to `data/raw/` as both JSON and CSV.

**All-Star labels are the one thing nba_api doesn't expose in bulk** —
there's no "give me every All-Star roster since 2015" endpoint. Rather
than fake that data source, `data_collector.py` ships a manually
curated reference table (`_ALL_STAR_SELECTIONS` in that file, written
out to `data/raw/all_star_selections.csv`) assembled from public
All-Star rosters. **Review it against Basketball-Reference before
using this for anything beyond a demo** — it's best-effort, not
authoritative.

A full pull is several hundred stats.nba.com requests and is rate-limit
sensitive — run it once, offline, not on every app boot.

### 2. Feature engineering (`src/feature_engineer.py`)

Builds one row per player-season with:

| Feature | Source |
|---|---|
| GP, PTS, REB, AST, STL, BLK | nba_api Base per-game stats |
| TS%, USG% | nba_api Advanced dashboard (the league's own numbers) |
| PER, Win Shares, BPM, VORP | **approximated** — see below |

**Why "approximated"?** PER, Win Shares, BPM, and VORP are Basketball-
Reference proprietary metrics computed with league-average and pace
adjustments that aren't reproducible from nba_api's box-score-level
data alone. Rather than silently present numbers that look official but
aren't, `feature_engineer.py` computes clearly labeled approximations
from box score totals (a Game-Score-style linear combination, season-
normalized so league-average PER ≈ 15, with BPM/VORP derived from that
using the same structural formula Basketball-Reference publishes for
VORP). They're internally consistent — good for ranking/clustering
within this dataset — but **will not match published Basketball-
Reference values**. Swap in a real scrape of those figures if you need
that.

### 3. Clustering (`src/clustering.py`)

K-Means over the standardized feature set, with K chosen by maximizing
**silhouette score** across K=2..8 (the elbow curve is also saved for a
visual sanity check: `app/static/img/cluster_elbow.png`).

Clusters are named by ranking their centroids — not by arbitrary
cluster index — on overall impact, defensive contribution, and stat
"peakiness" (how much one stat dominates a cluster's profile):

- **Star Players** — highest overall impact composite
- **Elite Two-Way Players** — strong on both ends (steals + blocks)
- **Role Players** — the remaining mid-tier cluster
- **Specialists** — narrow, spiky skill profile
- **Bench Players** — lowest overall impact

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

### 5. Does clustering actually help? (ablation study)

`predictor.run_ablation_study()` (run automatically as part of
`python -m src.predictor`) trains all three models twice on the
*identical* temporal split — once on numeric features alone, once with
the archetype one-hot columns added — and diffs AUC-ROC/F1 between the
two. Results are saved to `data/cleaned/ablation_study.json`:

```json
{
  "xgboost": {
    "without_clustering": {"auc_roc": 0.xx, "f1": 0.xx, ...},
    "with_clustering":    {"auc_roc": 0.xx, "f1": 0.xx, ...},
    "auc_roc_delta": 0.0x,
    "f1_delta": 0.0x
  },
  "random_forest": { ... },
  "logistic_regression": { ... }
}
```

Run the pipeline against your own pulled data and read the actual
deltas from that file — they aren't hardcoded here, since they depend
on which seasons/players you've collected. The intuition for *why*
clustering should help at all: raw box score stats conflate "plays a
lot of minutes because they're good" with "plays a lot of minutes
because their team is thin at the position" — the archetype label gives
the model a coarse prior on *role* that the counting stats alone don't
fully capture, particularly for players near the All-Star bubble.

### 6. Explainability (`src/explainer.py`)

SHAP (`shap.Explainer` against `predict_proba`, so it works generically
regardless of which of the 3 models won) explains:

- **Global**: mean(|SHAP value|) across a sample of players →
  `app/static/img/shap_feature_importance.png`
- **Per-player**: top contributing features for one prediction, shown
  as directional bars on the player's results page — computed live per
  request (fast: background sample of 100 rows, one row to explain).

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

# Offline pipeline — run once (data collection is the slow step: several
# hundred rate-limited requests against stats.nba.com).
python -m src.data_collector
python -m src.feature_engineer
python -m src.clustering
python -m src.predictor           # also runs the ablation study
python -m src.explainer
python -m src.visualizer

# Web app
python app/app.py                 # http://localhost:5002
```

## Project layout

```
data/raw/          scraped nba_api output (JSON + CSV) + the curated All-Star reference table
data/cleaned/       engineered features, cluster labels, predictions, evaluation/ablation reports
models/             saved K-Means pipeline + best classifier (joblib)
src/                pipeline modules (config, data_collector, feature_engineer,
                    clustering, predictor, explainer, visualizer)
app/                Flask app, templates, static assets (incl. generated plots)
notebooks/          exploratory analysis
```

## Tech stack

Flask · nba_api · pandas / numpy · scikit-learn · XGBoost · SHAP ·
matplotlib / seaborn · Bootstrap 5 (custom light theme)
