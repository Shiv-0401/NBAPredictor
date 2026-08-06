"""
config.py

Shared paths and constants used across the collection / feature / model
pipeline, so every module agrees on where things live and which seasons
are in scope without repeating literals everywhere.
"""

import os

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

RAW_DATA_DIR = os.path.join(PROJECT_ROOT, "data", "raw")
CLEANED_DATA_DIR = os.path.join(PROJECT_ROOT, "data", "cleaned")
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")

# Plots (elbow/silhouette, PCA clusters, ROC curves, feature importance)
# are written straight into the Flask app's static folder so templates
# can reference them directly, e.g. <img src="/static/img/pca_clusters.png">.
STATIC_IMG_DIR = os.path.join(PROJECT_ROOT, "app", "static", "img")

# NBA seasons are labeled by their starting year, e.g. "2015-16".
FIRST_SEASON_START_YEAR = 2015
LAST_SEASON_START_YEAR = 2025

# Temporal split used by predictor.py: train on everything through the
# 2021-22 season, test on 2022-23 onward, so evaluation never sees the
# future relative to training.
TRAIN_SEASON_CUTOFF = "2021-22"  # last season included in training
TEST_SEASON_START = "2022-23"    # first season included in testing


def season_label(start_year):
    """Convert a starting year (2015) to the NBA's "2015-16" season label."""
    return f"{start_year}-{str(start_year + 1)[-2:]}"


def all_season_labels():
    """Every season label in scope, e.g. ["2015-16", ..., "2024-25"]."""
    return [season_label(y) for y in range(FIRST_SEASON_START_YEAR, LAST_SEASON_START_YEAR)]


for _dir in (RAW_DATA_DIR, CLEANED_DATA_DIR, MODELS_DIR, STATIC_IMG_DIR):
    os.makedirs(_dir, exist_ok=True)
