"""
explainer.py

Explains the trained All-Star predictor with SHAP (SHapley Additive
exPlanations): which features push a given prediction up or down, and
by how much.

Uses `shap.Explainer` against the model's predict_proba (class-1
probability), which works generically whichever of Logistic Regression /
Random Forest / XGBoost predictor.py picked as "best" — no need to
special-case the SHAP explainer type per model.

Two entry points:
  * build_global_importance_plot() — run once after training, saves a
    mean(|SHAP value|) bar chart to app/static/img/ for the /clusters
    and leaderboard pages' "how does this model think" context.
  * explain_player() — run per request from the Flask app, returns the
    top contributing features for one player-season as plain data
    (feature name, SHAP value, direction) so results.html can render
    them as bars without generating a fresh image per request.
"""

import json
import os

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from src.chart_style import AMBER, SITE_STYLE
from src.config import CLEANED_DATA_DIR, MODELS_DIR, STATIC_IMG_DIR
from src.predictor import build_design_matrix, load_best_model

BACKGROUND_SAMPLE_SIZE = 100
TOP_N_FEATURES = 8


def _load_labeled_data():
    path = os.path.join(CLEANED_DATA_DIR, "player_clusters.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found — run the clustering step first.")
    return pd.read_csv(path)


def _predict_proba_class1(model):
    """Wrap a fitted model's predict_proba so SHAP sees a single scalar output per row."""
    def _predict(X):
        return model.predict_proba(X)[:, 1]
    return _predict


def build_explainer(bundle=None, background_df=None):
    """
    Build a SHAP Explainer for the saved best model, backed by a small
    random sample of real player-seasons as the background distribution.
    Returns (explainer, feature_names).
    """
    bundle = bundle or load_best_model()
    background_df = background_df if background_df is not None else _load_labeled_data()

    background_sample = background_df.sample(
        n=min(BACKGROUND_SAMPLE_SIZE, len(background_df)), random_state=42
    )
    X_background, _ = build_design_matrix(background_sample, archetype_columns=bundle["archetype_columns"])

    explainer = shap.Explainer(_predict_proba_class1(bundle["model"]), X_background)
    return explainer, list(X_background.columns)


def build_global_importance_plot(bundle=None, background_df=None, sample_size=300):
    """
    Compute SHAP values over a sample of player-seasons and save:
      - a mean |SHAP value| bar chart (the model's overall "what matters
        most for predicting All-Star selection" view)
      - the same numbers as data/cleaned/shap_global_importance.json,
        so the Flask app can show "the model's top feature is X" on the
        landing page without recomputing SHAP values live on a request
        (a full permutation-explainer pass over even a modest sample is
        tens of seconds — fine to pay once here, not on every page load).
    """
    bundle = bundle or load_best_model()
    background_df = background_df if background_df is not None else _load_labeled_data()
    explainer, feature_names = build_explainer(bundle, background_df)

    sample_df = background_df.sample(n=min(sample_size, len(background_df)), random_state=7)
    X_sample, _ = build_design_matrix(sample_df, archetype_columns=bundle["archetype_columns"])

    shap_values = explainer(X_sample)
    mean_abs_shap = np.abs(shap_values.values).mean(axis=0)

    importance = pd.Series(mean_abs_shap, index=feature_names).sort_values(ascending=False)

    json_path = os.path.join(CLEANED_DATA_DIR, "shap_global_importance.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "importance": {name: round(float(val), 6) for name, val in importance.items()},
                "top_feature": importance.index[0],
            },
            f, indent=2,
        )
    print(f"[explainer] saved global SHAP importance values -> {json_path}")

    return _plot_global_importance(importance)


def _plot_global_importance(importance):
    """Bar chart of the top-15 mean |SHAP| features, in the site palette."""
    plot_importance = importance.sort_values(ascending=True).tail(15)
    with plt.style.context(SITE_STYLE):
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.barh(plot_importance.index, plot_importance.values, color=AMBER)
        ax.grid(axis="y", visible=False)
        ax.set_title("What Drives the All-Star Prediction (mean |SHAP value|)")
        fig.tight_layout()

    out_path = os.path.join(STATIC_IMG_DIR, "shap_feature_importance.png")
    fig.savefig(out_path, dpi=140, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"[explainer] saved global SHAP importance plot -> {out_path}")
    return out_path


def explain_player(feature_row, archetype, bundle=None, explainer_bundle=None):
    """
    Explain one player-season's prediction. `feature_row` is a dict of
    FEATURE_COLUMNS values, `archetype` is its cluster archetype name.

    Returns:
        {
            "probability": float,
            "contributions": [
                {"feature": str, "shap_value": float, "direction": "up" | "down"},
                ...  # top TOP_N_FEATURES by |shap_value|, most impactful first
            ],
        }
    """
    bundle = bundle or load_best_model()
    explainer, feature_names = explainer_bundle or build_explainer(bundle)

    row_df = pd.DataFrame([dict(feature_row)])
    row_df["archetype"] = archetype
    X_row, _ = build_design_matrix(row_df, archetype_columns=bundle["archetype_columns"])

    shap_values = explainer(X_row)
    values = shap_values.values[0]
    probability = float(bundle["model"].predict_proba(X_row)[:, 1][0])

    contributions = sorted(
        (
            {"feature": name, "shap_value": round(float(val), 4), "direction": "up" if val >= 0 else "down"}
            for name, val in zip(feature_names, values)
        ),
        key=lambda c: abs(c["shap_value"]),
        reverse=True,
    )[:TOP_N_FEATURES]

    return {"probability": round(probability, 4), "contributions": contributions}


if __name__ == "__main__":
    build_global_importance_plot()
