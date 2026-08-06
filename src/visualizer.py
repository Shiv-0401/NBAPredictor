"""
visualizer.py

Standalone plots for the pipeline's results, saved straight into
app/static/img/ so Flask templates can reference them directly:

  * pca_clusters.png            — 2D PCA projection of player-seasons,
                                   colored by archetype
  * model_feature_importance.png — each model's own native feature
                                   importance (tree gain / |coefficient|)
                                   — a fast, model-native complement to
                                   explainer.py's slower SHAP-based view
  * roc_curves.png              — ROC curve for all 3 candidate models
                                   on the temporal test set
  * prediction_confidence.png   — distribution of predicted All-Star
                                   probability for the latest season,
                                   split by actual outcome where known

These are generated offline (after training), not per Flask request —
see the bottom of this file / README.md for the one-command pipeline run.
"""

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from src.config import CLEANED_DATA_DIR, STATIC_IMG_DIR
from src.clustering import CLUSTER_FEATURE_COLUMNS, load_cluster_pipeline
from src.predictor import load_best_model

DARK_BG = "#0f1117"
GRID_COLOR = "#3a3b4a"
TEXT_COLOR = "#c8c9d4"
TITLE_COLOR = "#f4f4f8"

ARCHETYPE_COLORS = {
    "Star Players": "#ff8a3d",
    "Elite Two-Way Players": "#3ddc84",
    "Role Players": "#5b8def",
    "Specialists": "#c77dff",
    "Bench Players": "#6c6f85",
}


def _style_axes(ax):
    ax.set_facecolor(DARK_BG)
    ax.tick_params(colors=TEXT_COLOR)
    for spine in ax.spines.values():
        spine.set_color(GRID_COLOR)
    ax.title.set_color(TITLE_COLOR)
    ax.xaxis.label.set_color(TEXT_COLOR)
    ax.yaxis.label.set_color(TEXT_COLOR)


def _new_dark_figure(figsize):
    fig, ax = plt.subplots(figsize=figsize)
    fig.patch.set_facecolor(DARK_BG)
    _style_axes(ax)
    return fig, ax


def plot_cluster_pca(labeled_df=None, pipeline=None):
    """2D PCA scatter of player-seasons, colored by archetype."""
    labeled_df = labeled_df if labeled_df is not None else pd.read_csv(
        os.path.join(CLEANED_DATA_DIR, "player_clusters.csv")
    )
    pipeline = pipeline or load_cluster_pipeline()

    X = labeled_df[CLUSTER_FEATURE_COLUMNS].fillna(0.0)
    X_scaled = pipeline["scaler"].transform(X)
    coords = PCA(n_components=2, random_state=42).fit_transform(X_scaled)

    fig, ax = _new_dark_figure((8, 6.5))
    for archetype, color in ARCHETYPE_COLORS.items():
        mask = labeled_df["archetype"] == archetype
        if mask.any():
            ax.scatter(coords[mask, 0], coords[mask, 1], s=14, alpha=0.7, color=color, label=archetype)

    ax.set_title("Player Archetypes (PCA projection)")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    legend = ax.legend(facecolor="#1a1c26", edgecolor=GRID_COLOR, fontsize=8, loc="best")
    for text in legend.get_texts():
        text.set_color(TITLE_COLOR)

    fig.tight_layout()
    out_path = os.path.join(STATIC_IMG_DIR, "pca_clusters.png")
    fig.savefig(out_path, dpi=140, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"[visualizer] saved -> {out_path}")
    return out_path


def plot_feature_importance(bundle=None):
    """
    Each model type exposes importance differently — tree models via
    `.feature_importances_`, the Logistic Regression pipeline via its
    coefficient magnitudes. Both are normalized to sum to 1 so they're
    comparable regardless of which model won.
    """
    bundle = bundle or load_best_model()
    model = bundle["model"]
    feature_names = bundle["feature_columns"] + bundle["archetype_columns"]

    if hasattr(model, "feature_importances_"):
        raw_importance = np.asarray(model.feature_importances_)
    elif hasattr(model, "named_steps"):  # Logistic Regression Pipeline
        raw_importance = np.abs(model.named_steps["clf"].coef_[0])
    else:
        raw_importance = np.abs(getattr(model, "coef_", np.zeros(len(feature_names)))[0])

    importance = pd.Series(raw_importance, index=feature_names)
    importance = (importance / importance.sum()).sort_values(ascending=True).tail(15)

    fig, ax = _new_dark_figure((8, 6))
    ax.barh(importance.index, importance.values, color="#5b8def")
    ax.set_title(f"Feature Importance — {bundle['model_name'].replace('_', ' ').title()}")
    fig.tight_layout()

    out_path = os.path.join(STATIC_IMG_DIR, "model_feature_importance.png")
    fig.savefig(out_path, dpi=140, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"[visualizer] saved -> {out_path}")
    return out_path


def plot_roc_curves(evaluation_report=None):
    """ROC curve comparison for all 3 candidate models on the test set."""
    if evaluation_report is None:
        report_path = os.path.join(CLEANED_DATA_DIR, "model_evaluation.json")
        with open(report_path, "r", encoding="utf-8") as f:
            evaluation_report = json.load(f)

    fig, ax = _new_dark_figure((7, 6))
    colors = {"logistic_regression": "#5b8def", "random_forest": "#3ddc84", "xgboost": "#ff8a3d"}

    for name, roc in evaluation_report["roc_curves"].items():
        auc = evaluation_report["results"][name]["auc_roc"]
        label = f"{name.replace('_', ' ').title()} (AUC={auc:.3f})"
        ax.plot(roc["fpr"], roc["tpr"], color=colors.get(name, "#c8c9d4"), linewidth=2, label=label)

    ax.plot([0, 1], [0, 1], linestyle="--", color=GRID_COLOR, linewidth=1, label="Random baseline")
    ax.set_title("ROC Curves — All-Star Prediction (temporal test set)")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    legend = ax.legend(facecolor="#1a1c26", edgecolor=GRID_COLOR, fontsize=8, loc="lower right")
    for text in legend.get_texts():
        text.set_color(TITLE_COLOR)

    fig.tight_layout()
    out_path = os.path.join(STATIC_IMG_DIR, "roc_curves.png")
    fig.savefig(out_path, dpi=140, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"[visualizer] saved -> {out_path}")
    return out_path


def plot_prediction_confidence(predictions_df=None, season=None):
    """
    Histogram of predicted All-Star probability for one season (defaults
    to the most recent), split by actual All-Star outcome for the
    seasons where that's already known.
    """
    predictions_df = predictions_df if predictions_df is not None else pd.read_csv(
        os.path.join(CLEANED_DATA_DIR, "all_star_predictions.csv")
    )
    season = season or predictions_df["SEASON"].max()
    season_df = predictions_df[predictions_df["SEASON"] == season]

    fig, ax = _new_dark_figure((8, 5))
    bins = np.linspace(0, 1, 21)
    ax.hist(
        season_df.loc[season_df["all_star"] == 0, "predicted_probability"],
        bins=bins, alpha=0.75, color="#5b8def", label="Not selected",
    )
    ax.hist(
        season_df.loc[season_df["all_star"] == 1, "predicted_probability"],
        bins=bins, alpha=0.85, color="#ff8a3d", label="All-Star",
    )
    ax.set_title(f"Prediction Confidence — {season}")
    ax.set_xlabel("Predicted All-Star Probability")
    ax.set_ylabel("Player count")
    legend = ax.legend(facecolor="#1a1c26", edgecolor=GRID_COLOR, fontsize=8)
    for text in legend.get_texts():
        text.set_color(TITLE_COLOR)

    fig.tight_layout()
    out_path = os.path.join(STATIC_IMG_DIR, "prediction_confidence.png")
    fig.savefig(out_path, dpi=140, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"[visualizer] saved -> {out_path}")
    return out_path


def build_all_visualizations():
    """Regenerate every static plot — the last step of the offline pipeline."""
    plot_cluster_pca()
    plot_feature_importance()
    plot_roc_curves()
    plot_prediction_confidence()


if __name__ == "__main__":
    build_all_visualizations()
