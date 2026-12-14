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

# Site palette (app/static/css/style.css) so charts match the web app:
# cream paper, navy ink, red / maple / navy series.
CREAM = "#F6F1E7"
MAPLE = "#D9A66B"
NAVY = "#0E2240"
RED = "#C8102E"
SURFACE = "#FFFFFF"
BORDER = "#E2D9C8"
MUTED = "#5E6472"
PROB_LOW = "#8A94A6"

SITE_STYLE = {
    "figure.facecolor": CREAM,
    "savefig.facecolor": CREAM,
    "axes.facecolor": CREAM,
    "axes.edgecolor": NAVY,
    "axes.labelcolor": NAVY,
    "axes.titlecolor": NAVY,
    "axes.titleweight": "bold",
    "axes.titlesize": 12,
    "axes.titlelocation": "left",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": BORDER,
    "grid.linewidth": 0.8,
    "axes.axisbelow": True,
    "axes.prop_cycle": matplotlib.cycler(color=[RED, NAVY, MAPLE, PROB_LOW, MUTED]),
    "text.color": NAVY,
    "xtick.color": NAVY,
    "ytick.color": NAVY,
    "legend.facecolor": SURFACE,
    "legend.edgecolor": BORDER,
    "legend.labelcolor": NAVY,
    "legend.fontsize": 8,
    "legend.framealpha": 1.0,
}

ARCHETYPE_COLORS = {
    "Star Players": RED,
    "Elite Two-Way Players": NAVY,
    "Role Players": MAPLE,
    "Specialists": PROB_LOW,
    "Bench Players": MUTED,
}


def _new_figure(figsize):
    """Call inside `plt.style.context(SITE_STYLE)` so legends/ticks pick it up too."""
    return plt.subplots(figsize=figsize)


def _save(fig, filename):
    fig.tight_layout()
    out_path = os.path.join(STATIC_IMG_DIR, filename)
    fig.savefig(out_path, dpi=140, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"[visualizer] saved -> {out_path}")
    return out_path


def plot_cluster_pca(labeled_df=None, pipeline=None):
    """2D PCA scatter of player-seasons, colored by archetype."""
    labeled_df = labeled_df if labeled_df is not None else pd.read_csv(
        os.path.join(CLEANED_DATA_DIR, "player_clusters.csv")
    )
    pipeline = pipeline or load_cluster_pipeline()

    X = labeled_df[CLUSTER_FEATURE_COLUMNS].fillna(0.0)
    X_scaled = pipeline["scaler"].transform(X)
    coords = PCA(n_components=2, random_state=42).fit_transform(X_scaled)

    with plt.style.context(SITE_STYLE):
        fig, ax = _new_figure((8, 6.5))
        for archetype, color in ARCHETYPE_COLORS.items():
            mask = labeled_df["archetype"] == archetype
            if mask.any():
                ax.scatter(
                    coords[mask, 0], coords[mask, 1], s=16, alpha=0.75,
                    color=color, edgecolors=CREAM, linewidths=0.3, label=archetype,
                )

        ax.set_title("Player Archetypes (PCA projection)")
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        ax.legend(loc="best", markerscale=1.6)
        return _save(fig, "pca_clusters.png")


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

    with plt.style.context(SITE_STYLE):
        fig, ax = _new_figure((8, 6))
        ax.barh(importance.index, importance.values, color=NAVY)
        ax.grid(axis="y", visible=False)
        ax.set_title(f"Feature Importance — {bundle['model_name'].replace('_', ' ').title()}")
        return _save(fig, "model_feature_importance.png")


def plot_roc_curves(evaluation_report=None):
    """ROC curve comparison for all 3 candidate models on the test set."""
    if evaluation_report is None:
        report_path = os.path.join(CLEANED_DATA_DIR, "model_evaluation.json")
        with open(report_path, "r", encoding="utf-8") as f:
            evaluation_report = json.load(f)

    colors = {"logistic_regression": MAPLE, "random_forest": NAVY, "xgboost": RED}

    with plt.style.context(SITE_STYLE):
        fig, ax = _new_figure((7, 6))
        for name, roc in evaluation_report["roc_curves"].items():
            auc = evaluation_report["results"][name]["auc_roc"]
            label = f"{name.replace('_', ' ').title()} (AUC={auc:.3f})"
            ax.plot(roc["fpr"], roc["tpr"], color=colors.get(name, MUTED), linewidth=2, label=label)

        ax.plot([0, 1], [0, 1], linestyle="--", color=MUTED, linewidth=1, label="Random baseline")
        ax.set_title("ROC Curves — All-Star Prediction (temporal test set)")
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.legend(loc="lower right")
        return _save(fig, "roc_curves.png")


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

    bins = np.linspace(0, 1, 21)
    with plt.style.context(SITE_STYLE):
        fig, ax = _new_figure((8, 5))
        ax.hist(
            season_df.loc[season_df["all_star"] == 0, "predicted_probability"],
            bins=bins, color=NAVY, edgecolor=CREAM, label="Not selected",
        )
        ax.hist(
            season_df.loc[season_df["all_star"] == 1, "predicted_probability"],
            bins=bins, alpha=0.9, color=RED, edgecolor=CREAM, label="All-Star",
        )
        ax.set_title(f"Prediction Confidence — {season}")
        ax.set_xlabel("Predicted All-Star Probability")
        ax.set_ylabel("Player count")
        ax.legend()
        return _save(fig, "prediction_confidence.png")


def build_all_visualizations():
    """Regenerate every static plot — the last step of the offline pipeline."""
    plot_cluster_pca()
    plot_feature_importance()
    plot_roc_curves()
    plot_prediction_confidence()


if __name__ == "__main__":
    build_all_visualizations()
