"""
predictor.py

Trains three classifiers — Logistic Regression, Random Forest, and
XGBoost — to predict All-Star selection from the engineered features
*plus* the K-Means archetype label (one-hot encoded), then picks the
best of the three by test-set AUC-ROC.

Evaluation uses a strict temporal split (config.TRAIN_SEASON_CUTOFF /
TEST_SEASON_START): the model only ever trains on seasons that precede
the seasons it's tested on, so its reported performance reflects
"could this have predicted next season's All-Stars", not a random
shuffle that leaks future information into training.

Outputs:
  models/best_model.joblib               — {"pipeline", "model_name", "feature_columns"}
  data/cleaned/model_evaluation.json      — metrics for all 3 models (+ which won)
  data/cleaned/all_star_predictions.csv   — predicted probability for every
                                             player-season, used by the
                                             Flask app's /leaderboard and
                                             player lookup without retraining
                                             per request.
"""

import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score, roc_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.config import CLEANED_DATA_DIR, MODELS_DIR
from src.feature_engineer import FEATURE_COLUMNS

TARGET_COLUMN = "all_star"
TRAIN_CUTOFF_YEAR = 2021   # inclusive — last season-start-year used in training
TEST_START_YEAR = 2022     # inclusive — first season-start-year used in testing


def _load_labeled_data():
    path = os.path.join(CLEANED_DATA_DIR, "player_clusters.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path} not found — run `python -m src.clustering` first (it depends on "
            "feature_engineer.py's output in turn)."
        )
    return pd.read_csv(path)


def build_design_matrix(df, archetype_columns=None, include_archetype=True):
    """
    Numeric features + (by default) one-hot encoded archetype.
    `archetype_columns` pins the test set (and any later single-row
    prediction) to the same dummy columns seen during training, in the
    same order — any archetype present in test but not train becomes
    all-zeros rather than shifting the column layout.

    `include_archetype=False` drops the archetype dummies entirely —
    used by run_ablation_study() to measure how much the clustering
    step is actually contributing to prediction quality.
    """
    numeric = df[FEATURE_COLUMNS].fillna(0.0)
    if not include_archetype:
        return numeric.reset_index(drop=True), []

    # dtype=int: pandas' default bool dummies choke downstream consumers
    # that expect numeric input (notably SHAP's tabular masker).
    archetype_dummies = pd.get_dummies(df["archetype"], prefix="archetype", dtype=int)
    if archetype_columns is not None:
        archetype_dummies = archetype_dummies.reindex(columns=archetype_columns, fill_value=0)

    X = pd.concat([numeric.reset_index(drop=True), archetype_dummies.reset_index(drop=True)], axis=1)
    return X, list(archetype_dummies.columns)


def temporal_train_test_split(df):
    """Split on SEASON_START_YEAR per config's train/test cutoff years."""
    train_df = df[df["SEASON_START_YEAR"] <= TRAIN_CUTOFF_YEAR].reset_index(drop=True)
    test_df = df[df["SEASON_START_YEAR"] >= TEST_START_YEAR].reset_index(drop=True)
    return train_df, test_df


def _evaluate(model, X_test, y_test):
    proba = model.predict_proba(X_test)[:, 1]
    preds = (proba >= 0.5).astype(int)
    fpr, tpr, _ = roc_curve(y_test, proba)
    metrics = {
        "auc_roc": round(float(roc_auc_score(y_test, proba)), 4),
        "f1": round(float(f1_score(y_test, preds, zero_division=0)), 4),
        "precision": round(float(precision_score(y_test, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, preds, zero_division=0)), 4),
    }
    roc_points = {"fpr": fpr.tolist(), "tpr": tpr.tolist()}
    return metrics, roc_points


def train_models(df=None, include_archetype=True):
    """
    Train all three classifiers on the temporal train split, evaluate on
    the temporal test split, and return
    (results_dict, roc_curves_dict, fitted_models_dict, X_test, y_test, archetype_columns)
    where results_dict maps model name -> metrics dict and
    fitted_models_dict maps model name -> fitted sklearn-style estimator
    (Logistic Regression is wrapped in a scaling Pipeline; the tree
    models aren't, since they don't need feature scaling).

    `include_archetype=False` trains on the numeric features only (no
    cluster archetype one-hot columns) — see run_ablation_study().
    """
    df = df if df is not None else _load_labeled_data()
    train_df, test_df = temporal_train_test_split(df)

    if train_df.empty or test_df.empty:
        raise ValueError(
            f"Temporal split produced an empty train or test set (train={len(train_df)}, "
            f"test={len(test_df)}) — check that data/cleaned/player_clusters.csv covers both "
            f"<= {TRAIN_CUTOFF_YEAR} and >= {TEST_START_YEAR}."
        )

    X_train, archetype_columns = build_design_matrix(train_df, include_archetype=include_archetype)
    X_test, _ = build_design_matrix(test_df, archetype_columns=archetype_columns, include_archetype=include_archetype)
    y_train, y_test = train_df[TARGET_COLUMN], test_df[TARGET_COLUMN]

    # All-Star selections are a small minority of player-seasons — weight
    # the minority class instead of resampling, so all training rows stay in play.
    pos, neg = int(y_train.sum()), int((y_train == 0).sum())
    scale_pos_weight = neg / max(pos, 1)

    models = {
        "logistic_regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
        ]),
        "random_forest": RandomForestClassifier(
            n_estimators=300, max_depth=8, class_weight="balanced", random_state=42, n_jobs=-1
        ),
        "xgboost": XGBClassifier(
            n_estimators=300, max_depth=4, learning_rate=0.05,
            scale_pos_weight=scale_pos_weight, eval_metric="logloss",
            random_state=42, n_jobs=-1,
        ),
    }

    results, roc_curves, fitted = {}, {}, {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        results[name], roc_curves[name] = _evaluate(model, X_test, y_test)
        fitted[name] = model
        print(f"[predictor] {name}: {results[name]}")

    return results, roc_curves, fitted, X_test, y_test, archetype_columns


def run_predictor(df=None):
    """
    Full training pipeline: train all 3 models, pick the best by AUC-ROC,
    save it + the evaluation report + predictions for every player-season
    in the dataset.
    """
    df = df if df is not None else _load_labeled_data()
    results, roc_curves, fitted, X_test, y_test, archetype_columns = train_models(df)

    best_name = max(results, key=lambda name: results[name]["auc_roc"])
    best_model = fitted[best_name]
    print(f"[predictor] best model: {best_name} (AUC-ROC={results[best_name]['auc_roc']})")

    os.makedirs(MODELS_DIR, exist_ok=True)
    model_path = os.path.join(MODELS_DIR, "best_model.joblib")
    joblib.dump(
        {
            "model": best_model,
            "model_name": best_name,
            "feature_columns": FEATURE_COLUMNS,
            "archetype_columns": archetype_columns,
        },
        model_path,
    )
    print(f"[predictor] saved best model -> {model_path}")

    report = {
        "results": results,
        "best_model": best_name,
        "train_seasons": f"<= {TRAIN_CUTOFF_YEAR}",
        "test_seasons": f">= {TEST_START_YEAR}",
        "roc_curves": roc_curves,  # one fpr/tpr series per model, for visualizer.py's comparison plot
    }
    report_path = os.path.join(CLEANED_DATA_DIR, "model_evaluation.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"[predictor] saved evaluation report -> {report_path}")

    _save_predictions_for_all_rows(df, best_model, archetype_columns)

    return report


def _save_predictions_for_all_rows(df, model, archetype_columns):
    """
    Score every player-season in `df` with the trained model and save
    predicted probabilities — this is what /leaderboard and player
    lookups in the Flask app read, so they don't need to retrain or
    reconstruct a design matrix per request.
    """
    X_all, _ = build_design_matrix(df, archetype_columns=archetype_columns)
    proba = model.predict_proba(X_all)[:, 1]

    predictions_df = df[["PLAYER_ID", "PLAYER_NAME", "SEASON", "SEASON_START_YEAR", "archetype", TARGET_COLUMN]].copy()
    predictions_df["predicted_probability"] = proba.round(4)

    out_path = os.path.join(CLEANED_DATA_DIR, "all_star_predictions.csv")
    predictions_df.to_csv(out_path, index=False)
    print(f"[predictor] saved {len(predictions_df)} predictions -> {out_path}")
    return predictions_df


def load_best_model():
    """Load the saved {"model", "model_name", "feature_columns", "archetype_columns"} bundle."""
    model_path = os.path.join(MODELS_DIR, "best_model.joblib")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"{model_path} not found — run `python -m src.predictor` first.")
    return joblib.load(model_path)


def predict_one(feature_row, archetype, bundle=None):
    """
    Predict All-Star probability for a single player-season.
    `feature_row` is a dict of FEATURE_COLUMNS values, `archetype` is
    the cluster archetype name from clustering.assign_archetype().
    Returns a probability in [0, 1].
    """
    bundle = bundle or load_best_model()
    row = dict(feature_row)
    df_row = pd.DataFrame([row])
    df_row["archetype"] = archetype
    X, _ = build_design_matrix(df_row, archetype_columns=bundle["archetype_columns"])
    return float(bundle["model"].predict_proba(X)[:, 1][0])


def run_ablation_study(df=None):
    """
    Quantify how much the K-Means archetype feature actually helps: train
    all 3 classifiers twice, once on numeric features alone and once with
    the archetype one-hot columns added, on the identical temporal split,
    and compare AUC-ROC/F1. Saves data/cleaned/ablation_study.json.
    """
    df = df if df is not None else _load_labeled_data()

    without_results, _, _, _, _, _ = train_models(df, include_archetype=False)
    with_results, _, _, _, _, _ = train_models(df, include_archetype=True)

    comparison = {}
    for name in without_results:
        auc_delta = with_results[name]["auc_roc"] - without_results[name]["auc_roc"]
        f1_delta = with_results[name]["f1"] - without_results[name]["f1"]
        comparison[name] = {
            "without_clustering": without_results[name],
            "with_clustering": with_results[name],
            "auc_roc_delta": round(auc_delta, 4),
            "f1_delta": round(f1_delta, 4),
        }
        print(f"[predictor] ablation/{name}: AUC-ROC {without_results[name]['auc_roc']} -> "
              f"{with_results[name]['auc_roc']} ({auc_delta:+.4f})")

    report_path = os.path.join(CLEANED_DATA_DIR, "ablation_study.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(comparison, f, indent=2)
    print(f"[predictor] saved ablation study -> {report_path}")

    return comparison


if __name__ == "__main__":
    run_predictor()
    run_ablation_study()
