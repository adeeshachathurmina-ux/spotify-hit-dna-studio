"""
Step 5B: Hit-Song Potential ML Classifier (Baseline vs Random Forest)
-------------------------------------------------------------------
Trains and evaluates two classifiers on the imbalanced Spotify dataset
(only ~3.71% of tracks have popularity >= 70):
  1. Baseline: Logistic Regression (class_weight='balanced')
  2. Main Model: Random Forest Classifier (class_weight='balanced')

Uses a leak-free scikit-learn Pipeline + ColumnTransformer, evaluates with
ROC-AUC, PR-AUC, Precision, Recall, and F1-Score, extracts readable Feature
Importances, and saves a compact compressed artifact to models/hit_predictor.joblib.
"""

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CLEAN_CSV = PROJECT_ROOT / "data" / "processed" / "spotify_clean.csv"
MODEL_OUT = PROJECT_ROOT / "models" / "hit_predictor.joblib"

NUMERIC_FEATURES = [
    "danceability",
    "energy",
    "valence",
    "acousticness",
    "instrumentalness",
    "speechiness",
    "liveness",
    "loudness",
    "tempo",
    "duration_min",
    "explicit",
]
CATEGORICAL_FEATURES = ["track_genre"]
ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def evaluate_model(name: str, pipe: Pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    """Compute imbalanced-friendly classification metrics."""
    y_prob = pipe.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= 0.5).astype(int)
    cm = confusion_matrix(y_test, y_pred)

    return {
        "model_name": name,
        "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_test, y_prob)), 4),
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "confusion_matrix": cm.tolist(),
    }


def extract_grouped_feature_importance(rf_pipe: Pipeline) -> pd.DataFrame:
    """Aggregate one-hot genre importances back into a single 'track_genre' importance."""
    pre = rf_pipe.named_steps["preprocessor"]
    clf = rf_pipe.named_steps["classifier"]
    raw_names = pre.get_feature_names_out()
    importances = clf.feature_importances_

    grouped: dict[str, float] = {}
    for feat_name, imp in zip(raw_names, importances):
        if feat_name.startswith("num__"):
            clean_name = feat_name.replace("num__", "")
            grouped[clean_name] = grouped.get(clean_name, 0.0) + float(imp)
        elif feat_name.startswith("cat__track_genre_"):
            grouped["track_genre"] = grouped.get("track_genre", 0.0) + float(imp)
        else:
            grouped[feat_name] = grouped.get(feat_name, 0.0) + float(imp)

    imp_df = (
        pd.DataFrame({"feature": list(grouped.keys()), "importance": list(grouped.values())})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )
    imp_df["importance_pct"] = (imp_df["importance"] * 100).round(2)
    return imp_df


def train_and_save() -> None:
    print("1. Loading cleaned dataset...")
    df = pd.read_csv(CLEAN_CSV)
    X = df[ALL_FEATURES].copy()
    y = df["is_hit"].astype(int)

    # Stratified split keeps the exact ~3.71% Hit Song ratio in both train & test sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    print(f"   Train size: {len(X_train):,} | Test size: {len(X_test):,} | Hit rate: {y.mean()*100:.2f}%")

    # Shared leak-free preprocessor
    preprocessor_lr = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )
    preprocessor_rf = ColumnTransformer(
        transformers=[
            ("num", "passthrough", NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )

    # --- Model 1: Baseline Logistic Regression ---
    print("\n2. Training Baseline Model (Logistic Regression)...")
    lr_pipe = Pipeline(
        steps=[
            ("preprocessor", preprocessor_lr),
            ("classifier", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)),
        ]
    )
    lr_pipe.fit(X_train, y_train)
    lr_metrics = evaluate_model("Logistic Regression (Baseline)", lr_pipe, X_test, y_test)

    # --- Model 2: Main Model Random Forest ---
    print("3. Training Main Model (Random Forest Classifier)...")
    rf_pipe = Pipeline(
        steps=[
            ("preprocessor", preprocessor_rf),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=120,
                    max_depth=16,
                    min_samples_leaf=5,
                    class_weight="balanced",
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    rf_pipe.fit(X_train, y_train)
    rf_metrics = evaluate_model("Random Forest (Balanced)", rf_pipe, X_test, y_test)

    # --- Print Model Comparison ---
    print("\n=== MODEL COMPARISON (TEST SET) ===")
    comp_df = pd.DataFrame([lr_metrics, rf_metrics])[
        ["model_name", "roc_auc", "pr_auc", "precision", "recall", "f1_score"]
    ]
    print(comp_df.to_string(index=False))

    # --- Feature Importances ---
    imp_df = extract_grouped_feature_importance(rf_pipe)
    print("\n=== TOP FEATURES DRIVING HIT-SONG POTENTIAL ===")
    print(imp_df[["feature", "importance_pct"]].to_string(index=False))

    # Pick the better model by ROC-AUC (Random Forest vs Logistic Regression)
    best_pipe = rf_pipe if rf_metrics["roc_auc"] >= lr_metrics["roc_auc"] else lr_pipe
    best_name = rf_metrics["model_name"] if rf_metrics["roc_auc"] >= lr_metrics["roc_auc"] else lr_metrics["model_name"]

    MODEL_OUT.parent.mkdir(parents=True, exist_ok=True)
    artifact = {
        "pipeline": best_pipe,
        "best_model_name": best_name,
        "baseline_metrics": lr_metrics,
        "rf_metrics": rf_metrics,
        "feature_importance": imp_df,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "genres": sorted(df["track_genre"].unique().tolist()),
        "hit_threshold_popularity": 70,
    }
    joblib.dump(artifact, MODEL_OUT, compress=3)
    size_mb = MODEL_OUT.stat().st_size / (1024 * 1024)
    print(f"\nSaved best model ({best_name}) to {MODEL_OUT} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    train_and_save()
