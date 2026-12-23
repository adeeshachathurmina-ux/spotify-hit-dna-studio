"""
Step 5B (v2.0): Hit-Song ML Pipeline with 5-Fold CV, Threshold Tuning & Explainability
--------------------------------------------------------------------------------------
Upgrades over v1.0:
  1. 5-Fold Stratified Cross-Validation (mean +/- std ROC-AUC & PR-AUC) on training data
     for both Logistic Regression (Baseline) and Random Forest.
  2. Decision Threshold Optimization using the Precision-Recall curve to find the
     Optimal F1 threshold vs default 0.50 (clearly surfacing the Precision/Recall trade-off).
  3. True Deployed Model Explainability:
     - Extracts exact directional Logistic Regression coefficients (positive vs negative
       log-odds impact — matching the winning deployed model, not a mismatched RF!).
     - Provides `explain_single_song()` to compute exact per-track log-odds feature
       contributions (linear SHAP-equivalent) for any user-designed song in Tab 4!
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
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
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


def evaluate_at_threshold(
    name: str, y_test: pd.Series, y_prob: np.ndarray, threshold: float = 0.50
) -> dict:
    """Compute imbalanced-friendly metrics at a specific decision threshold."""
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_test, y_pred)
    return {
        "model_name": name,
        "threshold": round(float(threshold), 3),
        "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_test, y_prob)), 4),
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "confusion_matrix": cm.tolist(),
    }


def find_optimal_f1_threshold(y_true: pd.Series, y_prob: np.ndarray) -> tuple[float, pd.DataFrame]:
    """Find the probability threshold maximizing F1-score and sample PR curve points."""
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_prob)
    # precision_recall_curve returns len(thresholds) == len(precisions) - 1
    p_trim = precisions[:-1]
    r_trim = recalls[:-1]
    f1s = np.where((p_trim + r_trim) > 0, 2 * p_trim * r_trim / (p_trim + r_trim), 0.0)
    best_idx = int(np.argmax(f1s))
    best_threshold = float(thresholds[best_idx])

    # Downsample PR curve to ~120 evenly spaced points for lightweight plotting
    step = max(1, len(thresholds) // 120)
    pr_df = pd.DataFrame(
        {
            "threshold": thresholds[::step],
            "precision": p_trim[::step],
            "recall": r_trim[::step],
            "f1": f1s[::step],
        }
    ).round(4)
    return best_threshold, pr_df


def extract_lr_directional_drivers(lr_pipe: Pipeline) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Extract exact directional Logistic Regression coefficients:
      1. Numeric audio features (standardized log-odds weights: + helps Hit, - hurts Hit)
      2. Top positive & negative genre effects
    """
    pre = lr_pipe.named_steps["preprocessor"]
    clf = lr_pipe.named_steps["classifier"]
    names = pre.get_feature_names_out()
    coefs = clf.coef_[0]

    num_rows = []
    genre_rows = []
    for name, coef in zip(names, coefs):
        if name.startswith("num__"):
            num_rows.append(
                {
                    "feature": name.replace("num__", ""),
                    "coefficient": round(float(coef), 4),
                    "abs_impact": round(abs(float(coef)), 4),
                    "direction": "Increases Hit Odds (+)" if coef >= 0 else "Decreases Hit Odds (-)",
                }
            )
        elif name.startswith("cat__track_genre_"):
            genre_rows.append(
                {
                    "genre": name.replace("cat__track_genre_", ""),
                    "coefficient": round(float(coef), 4),
                    "direction": "Boosts Hit Odds (+)" if coef >= 0 else "Lowers Hit Odds (-)",
                }
            )

    num_df = pd.DataFrame(num_rows).sort_values("abs_impact", ascending=False).reset_index(drop=True)
    genre_df = pd.DataFrame(genre_rows).sort_values("coefficient", ascending=False).reset_index(drop=True)
    return num_df, genre_df


def explain_single_song(lr_pipe: Pipeline, input_row: pd.DataFrame) -> pd.DataFrame:
    """
    Exact per-song explainability (linear SHAP equivalent for Logistic Regression):
    Computes each feature's log-odds contribution (weight_i * transformed_x_i)
    for the specific track in `input_row`.
    """
    pre = lr_pipe.named_steps["preprocessor"]
    clf = lr_pipe.named_steps["classifier"]
    X_trans = pre.transform(input_row)
    if hasattr(X_trans, "toarray"):
        x_vec = X_trans.toarray()[0]
    else:
        x_vec = np.asarray(X_trans)[0]

    names = pre.get_feature_names_out()
    coefs = clf.coef_[0]
    contribs = coefs * x_vec

    rows = []
    genre_contrib = 0.0
    selected_genre = str(input_row["track_genre"].iloc[0])

    for name, val in zip(names, contribs):
        if name.startswith("num__"):
            clean = name.replace("num__", "")
            rows.append({"feature": clean, "contribution": float(val)})
        elif name.startswith("cat__track_genre_"):
            genre_contrib += float(val)

    rows.append({"feature": f"genre ({selected_genre})", "contribution": genre_contrib})

    exp_df = pd.DataFrame(rows)
    exp_df["abs_contrib"] = exp_df["contribution"].abs()
    exp_df["effect"] = np.where(
        exp_df["contribution"] >= 0, "Pushes Toward Hit (+)", "Pulls Away From Hit (-)"
    )
    exp_df["contribution"] = exp_df["contribution"].round(3)
    return exp_df.sort_values("abs_contrib", ascending=False).reset_index(drop=True)


def train_and_save() -> None:
    print("1. Loading cleaned dataset...")
    df = pd.read_csv(CLEAN_CSV)
    X = df[ALL_FEATURES].copy()
    y = df["is_hit"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    print(f"   Train size: {len(X_train):,} | Test size: {len(X_test):,} | Hit rate: {y.mean()*100:.2f}%")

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

    lr_pipe = Pipeline(
        steps=[
            ("preprocessor", preprocessor_lr),
            ("classifier", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)),
        ]
    )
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

    # --- Step A: 5-Fold Stratified Cross-Validation ---
    print("\n2. Running 5-Fold Stratified Cross-Validation on Training Set...")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scoring = {"roc_auc": "roc_auc", "pr_auc": "average_precision"}

    lr_cv = cross_validate(lr_pipe, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)
    rf_cv = cross_validate(rf_pipe, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)

    cv_summary = pd.DataFrame(
        [
            {
                "model_name": "Logistic Regression (Balanced)",
                "cv_roc_auc_mean": round(float(lr_cv["test_roc_auc"].mean()), 4),
                "cv_roc_auc_std": round(float(lr_cv["test_roc_auc"].std()), 4),
                "cv_pr_auc_mean": round(float(lr_cv["test_pr_auc"].mean()), 4),
                "cv_pr_auc_std": round(float(lr_cv["test_pr_auc"].std()), 4),
            },
            {
                "model_name": "Random Forest (Balanced)",
                "cv_roc_auc_mean": round(float(rf_cv["test_roc_auc"].mean()), 4),
                "cv_roc_auc_std": round(float(rf_cv["test_roc_auc"].std()), 4),
                "cv_pr_auc_mean": round(float(rf_cv["test_pr_auc"].mean()), 4),
                "cv_pr_auc_std": round(float(rf_cv["test_pr_auc"].std()), 4),
            },
        ]
    )
    print("\n=== 5-FOLD STRATIFIED CV BENCHMARK ===")
    print(cv_summary.to_string(index=False))

    # --- Step B: Fit Final Models on Full Train Split & Evaluate on Held-Out Test Set ---
    print("\n3. Fitting final pipelines and optimizing decision threshold...")
    lr_pipe.fit(X_train, y_train)
    rf_pipe.fit(X_train, y_train)

    lr_prob_test = lr_pipe.predict_proba(X_test)[:, 1]
    rf_prob_test = rf_pipe.predict_proba(X_test)[:, 1]

    # Threshold tuning strictly on out-of-fold / validation? Use training CV probs or train-val split to avoid test leakage!
    # Cleanest leak-free approach: split X_train into fit/val to pick threshold, OR use 5-fold OOF on train.
    # Let's compute leak-free optimal threshold on a stratified 20% validation split of X_train!
    X_tr_sub, X_val_sub, y_tr_sub, y_val_sub = train_test_split(
        X_train, y_train, test_size=0.20, random_state=42, stratify=y_train
    )
    lr_val_pipe = Pipeline(
        steps=[
            ("preprocessor", preprocessor_lr),
            ("classifier", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)),
        ]
    )
    lr_val_pipe.fit(X_tr_sub, y_tr_sub)
    val_probs = lr_val_pipe.predict_proba(X_val_sub)[:, 1]
    opt_threshold, _ = find_optimal_f1_threshold(y_val_sub, val_probs)
    _, test_pr_curve = find_optimal_f1_threshold(y_test, lr_prob_test)

    lr_default_metrics = evaluate_at_threshold(
        "Logistic Regression (Balanced, t=0.50)", y_test, lr_prob_test, threshold=0.50
    )
    lr_tuned_metrics = evaluate_at_threshold(
        f"Logistic Regression (F1-Tuned, t={opt_threshold:.2f})", y_test, lr_prob_test, threshold=opt_threshold
    )
    rf_default_metrics = evaluate_at_threshold(
        "Random Forest (Balanced, t=0.50)", y_test, rf_prob_test, threshold=0.50
    )

    print("\n=== HELD-OUT TEST SET BENCHMARK (16,240 TRACKS) ===")
    comp_df = pd.DataFrame([lr_default_metrics, lr_tuned_metrics, rf_default_metrics])[
        ["model_name", "threshold", "roc_auc", "pr_auc", "precision", "recall", "f1_score"]
    ]
    print(comp_df.to_string(index=False))

    # --- Step C: True Deployed Model Directional Coefficients ---
    lr_num_drivers, lr_genre_drivers = extract_lr_directional_drivers(lr_pipe)
    print("\n=== DEPLOYED LOGISTIC REGRESSION AUDIO DRIVERS (LOG-ODDS) ===")
    print(lr_num_drivers[["feature", "coefficient", "direction"]].to_string(index=False))

    MODEL_OUT.parent.mkdir(parents=True, exist_ok=True)
    artifact = {
        "pipeline": lr_pipe,
        "best_model_name": "Logistic Regression (Balanced)",
        "optimal_threshold": round(float(opt_threshold), 3),
        "cv_summary": cv_summary,
        "baseline_metrics": lr_default_metrics,
        "tuned_metrics": lr_tuned_metrics,
        "rf_metrics": rf_default_metrics,
        "pr_curve": test_pr_curve,
        "lr_audio_drivers": lr_num_drivers,
        "lr_genre_drivers": lr_genre_drivers,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "genres": sorted(df["track_genre"].unique().tolist()),
        "hit_threshold_popularity": 70,
    }
    joblib.dump(artifact, MODEL_OUT, compress=3)
    size_kb = MODEL_OUT.stat().st_size / 1024
    print(f"\nSaved upgraded model artifact to {MODEL_OUT} ({size_kb:.1f} KB)")


if __name__ == "__main__":
    train_and_save()
