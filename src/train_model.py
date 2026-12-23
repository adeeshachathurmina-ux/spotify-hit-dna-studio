"""
Step 4: Simple Hit-Song Predictor (Logistic Regression)
-------------------------------------------------------
Uses an 80/20 stratified train/test split and a clean Scikit-Learn Pipeline
(StandardScaler + OneHotEncoder + LogisticRegression) to predict whether a song
has Hit Potential (popularity >= 70).
"""

from pathlib import Path
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_score, recall_score, roc_auc_score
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


def train_hit_predictor() -> None:
    # 1. Load cleaned dataset
    df = pd.read_csv(CLEAN_CSV)
    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df["is_hit"].astype(int)

    # 2. Split 80% for training and 20% for testing (stratify keeps 3.7% hit ratio equal)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    # 3. Build preprocessing + Logistic Regression pipeline
    # class_weight='balanced' helps because only 3.71% of tracks are Hit songs
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )
    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)),
        ]
    )

    # 4. Train and evaluate on the unseen 20% test set
    model.fit(X_train, y_train)
    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= 0.50).astype(int)

    metrics = {
        "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 3),
        "recall": round(float(recall_score(y_test, y_pred)), 3),
        "precision": round(float(precision_score(y_test, y_pred)), 3),
    }

    # 5. Save the trained pipeline and metadata for our Streamlit app
    MODEL_OUT.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "pipeline": model,
            "metrics": metrics,
            "genres": sorted(df["track_genre"].unique().tolist()),
        },
        MODEL_OUT,
        compress=3,
    )

    print("Training complete!")
    print(f"Test ROC-AUC  : {metrics['roc_auc']}")
    print(f"Test Recall   : {metrics['recall']*100:.1f}% (Hit songs correctly caught)")
    print(f"Test Precision: {metrics['precision']*100:.1f}%")
    print(f"Saved model to: {MODEL_OUT}")


if __name__ == "__main__":
    train_hit_predictor()
