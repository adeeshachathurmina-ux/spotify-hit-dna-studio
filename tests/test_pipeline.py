"""
Automated pytest Verification Suite for Spotify Hit-Song DNA & Mood Studio
--------------------------------------------------------------------------
Covers:
  1. Parameterized SQLite queries (src/sql_queries.py)
  2. SciPy Hypothesis Tests & K-Means Elbow artifact (src/stats_and_clustering.py)
  3. Cosine Similarity Mood & Song Recommender (src/recommender.py)
  4. 5-Fold CV Hit-Song ML Pipeline & Per-Song Explainability (src/train_model.py)
  5. End-to-End Streamlit AppTest rendering with zero exceptions (app.py)
"""

from pathlib import Path
import sqlite3
import joblib
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src.recommender import PRESET_MOODS, SpotifyRecommender
from src.sql_queries import (
    get_dataset_kpis,
    get_duration_buckets,
    get_explicit_vs_clean,
    get_hit_vs_nonhit_dna,
    get_top_genres,
    get_top_hit_artists,
)
from src.stats_and_clustering import run_hypothesis_tests
from src.train_model import explain_single_song

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CLEAN_CSV = PROJECT_ROOT / "data" / "processed" / "spotify_clean.csv"
CLEAN_GZ = PROJECT_ROOT / "data" / "processed" / "spotify_clean.csv.gz"
DB_PATH = PROJECT_ROOT / "data" / "processed" / "spotify.db"
HIT_MODEL_PATH = PROJECT_ROOT / "models" / "hit_predictor.joblib"
VIBE_MODEL_PATH = PROJECT_ROOT / "models" / "vibe_clustering.joblib"


@pytest.fixture(scope="session")
def dataset_and_db() -> tuple[pd.DataFrame, Path]:
    """Load cleaned dataset and ensure SQLite DB exists (works in fresh CI runners!)."""
    if CLEAN_CSV.exists():
        df = pd.read_csv(CLEAN_CSV)
    else:
        assert CLEAN_GZ.exists(), "Compressed cleaned dataset must exist in data/processed/"
        df = pd.read_csv(CLEAN_GZ)

    if not DB_PATH.exists():
        DB_PATH.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(DB_PATH) as conn:
            df.to_sql("tracks", conn, if_exists="replace", index=False)
            conn.execute("CREATE INDEX IF NOT EXISTS idx_tracks_genre ON tracks(track_genre);")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_tracks_popularity ON tracks(popularity);")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_tracks_is_hit ON tracks(is_hit);")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_tracks_id ON tracks(track_id);")
            conn.commit()
    return df, DB_PATH


def test_parameterized_sql_queries(dataset_and_db):
    _, db_path = dataset_and_db

    kpis = get_dataset_kpis(db_path)
    assert len(kpis) == 1
    assert int(kpis.iloc[0]["total_tracks"]) > 80000
    assert int(kpis.iloc[0]["unique_genres"]) == 114

    genres_5 = get_top_genres(limit=5, min_tracks=100, db_path=db_path)
    assert len(genres_5) == 5
    assert (genres_5["track_count"] >= 100).all()

    exp_df = get_explicit_vs_clean(db_path)
    assert set(exp_df["content_type"]) == {"Explicit", "Clean"}

    dur_df = get_duration_buckets(db_path)
    assert len(dur_df) == 5

    dna_df = get_hit_vs_nonhit_dna(db_path)
    assert len(dna_df) == 2

    artists_5 = get_top_hit_artists(limit=5, db_path=db_path)
    assert len(artists_5) == 5
    assert int(artists_5.iloc[0]["artist_rank"]) == 1


def test_hypothesis_tests_and_kmeans_artifact(dataset_and_db):
    df, _ = dataset_and_db
    stats_df = run_hypothesis_tests(df)
    assert len(stats_df) == 9
    assert ((stats_df["p_value"] >= 0.0) & (stats_df["p_value"] <= 1.0)).all()
    assert bool(stats_df.loc[stats_df["test_name"] == "Explicit vs Hit Rate (%)", "significant_at_0_05"].iloc[0])

    vibe_art = joblib.load(VIBE_MODEL_PATH)
    assert len(vibe_art["vibe_map"]) == 6
    assert "k_evaluation" in vibe_art
    assert list(vibe_art["k_evaluation"]["k"]) == list(range(3, 11))


def test_recommender_engine(dataset_and_db):
    df, _ = dataset_and_db
    rec = SpotifyRecommender(df)

    # Test mood playlist with explicit disabled
    pl = rec.recommend_by_mood(
        PRESET_MOODS["Deep Study & Focus"], top_n=10, min_popularity=30, allow_explicit=False
    )
    assert len(pl) == 10
    assert (pl["explicit"] == 0).all()
    assert ((pl["match_score_pct"] >= 0) & (pl["match_score_pct"] <= 100)).all()

    # Test song DNA matcher never returns seed song itself
    seed_id = df.sort_values("popularity", ascending=False).iloc[0]["track_id"]
    seed, sim = rec.recommend_similar_songs(seed_id, top_n=8, min_popularity=25)
    assert seed is not None
    assert len(sim) == 8
    assert seed_id not in set(sim["track_id"])


def test_hit_predictor_and_per_song_explainability():
    art = joblib.load(HIT_MODEL_PATH)
    assert art["baseline_metrics"]["roc_auc"] > 0.85
    assert "cv_summary" in art
    assert "optimal_threshold" in art
    assert 0.1 < art["optimal_threshold"] < 0.99

    sample_song = pd.DataFrame(
        [
            {
                "danceability": 0.72,
                "energy": 0.75,
                "valence": 0.65,
                "acousticness": 0.10,
                "instrumentalness": 0.01,
                "speechiness": 0.06,
                "liveness": 0.12,
                "loudness": -5.5,
                "tempo": 122.0,
                "duration_min": 3.4,
                "explicit": 0,
                "track_genre": "pop",
            }
        ]
    )
    prob = float(art["pipeline"].predict_proba(sample_song)[0, 1])
    assert 0.0 <= prob <= 1.0

    exp_df = explain_single_song(art["pipeline"], sample_song)
    assert len(exp_df) == 12  # 11 numeric audio features + 1 genre effect
    assert "genre (pop)" in set(exp_df["feature"])


def test_streamlit_app_smoke_and_interactions():
    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=60)
    at.run()
    assert len(at.exception) == 0, f"App raised exceptions: {[str(e.value) for e in at.exception]}"
    assert len(at.tabs) == 4

    # Test regex-special characters in Tab 2 search box (must not crash!)
    at.text_input[0].input("(feat.").run()
    assert len(at.exception) == 0, f"Regex search crashed app: {[str(e.value) for e in at.exception]}"

    # Test toggling Decision Threshold Mode in Tab 4
    at.radio[0].set_value("High-Recall Discovery Mode (threshold = 0.50)").run()
    assert len(at.exception) == 0, f"Threshold toggle crashed app: {[str(e.value) for e in at.exception]}"
