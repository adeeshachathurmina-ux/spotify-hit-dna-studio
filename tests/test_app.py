"""
Simple Automated Tests (pytest) for Spotify Hit-Song DNA & Mood Studio
----------------------------------------------------------------------
Runs automatically in GitHub Actions CI on every push to `main`.
Verifies:
  1. SQLite SQL queries & Chi-Square statistical tests
  2. Cosine Similarity Mood & Song recommender
  3. Trained Logistic Regression Hit-Song model
  4. Streamlit Web App renders with 0 errors
"""

from pathlib import Path
import sqlite3
import joblib
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src.live_spotify import extract_spotify_track_id, fetch_live_track_dna, get_spotify_embed_url
from src.recommender import PRESET_MOODS, SpotifyRecommender
from src.sql_analysis import (
    get_explicit_vs_clean,
    get_hit_vs_regular_dna,
    get_song_length_stats,
    get_summary_kpis,
    get_top_genres,
    get_top_hit_artists,
    run_simple_stat_tests,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CLEAN_CSV = PROJECT_ROOT / "data" / "processed" / "spotify_clean.csv"
CLEAN_GZ = PROJECT_ROOT / "data" / "processed" / "spotify_clean.csv.gz"
DB_PATH = PROJECT_ROOT / "data" / "processed" / "spotify.db"
MODEL_PATH = PROJECT_ROOT / "models" / "hit_predictor.joblib"


@pytest.fixture(scope="session")
def spotify_data():
    """Load cleaned dataset and ensure SQLite DB exists (for fresh CI runners)."""
    df = pd.read_csv(CLEAN_CSV) if CLEAN_CSV.exists() else pd.read_csv(CLEAN_GZ)
    if not DB_PATH.exists():
        DB_PATH.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(DB_PATH) as conn:
            df.to_sql("tracks", conn, if_exists="replace", index=False)
    return df, DB_PATH


def test_sql_queries_and_stats(spotify_data):
    df, db_path = spotify_data
    kpis = get_summary_kpis(db_path)
    assert int(kpis.iloc[0]["total_tracks"]) > 80000
    assert len(get_top_genres(limit=5, db_path=db_path)) == 5
    assert len(get_explicit_vs_clean(db_path)) == 2
    assert len(get_song_length_stats(db_path)) == 5
    assert len(get_hit_vs_regular_dna(db_path)) == 2
    assert len(get_top_hit_artists(limit=5, db_path=db_path)) == 5
    assert len(run_simple_stat_tests(df)) == 2


def test_recommender(spotify_data):
    df, _ = spotify_data
    rec = SpotifyRecommender(df)

    # Check mood playlist generation
    pl = rec.recommend_by_mood(PRESET_MOODS["Gym Workout"], top_n=10, min_popularity=40)
    assert len(pl) == 10
    assert ((pl["match_pct"] >= 0) & (pl["match_pct"] <= 100)).all()

    # Check similar song search never returns the same song
    top_id = df.sort_values("popularity", ascending=False).iloc[0]["track_id"]
    seed, similar = rec.recommend_similar_songs(top_id, top_n=5)
    assert seed is not None
    assert len(similar) == 5
    assert top_id not in set(similar["track_id"])


def test_hit_predictor_model():
    saved = joblib.load(MODEL_PATH)
    assert saved["metrics"]["roc_auc"] > 0.85

    sample = pd.DataFrame(
        [{
            "danceability": 0.72, "energy": 0.74, "valence": 0.62,
            "acousticness": 0.12, "instrumentalness": 0.01, "speechiness": 0.06,
            "liveness": 0.14, "loudness": -5.5, "tempo": 122.0,
            "duration_min": 3.35, "explicit": 0, "track_genre": "pop",
        }]
    )
    prob = float(saved["pipeline"].predict_proba(sample)[0, 1])
    assert 0.0 <= prob <= 1.0


def test_live_spotify_helpers(spotify_data):
    df, _ = spotify_data
    # Test URL, URI, and raw ID parsing
    assert extract_spotify_track_id("https://open.spotify.com/track/2plbrEY59IikOBgBGLjaoe?si=abc") == "2plbrEY59IikOBgBGLjaoe"
    assert extract_spotify_track_id("spotify:track:0VjIjW4GlUZAMYd2vXMi3b") == "0VjIjW4GlUZAMYd2vXMi3b"
    assert extract_spotify_track_id("6dOtVTDdiauQNBQEDOtlAB") == "6dOtVTDdiauQNBQEDOtlAB"
    assert extract_spotify_track_id("not-a-valid-link") is None
    assert "embed/track/2plbrEY59IikOBgBGLjaoe" in get_spotify_embed_url("2plbrEY59IikOBgBGLjaoe")

    # Test local instant lookup (offline-safe for CI)
    sample_id = str(df.iloc[0]["track_id"])
    res = fetch_live_track_dna(sample_id, local_df=df)
    assert res is not None
    assert res["source"] == "Local 81k Dataset"


def test_streamlit_app_renders():
    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=60)
    at.run()
    assert len(at.exception) == 0, f"App errors: {[str(e.value) for e in at.exception]}"
    assert len(at.tabs) == 5

    # Verify special characters in Tab 2 search box don't crash the app
    at.text_input[0].input("(feat.").run()
    assert len(at.exception) == 0
