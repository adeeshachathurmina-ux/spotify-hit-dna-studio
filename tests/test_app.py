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

from src.ai_dj import generate_ai_mood_plan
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


def test_ai_mood_dj_nlp_and_refinement(spotify_data):
    df, _ = spotify_data
    genres = sorted(df["track_genre"].unique().tolist())

    # Test English & Singlish natural-language mood parsing
    p1 = generate_ai_mood_plan("Exam padam karanna late night calm piano with no vocals", genres)
    assert p1["engine"] == "Built-in NLP AI (TF-IDF)"
    assert p1["audio_dna"]["energy"] < 0.45
    assert p1["audio_dna"]["instrumentalness"] >= 0.70

    # Test multi-turn refinement ("make it faster and happier")
    p2 = generate_ai_mood_plan("make it faster and happier with vocals", genres, previous_plan=p1)
    assert p2["audio_dna"]["tempo"] > p1["audio_dna"]["tempo"]
    assert p2["audio_dna"]["valence"] > p1["audio_dna"]["valence"]
    assert p2["audio_dna"]["instrumentalness"] < p1["audio_dna"]["instrumentalness"]

    # Test Sinhala Baila global search detection (offline-safe check!)
    p_baila = generate_ai_mood_plan("energetic hoda baila sinhala song ekak denna", genres)
    assert p_baila["use_global_search"] is True
    assert p_baila["fallback_baila"] is True
    assert p_baila["audio_dna"]["energy"] >= 0.85
    assert any("Gypsies" in q or "baila" in q.lower() for q in p_baila["search_queries"])


def test_streamlit_app_renders():
    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=60)
    at.run()
    assert len(at.exception) == 0, f"App errors: {[str(e.value) for e in at.exception]}"
    assert len(at.tabs) == 5

    # Click the Study Piano AI quick button (offline-safe local catalog test)
    study_btn = [b for b in at.button if "Study Piano" in b.label][0]
    study_btn.click().run()
    assert len(at.exception) == 0, f"AI Mood DJ raised errors: {[str(e.value) for e in at.exception]}"

    # Verify special characters in Tab 2 search box don't crash the app
    search_box = [t for t in at.text_input if "Search Song" in t.label][0]
    search_box.input("(feat.").run()
    assert len(at.exception) == 0
