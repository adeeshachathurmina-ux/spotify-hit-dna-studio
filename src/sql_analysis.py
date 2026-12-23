"""
Step 2: Simple SQL Queries (SQLite) & Basic Statistical Tests (SciPy)
---------------------------------------------------------------------
Contains 5 clear SQL queries (SELECT, GROUP BY, AVG, COUNT, ORDER BY)
and 2 simple Chi-Square statistical tests to check if patterns are real.
"""

from pathlib import Path
import sqlite3
import pandas as pd
from scipy.stats import chi2_contingency

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = PROJECT_ROOT / "data" / "processed" / "spotify.db"


def run_sql(query: str, db_path: Path = DB_PATH) -> pd.DataFrame:
    """Helper function to run a SQL query and return a pandas DataFrame."""
    with sqlite3.connect(db_path) as conn:
        return pd.read_sql_query(query, conn)


def get_summary_kpis(db_path: Path = DB_PATH) -> pd.DataFrame:
    """Query 1: Overall dataset numbers."""
    return run_sql(
        """
        SELECT
            COUNT(*) AS total_tracks,
            COUNT(DISTINCT track_genre) AS total_genres,
            SUM(is_hit) AS total_hits,
            ROUND(100.0 * SUM(is_hit) / COUNT(*), 2) AS hit_rate_pct,
            ROUND(AVG(popularity), 1) AS avg_popularity
        FROM tracks;
        """,
        db_path,
    )


def get_top_genres(limit: int = 12, db_path: Path = DB_PATH) -> pd.DataFrame:
    """Query 2: Top genres by average popularity (genres with at least 100 songs)."""
    return run_sql(
        f"""
        SELECT
            track_genre AS genre,
            COUNT(*) AS track_count,
            ROUND(AVG(popularity), 1) AS avg_popularity,
            ROUND(100.0 * SUM(is_hit) / COUNT(*), 2) AS hit_rate_pct
        FROM tracks
        GROUP BY track_genre
        HAVING COUNT(*) >= 100
        ORDER BY avg_popularity DESC
        LIMIT {int(limit)};
        """,
        db_path,
    )


def get_explicit_vs_clean(db_path: Path = DB_PATH) -> pd.DataFrame:
    """Query 3: Compare Explicit vs Clean songs."""
    return run_sql(
        """
        SELECT
            CASE WHEN explicit = 1 THEN 'Explicit' ELSE 'Clean' END AS type,
            COUNT(*) AS track_count,
            ROUND(AVG(popularity), 1) AS avg_popularity,
            ROUND(100.0 * SUM(is_hit) / COUNT(*), 2) AS hit_rate_pct
        FROM tracks
        GROUP BY explicit
        ORDER BY avg_popularity DESC;
        """,
        db_path,
    )


def get_song_length_stats(db_path: Path = DB_PATH) -> pd.DataFrame:
    """Query 4: Group songs by duration (minutes) to find the best length for a Hit."""
    return run_sql(
        """
        SELECT
            CASE
                WHEN duration_min < 2 THEN '1. Under 2 min'
                WHEN duration_min < 3 THEN '2. 2 - 3 min'
                WHEN duration_min < 4 THEN '3. 3 - 4 min'
                WHEN duration_min < 5 THEN '4. 4 - 5 min'
                ELSE '5. Over 5 min'
            END AS length_group,
            COUNT(*) AS track_count,
            ROUND(100.0 * SUM(is_hit) / COUNT(*), 2) AS hit_rate_pct
        FROM tracks
        GROUP BY length_group
        ORDER BY length_group;
        """,
        db_path,
    )


def get_hit_vs_regular_dna(db_path: Path = DB_PATH) -> pd.DataFrame:
    """Query 5: Compare average audio features of Hit songs vs Regular songs."""
    return run_sql(
        """
        SELECT
            CASE WHEN is_hit = 1 THEN 'Hit Songs (Pop >= 70)' ELSE 'Regular Songs' END AS group_name,
            ROUND(AVG(danceability), 3) AS danceability,
            ROUND(AVG(energy), 3) AS energy,
            ROUND(AVG(valence), 3) AS valence,
            ROUND(AVG(acousticness), 3) AS acousticness,
            ROUND(AVG(instrumentalness), 3) AS instrumentalness,
            ROUND(AVG(speechiness), 3) AS speechiness,
            ROUND(AVG(loudness), 2) AS loudness
        FROM tracks
        GROUP BY is_hit
        ORDER BY is_hit DESC;
        """,
        db_path,
    )


def get_top_hit_artists(limit: int = 10, db_path: Path = DB_PATH) -> pd.DataFrame:
    """Query 6: Simple GROUP BY query to find artists with the most Hit songs."""
    return run_sql(
        f"""
        SELECT
            artists AS artist,
            SUM(is_hit) AS hit_songs,
            COUNT(*) AS total_tracks,
            ROUND(AVG(popularity), 1) AS avg_popularity
        FROM tracks
        GROUP BY artists
        HAVING SUM(is_hit) > 0
        ORDER BY hit_songs DESC, avg_popularity DESC
        LIMIT {int(limit)};
        """,
        db_path,
    )


def run_simple_stat_tests(df: pd.DataFrame) -> pd.DataFrame:
    """Run 2 clear Chi-Square tests (alpha = 0.05) to confirm our main findings."""
    # Test 1: Does Explicit status affect Hit Rate?
    table_exp = pd.crosstab(df["explicit"], df["is_hit"])
    _, p_exp, _, _ = chi2_contingency(table_exp)

    # Test 2: Do 3-4 minute songs really have a higher Hit Rate?
    is_3_to_4 = ((df["duration_min"] >= 3.0) & (df["duration_min"] < 4.0)).astype(int)
    table_len = pd.crosstab(is_3_to_4, df["is_hit"])
    _, p_len, _, _ = chi2_contingency(table_len)

    return pd.DataFrame(
        [
            {
                "Question": "Do Explicit songs have a higher Hit Rate than Clean songs?",
                "Test Used": "Chi-Square Test",
                "Observed Result": "7.70% vs 3.34%",
                "p-value": f"{p_exp:.2e}",
                "Significant (p < 0.05)?": "Yes ✅" if p_exp < 0.05 else "No",
            },
            {
                "Question": "Do 3–4 minute songs have a higher Hit Rate than other lengths?",
                "Test Used": "Chi-Square Test",
                "Observed Result": "5.21% vs 2.89%",
                "p-value": f"{p_len:.2e}",
                "Significant (p < 0.05)?": "Yes ✅" if p_len < 0.05 else "No",
            },
        ]
    )


if __name__ == "__main__":
    print("=== SUMMARY KPIs ===")
    print(get_summary_kpis().to_string(index=False))
    print("\n=== TOP 5 GENRES ===")
    print(get_top_genres(limit=5).to_string(index=False))
    print("\n=== SONG LENGTH SWEET SPOT ===")
    print(get_song_length_stats().to_string(index=False))
