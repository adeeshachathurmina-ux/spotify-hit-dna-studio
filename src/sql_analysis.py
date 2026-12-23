"""
Step 2: Simple Parameterized SQL Queries (SQLite) & Chi-Square Statistical Tests
--------------------------------------------------------------------------------
Contains 6 clear SQL queries (using `?` parameters for DBMS best practices)
and 2 dynamically computed Chi-Square statistical tests (alpha = 0.05).
"""

from pathlib import Path
import sqlite3
import pandas as pd
from scipy.stats import chi2_contingency

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = PROJECT_ROOT / "data" / "processed" / "spotify.db"


def run_sql(query: str, params: tuple = (), db_path: Path = DB_PATH) -> pd.DataFrame:
    """Helper function to run a parameterized SQL query and return a DataFrame."""
    with sqlite3.connect(db_path) as conn:
        return pd.read_sql_query(query, conn, params=params)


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
        db_path=db_path,
    )


def get_top_genres(limit: int = 12, db_path: Path = DB_PATH) -> pd.DataFrame:
    """Query 2: Top genres by average popularity (parameterized LIMIT)."""
    return run_sql(
        """
        SELECT
            track_genre AS genre,
            COUNT(*) AS track_count,
            ROUND(AVG(popularity), 1) AS avg_popularity,
            ROUND(100.0 * SUM(is_hit) / COUNT(*), 2) AS hit_rate_pct
        FROM tracks
        GROUP BY track_genre
        HAVING COUNT(*) >= 100
        ORDER BY avg_popularity DESC
        LIMIT ?;
        """,
        params=(int(limit),),
        db_path=db_path,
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
        db_path=db_path,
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
        db_path=db_path,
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
        db_path=db_path,
    )


def get_top_hit_artists(limit: int = 10, db_path: Path = DB_PATH) -> pd.DataFrame:
    """Query 6: Parameterized GROUP BY query to find artists with the most Hit songs."""
    return run_sql(
        """
        SELECT
            artists AS artist,
            SUM(is_hit) AS hit_songs,
            COUNT(*) AS total_tracks,
            ROUND(AVG(popularity), 1) AS avg_popularity
        FROM tracks
        GROUP BY artists
        HAVING SUM(is_hit) > 0
        ORDER BY hit_songs DESC, avg_popularity DESC
        LIMIT ?;
        """,
        params=(int(limit),),
        db_path=db_path,
    )


def run_simple_stat_tests(df: pd.DataFrame) -> pd.DataFrame:
    """Run 2 Chi-Square tests (alpha = 0.05) with dynamically calculated percentages."""
    # Test 1: Does Explicit status affect Hit Rate?
    table_exp = pd.crosstab(df["explicit"], df["is_hit"])
    _, p_exp, _, _ = chi2_contingency(table_exp)
    exp_rate = df.loc[df["explicit"] == 1, "is_hit"].mean() * 100
    clean_rate = df.loc[df["explicit"] == 0, "is_hit"].mean() * 100

    # Test 2: Do 3-4 minute songs really have a higher Hit Rate?
    is_3_to_4 = ((df["duration_min"] >= 3.0) & (df["duration_min"] < 4.0)).astype(int)
    table_len = pd.crosstab(is_3_to_4, df["is_hit"])
    _, p_len, _, _ = chi2_contingency(table_len)
    sweet_rate = df.loc[is_3_to_4 == 1, "is_hit"].mean() * 100
    other_rate = df.loc[is_3_to_4 == 0, "is_hit"].mean() * 100

    return pd.DataFrame(
        [
            {
                "Question": "Do Explicit songs have a higher Hit Rate than Clean songs?",
                "Test Used": "Chi-Square Test",
                "Observed Result": f"{exp_rate:.2f}% vs {clean_rate:.2f}%",
                "p-value": f"{p_exp:.2e}",
                "Significant (p < 0.05)?": "Yes ✅" if p_exp < 0.05 else "No",
            },
            {
                "Question": "Do 3–4 minute songs have a higher Hit Rate than other lengths?",
                "Test Used": "Chi-Square Test",
                "Observed Result": f"{sweet_rate:.2f}% vs {other_rate:.2f}%",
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
