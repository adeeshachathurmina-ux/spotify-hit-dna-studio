"""
Step 3 (v2.0): Parameterized Analytical SQL Queries on the Spotify SQLite DB
----------------------------------------------------------------------------
Reusable SQL functions powered by data/processed/spotify.db.
Demonstrates production DBMS best practices:
  - 100% Parameterized Queries (? placeholders) to prevent SQL injection
  - Aggregations (COUNT, AVG, ROUND)
  - Filtering groups (GROUP BY + HAVING)
  - Conditional bucketing (CASE WHEN)
  - Common Table Expressions (WITH / CTE) & Window Functions (RANK() OVER)
"""

from pathlib import Path
import sqlite3
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = PROJECT_ROOT / "data" / "processed" / "spotify.db"


def run_query(sql: str, params: tuple = (), db_path: Path = DB_PATH) -> pd.DataFrame:
    """Execute a parameterized SQL query against SQLite and return a DataFrame."""
    with sqlite3.connect(db_path) as conn:
        return pd.read_sql_query(sql, conn, params=params)


def get_dataset_kpis(db_path: Path = DB_PATH) -> pd.DataFrame:
    """Query 1: High-level summary KPIs for the dashboard header."""
    sql = """
    SELECT
        COUNT(*) AS total_tracks,
        COUNT(DISTINCT track_genre) AS unique_genres,
        COUNT(DISTINCT artists) AS unique_artists,
        SUM(is_hit) AS total_hits,
        ROUND(100.0 * SUM(is_hit) / COUNT(*), 2) AS hit_rate_pct,
        ROUND(AVG(popularity), 2) AS avg_popularity,
        ROUND(AVG(duration_min), 2) AS avg_duration_min
    FROM tracks;
    """
    return run_query(sql, db_path=db_path)


def get_top_genres(limit: int = 15, min_tracks: int = 100, db_path: Path = DB_PATH) -> pd.DataFrame:
    """Query 2: Top genres by average popularity (parameterized HAVING & LIMIT)."""
    sql = """
    SELECT
        track_genre AS genre,
        COUNT(*) AS track_count,
        ROUND(AVG(popularity), 2) AS avg_popularity,
        SUM(is_hit) AS hit_songs,
        ROUND(100.0 * SUM(is_hit) / COUNT(*), 2) AS hit_rate_pct,
        ROUND(AVG(danceability), 3) AS avg_danceability,
        ROUND(AVG(energy), 3) AS avg_energy
    FROM tracks
    GROUP BY track_genre
    HAVING COUNT(*) >= ?
    ORDER BY avg_popularity DESC
    LIMIT ?;
    """
    return run_query(sql, params=(int(min_tracks), int(limit)), db_path=db_path)


def get_explicit_vs_clean(db_path: Path = DB_PATH) -> pd.DataFrame:
    """Query 3: Compare Explicit vs Clean tracks in popularity and audio DNA."""
    sql = """
    SELECT
        CASE WHEN explicit = 1 THEN 'Explicit' ELSE 'Clean' END AS content_type,
        COUNT(*) AS track_count,
        ROUND(AVG(popularity), 2) AS avg_popularity,
        ROUND(100.0 * SUM(is_hit) / COUNT(*), 2) AS hit_rate_pct,
        ROUND(AVG(danceability), 3) AS avg_danceability,
        ROUND(AVG(energy), 3) AS avg_energy,
        ROUND(AVG(valence), 3) AS avg_valence
    FROM tracks
    GROUP BY explicit
    ORDER BY avg_popularity DESC;
    """
    return run_query(sql, db_path=db_path)


def get_duration_buckets(db_path: Path = DB_PATH) -> pd.DataFrame:
    """Query 4: Find the 'Sweet Spot' song length using SQL CASE WHEN bucketing."""
    sql = """
    SELECT
        CASE
            WHEN duration_min < 2.0 THEN '1. Under 2 min'
            WHEN duration_min >= 2.0 AND duration_min < 3.0 THEN '2. 2 - 3 min'
            WHEN duration_min >= 3.0 AND duration_min < 4.0 THEN '3. 3 - 4 min'
            WHEN duration_min >= 4.0 AND duration_min < 5.0 THEN '4. 4 - 5 min'
            ELSE '5. Over 5 min'
        END AS duration_bucket,
        COUNT(*) AS track_count,
        ROUND(AVG(popularity), 2) AS avg_popularity,
        ROUND(100.0 * SUM(is_hit) / COUNT(*), 2) AS hit_rate_pct
    FROM tracks
    GROUP BY duration_bucket
    ORDER BY duration_bucket;
    """
    return run_query(sql, db_path=db_path)


def get_hit_vs_nonhit_dna(db_path: Path = DB_PATH) -> pd.DataFrame:
    """Query 5: Compare the average Audio DNA of Hit Songs vs Non-Hit Songs."""
    sql = """
    SELECT
        CASE WHEN is_hit = 1 THEN 'Hit Songs (Pop >= 70)' ELSE 'Non-Hit Songs (Pop < 70)' END AS category,
        COUNT(*) AS track_count,
        ROUND(AVG(danceability), 3) AS danceability,
        ROUND(AVG(energy), 3) AS energy,
        ROUND(AVG(valence), 3) AS valence,
        ROUND(AVG(acousticness), 3) AS acousticness,
        ROUND(AVG(instrumentalness), 3) AS instrumentalness,
        ROUND(AVG(loudness), 2) AS loudness_db,
        ROUND(AVG(tempo), 1) AS tempo_bpm,
        ROUND(AVG(duration_min), 2) AS duration_min
    FROM tracks
    GROUP BY is_hit
    ORDER BY is_hit DESC;
    """
    return run_query(sql, db_path=db_path)


def get_top_hit_artists(limit: int = 10, db_path: Path = DB_PATH) -> pd.DataFrame:
    """Query 6: Parameterized CTE + Window Function (RANK) to rank top hit artists."""
    sql = """
    WITH artist_stats AS (
        SELECT
            artists,
            COUNT(*) AS total_tracks,
            SUM(is_hit) AS hit_songs,
            ROUND(AVG(popularity), 2) AS avg_popularity,
            MAX(popularity) AS max_popularity
        FROM tracks
        GROUP BY artists
        HAVING SUM(is_hit) > 0
    )
    SELECT
        RANK() OVER (ORDER BY hit_songs DESC, avg_popularity DESC) AS artist_rank,
        artists,
        hit_songs,
        total_tracks,
        avg_popularity,
        max_popularity
    FROM artist_stats
    LIMIT ?;
    """
    return run_query(sql, params=(int(limit),), db_path=db_path)


if __name__ == "__main__":
    print("=== 1. DATASET KPIs ===")
    print(get_dataset_kpis().to_string(index=False))

    print("\n=== 2. TOP 10 GENRES BY AVG POPULARITY ===")
    print(get_top_genres(limit=10).to_string(index=False))

    print("\n=== 3. EXPLICIT VS CLEAN TRACKS ===")
    print(get_explicit_vs_clean().to_string(index=False))

    print("\n=== 4. SONG LENGTH SWEET SPOT ===")
    print(get_duration_buckets().to_string(index=False))

    print("\n=== 5. HIT VS NON-HIT AUDIO DNA ===")
    print(get_hit_vs_nonhit_dna().to_string(index=False))

    print("\n=== 6. TOP 10 ARTISTS BY HIT SONGS (CTE + RANK) ===")
    print(get_top_hit_artists(limit=10).to_string(index=False))
