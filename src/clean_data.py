"""
Step 1: Clean the Raw Spotify Dataset & Save to SQLite Database
---------------------------------------------------------------
Reads 114,000 raw tracks, removes duplicates/errors, creates 3 helpful columns,
and saves the clean dataset to CSV, CSV.GZ (for Streamlit Cloud), and SQLite DB.
"""

from pathlib import Path
import sqlite3
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_CSV = PROJECT_ROOT / "data" / "raw" / "dataset.csv"
CLEAN_CSV = PROJECT_ROOT / "data" / "processed" / "spotify_clean.csv"
CLEAN_GZ = PROJECT_ROOT / "data" / "processed" / "spotify_clean.csv.gz"
DB_PATH = PROJECT_ROOT / "data" / "processed" / "spotify.db"


def clean_spotify_data() -> None:
    # 1. Load raw CSV file
    df = pd.read_csv(RAW_CSV)
    print(f"Raw tracks loaded: {len(df):,}")

    # 2. Drop the extra unnamed index column if it exists
    if "Unnamed: 0" in df.columns:
        df = df.drop(columns=["Unnamed: 0"])

    # 3. Remove rows with missing names or invalid audio values (0 tempo or 0 duration)
    df = df.dropna(subset=["track_id", "artists", "album_name", "track_name"])
    df = df[(df["tempo"] > 0) & (df["duration_ms"] > 0)]

    # 4. Remove duplicate songs (keep the version with the highest popularity)
    df = df.sort_values(by="popularity", ascending=False)
    df = df.drop_duplicates(subset=["track_id"], keep="first")
    df = df.drop_duplicates(subset=["track_name", "artists"], keep="first")

    # 5. Create 3 easy-to-use columns
    df["explicit"] = df["explicit"].astype(int)
    df["duration_min"] = (df["duration_ms"] / 60000.0).round(2)
    df["is_hit"] = (df["popularity"] >= 70).astype(int)  # 1 = Hit Song, 0 = Regular
    df["spotify_url"] = "https://open.spotify.com/track/" + df["track_id"].astype(str)
    df = df.reset_index(drop=True)

    # 6. Save cleaned files (CSV for local, CSV.GZ for online cloud deployment)
    CLEAN_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(CLEAN_CSV, index=False)
    df.to_csv(CLEAN_GZ, index=False, compression="gzip")

    # 7. Save to a SQLite database table called 'tracks'
    with sqlite3.connect(DB_PATH) as conn:
        df.to_sql("tracks", conn, if_exists="replace", index=False)

    print(f"Clean unique tracks saved: {len(df):,}")
    print(f"Hit songs (popularity >= 70): {int(df['is_hit'].sum()):,} ({df['is_hit'].mean()*100:.2f}%)")
    print(f"SQLite DB saved at: {DB_PATH}")


if __name__ == "__main__":
    clean_spotify_data()
