"""
Step 2: Data Inspection, Cleaning, Feature Engineering & SQLite Database Creation
--------------------------------------------------------------------------------
This script takes the raw Spotify dataset (114,000 tracks), cleans common
real-world data issues, engineers useful columns, and stores the result in both:
  1. data/processed/spotify_clean.csv
  2. data/processed/spotify.db  (SQLite database for SQL analytics)
"""

from pathlib import Path
import sqlite3
import pandas as pd

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_CSV = PROJECT_ROOT / "data" / "raw" / "dataset.csv"
CLEAN_CSV = PROJECT_ROOT / "data" / "processed" / "spotify_clean.csv"
DB_PATH = PROJECT_ROOT / "data" / "processed" / "spotify.db"

# Threshold used to define a "Hit Song" (popularity ranges from 0 to 100)
HIT_POPULARITY_THRESHOLD = 70


def clean_and_load() -> None:
    print("1. Loading raw dataset...")
    df = pd.read_csv(RAW_CSV)
    raw_rows = len(df)
    print(f"   Raw shape: {df.shape[0]:,} rows x {df.shape[1]} columns")

    # --- Inspect Data Quality Issues ---
    missing_counts = df.isnull().sum()
    missing_cols = missing_counts[missing_counts > 0]
    dup_track_ids = df["track_id"].duplicated().sum()
    zero_tempo = (df["tempo"] <= 0).sum()
    zero_duration = (df["duration_ms"] <= 0).sum()

    print("\n2. Data Quality Issues Found:")
    print(f"   - Missing values:\n{missing_cols.to_string() if not missing_cols.empty else '     None'}")
    print(f"   - Duplicate track_id rows (same song listed under multiple genres): {dup_track_ids:,}")
    print(f"   - Invalid tempo (<= 0 BPM): {zero_tempo:,}")
    print(f"   - Invalid duration (<= 0 ms): {zero_duration:,}")

    # --- Step-by-step Cleaning ---
    # 2a. Drop the auto-generated unnamed index column if present
    if "Unnamed: 0" in df.columns:
        df = df.drop(columns=["Unnamed: 0"])

    # 2b. Drop rows missing essential text identifiers
    df = df.dropna(subset=["track_id", "artists", "album_name", "track_name"])

    # 2c. Remove impossible audio measurements (0 BPM or 0 duration)
    df = df[(df["tempo"] > 0) & (df["duration_ms"] > 0)]

    # 2d. Deduplicate tracks: sort by popularity descending so we keep the best entry per track_id
    df = df.sort_values(by="popularity", ascending=False)
    df = df.drop_duplicates(subset=["track_id"], keep="first")

    # Also remove duplicate (track_name, artists) pairs (e.g., identical re-releases/compilations)
    df = df.drop_duplicates(subset=["track_name", "artists"], keep="first")

    # Ensure explicit column is integer (0 or 1) for clean SQL & ML compatibility
    df["explicit"] = df["explicit"].astype(int)

    # --- Feature Engineering ---
    df["duration_min"] = (df["duration_ms"] / 60000.0).round(2)
    df["is_hit"] = (df["popularity"] >= HIT_POPULARITY_THRESHOLD).astype(int)
    df["spotify_url"] = "https://open.spotify.com/track/" + df["track_id"].astype(str)

    # Reset index cleanly
    df = df.reset_index(drop=True)

    # --- Save Cleaned CSV ---
    CLEAN_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(CLEAN_CSV, index=False)

    # --- Save to SQLite Database with Indexes ---
    if DB_PATH.exists():
        DB_PATH.unlink()

    with sqlite3.connect(DB_PATH) as conn:
        df.to_sql("tracks", conn, if_exists="replace", index=False)
        conn.execute("CREATE INDEX idx_tracks_genre ON tracks(track_genre);")
        conn.execute("CREATE INDEX idx_tracks_popularity ON tracks(popularity);")
        conn.execute("CREATE INDEX idx_tracks_is_hit ON tracks(is_hit);")
        conn.execute("CREATE INDEX idx_tracks_id ON tracks(track_id);")
        conn.commit()

    hit_count = int(df["is_hit"].sum())
    hit_pct = (hit_count / len(df)) * 100

    print("\n3. Cleaning & Database Load Complete!")
    print(f"   - Rows before cleaning : {raw_rows:,}")
    print(f"   - Rows after cleaning  : {len(df):,} (removed {raw_rows - len(df):,} noisy/duplicate rows)")
    print(f"   - Unique genres        : {df['track_genre'].nunique()}")
    print(f"   - Hit songs (pop >= {HIT_POPULARITY_THRESHOLD}): {hit_count:,} ({hit_pct:.2f}%)")
    print(f"   - Saved CSV            : {CLEAN_CSV}")
    print(f"   - Saved SQLite DB      : {DB_PATH}")


if __name__ == "__main__":
    clean_and_load()
