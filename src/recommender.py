"""
Step 5A: Smart Mood Playlist & Song DNA Recommender Engine
----------------------------------------------------------
Uses MinMaxScaler + Cosine Similarity over 7 Audio DNA features to:
  1. Generate a Top-N playlist matching any custom Mood Slider profile or preset.
  2. Find the Top-N most musically similar tracks to any chosen Spotify track.
"""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MinMaxScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CLEAN_CSV = PROJECT_ROOT / "data" / "processed" / "spotify_clean.csv"

MOOD_FEATURES = [
    "danceability",
    "energy",
    "valence",
    "acousticness",
    "instrumentalness",
    "speechiness",
    "tempo",
]

RADAR_FEATURES = [
    "danceability",
    "energy",
    "valence",
    "acousticness",
    "instrumentalness",
    "speechiness",
]

PRESET_MOODS: dict[str, dict[str, float]] = {
    "Deep Study & Focus": {
        "danceability": 0.35,
        "energy": 0.20,
        "valence": 0.25,
        "acousticness": 0.85,
        "instrumentalness": 0.80,
        "speechiness": 0.04,
        "tempo": 95.0,
    },
    "Gym Workout & Pump": {
        "danceability": 0.70,
        "energy": 0.90,
        "valence": 0.60,
        "acousticness": 0.05,
        "instrumentalness": 0.05,
        "speechiness": 0.08,
        "tempo": 140.0,
    },
    "Happy Party Vibes": {
        "danceability": 0.85,
        "energy": 0.82,
        "valence": 0.88,
        "acousticness": 0.10,
        "instrumentalness": 0.02,
        "speechiness": 0.08,
        "tempo": 124.0,
    },
    "Late Night Chill": {
        "danceability": 0.55,
        "energy": 0.35,
        "valence": 0.35,
        "acousticness": 0.68,
        "instrumentalness": 0.10,
        "speechiness": 0.05,
        "tempo": 98.0,
    },
    "Rainy Day & Melancholic": {
        "danceability": 0.42,
        "energy": 0.28,
        "valence": 0.15,
        "acousticness": 0.72,
        "instrumentalness": 0.08,
        "speechiness": 0.04,
        "tempo": 90.0,
    },
}


class SpotifyRecommender:
    """Fast vector-based Spotify recommender powered by Cosine Similarity."""

    def __init__(self, df: pd.DataFrame) -> None:
        self.df = df.reset_index(drop=True).copy()
        self.scaler = MinMaxScaler()
        self.feature_matrix = self.scaler.fit_transform(self.df[MOOD_FEATURES].values)

    def recommend_by_mood(
        self,
        mood_profile: dict[str, float],
        top_n: int = 15,
        genres: list[str] | None = None,
        min_popularity: int = 35,
        allow_explicit: bool = True,
    ) -> pd.DataFrame:
        """Recommend tracks closest in Audio DNA to a target mood dictionary."""
        mask = self.df["popularity"] >= min_popularity
        if genres:
            mask &= self.df["track_genre"].isin(genres)
        if not allow_explicit:
            mask &= self.df["explicit"] == 0

        candidate_idx = np.where(mask)[0]
        if len(candidate_idx) == 0:
            # Fallback: relax popularity threshold if filter is too strict
            mask = pd.Series(True, index=self.df.index)
            if genres:
                mask &= self.df["track_genre"].isin(genres)
            if not allow_explicit:
                mask &= self.df["explicit"] == 0
            candidate_idx = np.where(mask)[0]

        if len(candidate_idx) == 0:
            return pd.DataFrame()

        target_vec = np.array([[mood_profile[f] for f in MOOD_FEATURES]], dtype=float)
        target_scaled = self.scaler.transform(target_vec)

        sims = cosine_similarity(target_scaled, self.feature_matrix[candidate_idx]).ravel()
        top_local = np.argsort(sims)[::-1][:top_n]
        chosen_idx = candidate_idx[top_local]

        result = self.df.iloc[chosen_idx].copy()
        result["match_score_pct"] = (sims[top_local] * 100).round(2)
        return result.reset_index(drop=True)

    def recommend_similar_songs(
        self,
        track_id: str,
        top_n: int = 10,
        min_popularity: int = 20,
        same_genre_only: bool = False,
    ) -> tuple[pd.Series | None, pd.DataFrame]:
        """Given a track_id, return the seed track and Top-N most similar songs."""
        matches = self.df.index[self.df["track_id"] == track_id].tolist()
        if not matches:
            return None, pd.DataFrame()

        seed_idx = matches[0]
        seed_track = self.df.iloc[seed_idx]

        mask = (self.df.index != seed_idx) & (self.df["popularity"] >= min_popularity)
        if same_genre_only:
            mask &= self.df["track_genre"] == seed_track["track_genre"]

        candidate_idx = np.where(mask)[0]
        if len(candidate_idx) == 0:
            candidate_idx = np.where(self.df.index != seed_idx)[0]

        seed_vec = self.feature_matrix[seed_idx : seed_idx + 1]
        sims = cosine_similarity(seed_vec, self.feature_matrix[candidate_idx]).ravel()
        top_local = np.argsort(sims)[::-1][:top_n]
        chosen_idx = candidate_idx[top_local]

        result = self.df.iloc[chosen_idx].copy()
        result["match_score_pct"] = (sims[top_local] * 100).round(2)
        return seed_track, result.reset_index(drop=True)


if __name__ == "__main__":
    df_clean = pd.read_csv(CLEAN_CSV)
    rec = SpotifyRecommender(df_clean)

    print("=== TEST 1: MOOD PLAYLIST ('Gym Workout & Pump') ===")
    gym_playlist = rec.recommend_by_mood(PRESET_MOODS["Gym Workout & Pump"], top_n=5, min_popularity=60)
    print(
        gym_playlist[
            ["track_name", "artists", "track_genre", "popularity", "energy", "tempo", "match_score_pct"]
        ].to_string(index=False)
    )

    print("\n=== TEST 2: SIMILAR SONGS TO TOP POPULAR TRACK ===")
    top_track_id = df_clean.sort_values("popularity", ascending=False).iloc[0]["track_id"]
    seed, similar = rec.recommend_similar_songs(top_track_id, top_n=5, min_popularity=50)
    print(f"Seed Song: {seed['track_name']} - {seed['artists']} ({seed['track_genre']}, Pop: {seed['popularity']}, Vibe: {seed['vibe_label']})")
    print(
        similar[
            ["track_name", "artists", "track_genre", "popularity", "vibe_label", "match_score_pct"]
        ].to_string(index=False)
    )
