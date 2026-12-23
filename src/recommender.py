"""
Step 3: Simple Mood Playlist & Similar Song Recommender (Cosine Similarity)
---------------------------------------------------------------------------
Scales 7 audio features to 0-1 using MinMaxScaler and uses Cosine Similarity
to find the closest matching songs for any mood profile or selected track.
"""

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MinMaxScaler

# Audio features used for matching moods and songs
MOOD_FEATURES = [
    "danceability",
    "energy",
    "valence",
    "acousticness",
    "instrumentalness",
    "speechiness",
    "tempo",
]

# 0-1 features displayed on the Radar Chart
RADAR_FEATURES = [
    "danceability",
    "energy",
    "valence",
    "acousticness",
    "instrumentalness",
    "speechiness",
]

# Ready-made mood presets for the UI
PRESET_MOODS = {
    "Deep Study & Focus": {
        "danceability": 0.35, "energy": 0.20, "valence": 0.25,
        "acousticness": 0.85, "instrumentalness": 0.80, "speechiness": 0.04, "tempo": 95.0,
    },
    "Gym Workout": {
        "danceability": 0.70, "energy": 0.90, "valence": 0.60,
        "acousticness": 0.05, "instrumentalness": 0.05, "speechiness": 0.08, "tempo": 140.0,
    },
    "Happy Party Vibes": {
        "danceability": 0.85, "energy": 0.82, "valence": 0.88,
        "acousticness": 0.10, "instrumentalness": 0.02, "speechiness": 0.08, "tempo": 124.0,
    },
    "Late Night Chill": {
        "danceability": 0.55, "energy": 0.35, "valence": 0.35,
        "acousticness": 0.68, "instrumentalness": 0.10, "speechiness": 0.05, "tempo": 98.0,
    },
    "Rainy Day & Sad": {
        "danceability": 0.42, "energy": 0.28, "valence": 0.15,
        "acousticness": 0.72, "instrumentalness": 0.08, "speechiness": 0.04, "tempo": 90.0,
    },
}


class SpotifyRecommender:
    """Recommends songs using MinMaxScaler + Cosine Similarity."""

    def __init__(self, df: pd.DataFrame) -> None:
        self.df = df.reset_index(drop=True)
        self.scaler = MinMaxScaler()
        # Scale all 7 audio features into the same 0-1 range
        self.scaled_features = self.scaler.fit_transform(self.df[MOOD_FEATURES].values)

    def recommend_by_mood(
        self,
        mood: dict,
        top_n: int = 15,
        genres: list[str] | None = None,
        min_popularity: int = 40,
        allow_explicit: bool = True,
    ) -> pd.DataFrame:
        """Find Top-N songs closest to the user's selected mood sliders."""
        mask = self.df["popularity"] >= min_popularity
        if genres:
            mask &= self.df["track_genre"].isin(genres)
        if not allow_explicit:
            mask &= self.df["explicit"] == 0

        candidate_idx = np.where(mask)[0]
        if len(candidate_idx) == 0:
            return pd.DataFrame()

        # Scale the user's target mood vector and compare using Cosine Similarity
        target_vec = np.array([[mood[f] for f in MOOD_FEATURES]], dtype=float)
        target_scaled = self.scaler.transform(target_vec)
        scores = cosine_similarity(target_scaled, self.scaled_features[candidate_idx]).ravel()

        # Pick Top-N highest similarity matches
        best_local = np.argsort(scores)[::-1][:top_n]
        chosen_idx = candidate_idx[best_local]

        result = self.df.iloc[chosen_idx].copy()
        result["match_pct"] = (scores[best_local] * 100).round(1)
        return result.reset_index(drop=True)

    def recommend_similar_songs(
        self,
        track_id: str,
        top_n: int = 10,
        same_genre_only: bool = False,
    ) -> tuple[pd.Series | None, pd.DataFrame]:
        """Find Top-N songs musically closest to a chosen song."""
        matches = self.df.index[self.df["track_id"] == track_id].tolist()
        if not matches:
            return None, pd.DataFrame()

        seed_idx = matches[0]
        seed_song = self.df.iloc[seed_idx]

        # Exclude the selected song itself
        mask = (self.df.index != seed_idx) & (self.df["popularity"] >= 25)
        if same_genre_only:
            mask &= self.df["track_genre"] == seed_song["track_genre"]

        candidate_idx = np.where(mask)[0]
        if len(candidate_idx) == 0:
            candidate_idx = np.where(self.df.index != seed_idx)[0]

        seed_vec = self.scaled_features[seed_idx : seed_idx + 1]
        scores = cosine_similarity(seed_vec, self.scaled_features[candidate_idx]).ravel()

        best_local = np.argsort(scores)[::-1][:top_n]
        chosen_idx = candidate_idx[best_local]

        result = self.df.iloc[chosen_idx].copy()
        result["match_pct"] = (scores[best_local] * 100).round(1)
        return seed_song, result.reset_index(drop=True)
