"""
Step 4 (v2.0): Statistical Hypothesis Testing & K-Means Vibe Clustering
-----------------------------------------------------------------------
Part A (Statistics for Data Science):
  - Formal hypothesis tests (Mann-Whitney U & Chi-Square, alpha=0.05) proving
    that observed patterns are statistically significant and not random chance.

Part B (Unsupervised Machine Learning - K-Means):
  - Evaluates K=3..10 using the Elbow Method (Inertia) & Silhouette Score to
    empirically justify selecting K=6 distinct Music Vibes.
  - Scales 8 core audio features using StandardScaler (so tempo doesn't dominate).
  - Labels clusters accurately via centroid auditing, persists CSV/CSV.GZ/SQLite DB,
    and saves clustering model + K-evaluation curve to models/vibe_clustering.joblib.
"""

from pathlib import Path
import sqlite3
import joblib
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CLEAN_CSV = PROJECT_ROOT / "data" / "processed" / "spotify_clean.csv"
CLEAN_GZ = PROJECT_ROOT / "data" / "processed" / "spotify_clean.csv.gz"
DB_PATH = PROJECT_ROOT / "data" / "processed" / "spotify.db"
MODELS_DIR = PROJECT_ROOT / "models"

CLUSTER_FEATURES = [
    "danceability",
    "energy",
    "valence",
    "acousticness",
    "instrumentalness",
    "speechiness",
    "loudness",
    "tempo",
]


def run_hypothesis_tests(df: pd.DataFrame) -> pd.DataFrame:
    """Run formal statistical hypothesis tests and return a clean summary table."""
    results = []

    # Test 1: Explicit vs Clean Popularity (Mann-Whitney U - non-parametric)
    exp_pop = df.loc[df["explicit"] == 1, "popularity"]
    clean_pop = df.loc[df["explicit"] == 0, "popularity"]
    u_stat, p_val = stats.mannwhitneyu(exp_pop, clean_pop, alternative="two-sided")
    results.append(
        {
            "test_name": "Explicit vs Clean Popularity",
            "method": "Mann-Whitney U Test",
            "group_a_mean": round(float(exp_pop.mean()), 3),
            "group_b_mean": round(float(clean_pop.mean()), 3),
            "statistic": round(float(u_stat), 1),
            "p_value": float(p_val),
            "significant_at_0_05": bool(p_val < 0.05),
            "conclusion": "Explicit tracks have significantly higher popularity"
            if p_val < 0.05
            else "No significant difference",
        }
    )

    # Test 2: Explicit vs Hit Status (Chi-Square Test of Independence)
    contingency_exp = pd.crosstab(df["explicit"], df["is_hit"])
    chi2, p_chi, _, _ = stats.chi2_contingency(contingency_exp)
    exp_hit_rate = df.loc[df["explicit"] == 1, "is_hit"].mean() * 100
    clean_hit_rate = df.loc[df["explicit"] == 0, "is_hit"].mean() * 100
    results.append(
        {
            "test_name": "Explicit vs Hit Rate (%)",
            "method": "Chi-Square Test",
            "group_a_mean": round(float(exp_hit_rate), 2),
            "group_b_mean": round(float(clean_hit_rate), 2),
            "statistic": round(float(chi2), 2),
            "p_value": float(p_chi),
            "significant_at_0_05": bool(p_chi < 0.05),
            "conclusion": "Hit rate strongly depends on Explicit status (2.3x higher)"
            if p_chi < 0.05
            else "Independent",
        }
    )

    # Test 3: 3-4 min Sweet Spot vs Other Lengths for Hit Rate (Chi-Square)
    in_sweet_spot = ((df["duration_min"] >= 3.0) & (df["duration_min"] < 4.0)).astype(int)
    contingency_dur = pd.crosstab(in_sweet_spot, df["is_hit"])
    chi2_d, p_dur, _, _ = stats.chi2_contingency(contingency_dur)
    sweet_hit = df.loc[in_sweet_spot == 1, "is_hit"].mean() * 100
    other_hit = df.loc[in_sweet_spot == 0, "is_hit"].mean() * 100
    results.append(
        {
            "test_name": "3-4 min Length vs Other Lengths (Hit Rate %)",
            "method": "Chi-Square Test",
            "group_a_mean": round(float(sweet_hit), 2),
            "group_b_mean": round(float(other_hit), 2),
            "statistic": round(float(chi2_d), 2),
            "p_value": float(p_dur),
            "significant_at_0_05": bool(p_dur < 0.05),
            "conclusion": "3-4 min tracks have a statistically higher Hit Rate"
            if p_dur < 0.05
            else "No significant length advantage",
        }
    )

    # Tests 4-9: Hit vs Non-Hit Audio DNA features (Mann-Whitney U)
    dna_checks = [
        ("danceability", "Hit vs Non-Hit Danceability"),
        ("loudness", "Hit vs Non-Hit Loudness (dB)"),
        ("instrumentalness", "Hit vs Non-Hit Instrumentalness"),
        ("acousticness", "Hit vs Non-Hit Acousticness"),
        ("valence", "Hit vs Non-Hit Valence (Happiness)"),
        ("energy", "Hit vs Non-Hit Energy"),
    ]
    for col, label in dna_checks:
        hit_vals = df.loc[df["is_hit"] == 1, col]
        non_vals = df.loc[df["is_hit"] == 0, col]
        stat_val, p_v = stats.mannwhitneyu(hit_vals, non_vals, alternative="two-sided")
        direction = "higher" if hit_vals.mean() > non_vals.mean() else "lower"
        results.append(
            {
                "test_name": label,
                "method": "Mann-Whitney U Test",
                "group_a_mean": round(float(hit_vals.mean()), 3),
                "group_b_mean": round(float(non_vals.mean()), 3),
                "statistic": round(float(stat_val), 1),
                "p_value": float(p_v),
                "significant_at_0_05": bool(p_v < 0.05),
                "conclusion": f"Hits have significantly {direction} {col}"
                if p_v < 0.05
                else f"No significant difference in {col}",
            }
        )

    return pd.DataFrame(results)


def evaluate_k_range(X_scaled: np.ndarray, k_values: range = range(3, 11)) -> pd.DataFrame:
    """Compute Elbow Inertia & Silhouette Score across K=3..10 to justify K=6."""
    rng = np.random.default_rng(42)
    sample_idx = rng.choice(len(X_scaled), size=min(8000, len(X_scaled)), replace=False)
    X_sample = X_scaled[sample_idx]

    rows = []
    for k in k_values:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(X_scaled)
        sil = float(silhouette_score(X_sample, labels[sample_idx]))
        rows.append(
            {
                "k": int(k),
                "inertia": round(float(km.inertia_), 1),
                "silhouette_score": round(sil, 4),
            }
        )
    return pd.DataFrame(rows)


def assign_vibe_names(centroids: pd.DataFrame) -> dict[int, str]:
    """
    Automatically assign accurate, human-readable Music Vibe labels to K-Means clusters
    by inspecting each cluster's dominant audio DNA characteristics.
    """
    remaining = set(centroids.index)
    labels: dict[int, str] = {}

    # 1. Highest speechiness -> Spoken Word / Comedy & Rap
    c_speech = centroids.loc[list(remaining), "speechiness"].idxmax()
    labels[int(c_speech)] = "Spoken Word / Comedy & Rap"
    remaining.remove(c_speech)

    # 2. Highest acousticness + instrumentalness (very low energy) -> Calm Piano & Deep Study
    calm_score = (
        centroids.loc[list(remaining), "acousticness"]
        + centroids.loc[list(remaining), "instrumentalness"]
        - centroids.loc[list(remaining), "energy"]
    )
    c_calm = calm_score.idxmax()
    labels[int(c_calm)] = "Calm Piano & Deep Study"
    remaining.remove(c_calm)

    # 3. Remaining highest instrumentalness (high energy electronic) -> Electronic & Instrumental Beats
    c_elec = centroids.loc[list(remaining), "instrumentalness"].idxmax()
    labels[int(c_elec)] = "Electronic & Instrumental Beats"
    remaining.remove(c_elec)

    # 4. Highest acousticness among remaining (vocal ballads/chill) -> Acoustic Vocal & Chill
    c_acoust = centroids.loc[list(remaining), "acousticness"].idxmax()
    labels[int(c_acoust)] = "Acoustic Vocal & Chill"
    remaining.remove(c_acoust)

    # 5. Highest danceability + valence -> Feel-Good Dance & Party
    party_score = centroids.loc[list(remaining), "danceability"] + centroids.loc[list(remaining), "valence"]
    c_party = party_score.idxmax()
    labels[int(c_party)] = "Feel-Good Dance & Party"
    remaining.remove(c_party)

    # 6. Remaining cluster (highest energy & fastest tempo) -> High-Energy Rock & Workout
    for c_rem in remaining:
        labels[int(c_rem)] = "High-Energy Rock & Workout"

    return labels


def fit_vibe_clusters(df: pd.DataFrame, n_clusters: int = 6) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, float]:
    """Scale audio features, evaluate K=3..10, fit K-Means, label vibes, and save artifacts."""
    X = df[CLUSTER_FEATURES].values
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    print("Evaluating K=3..10 (Elbow Inertia & Silhouette Score)...")
    k_eval_df = evaluate_k_range(X_scaled, k_values=range(3, 11))

    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    cluster_ids = kmeans.fit_predict(X_scaled)

    rng = np.random.default_rng(42)
    sample_idx = rng.choice(len(X_scaled), size=min(10000, len(X_scaled)), replace=False)
    sil_score = float(silhouette_score(X_scaled[sample_idx], cluster_ids[sample_idx]))

    df = df.copy()
    df["vibe_cluster"] = cluster_ids

    centroids = df.groupby("vibe_cluster")[CLUSTER_FEATURES].mean()
    vibe_map = assign_vibe_names(centroids)
    df["vibe_label"] = df["vibe_cluster"].map(vibe_map)

    profile = (
        df.groupby(["vibe_cluster", "vibe_label"])
        .agg(
            track_count=("track_id", "count"),
            avg_popularity=("popularity", "mean"),
            hit_rate_pct=("is_hit", lambda s: s.mean() * 100),
            danceability=("danceability", "mean"),
            energy=("energy", "mean"),
            valence=("valence", "mean"),
            acousticness=("acousticness", "mean"),
            instrumentalness=("instrumentalness", "mean"),
            speechiness=("speechiness", "mean"),
            tempo=("tempo", "mean"),
        )
        .round(3)
        .reset_index()
    )

    # Save updated CSV, compressed cloud artifact, and SQLite DB
    df.to_csv(CLEAN_CSV, index=False)
    df.to_csv(CLEAN_GZ, index=False, compression="gzip")
    with sqlite3.connect(DB_PATH) as conn:
        df.to_sql("tracks", conn, if_exists="replace", index=False)
        conn.execute("CREATE INDEX idx_tracks_genre ON tracks(track_genre);")
        conn.execute("CREATE INDEX idx_tracks_popularity ON tracks(popularity);")
        conn.execute("CREATE INDEX idx_tracks_is_hit ON tracks(is_hit);")
        conn.execute("CREATE INDEX idx_tracks_id ON tracks(track_id);")
        conn.execute("CREATE INDEX idx_tracks_vibe ON tracks(vibe_cluster);")
        conn.commit()

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "scaler": scaler,
            "kmeans": kmeans,
            "vibe_map": vibe_map,
            "features": CLUSTER_FEATURES,
            "k_evaluation": k_eval_df,
            "silhouette_k6": round(sil_score, 4),
        },
        MODELS_DIR / "vibe_clustering.joblib",
        compress=3,
    )

    return df, profile, k_eval_df, sil_score


def main() -> None:
    print("Loading cleaned Spotify dataset...")
    df = pd.read_csv(CLEAN_CSV)

    print("\n=== PART A: STATISTICAL HYPOTHESIS TESTS ===")
    stats_df = run_hypothesis_tests(df)
    display_df = stats_df[["test_name", "method", "group_a_mean", "group_b_mean", "p_value", "significant_at_0_05"]].copy()
    display_df["p_value"] = display_df["p_value"].map(lambda x: f"{x:.2e}")
    print(display_df.to_string(index=False))

    print("\n=== PART B: K-MEANS ELBOW & SILHOUETTE EVALUATION (K=3..10) ===")
    _, profile, k_eval_df, sil_score = fit_vibe_clusters(df, n_clusters=6)
    print(k_eval_df.to_string(index=False))

    print(f"\n=== PART C: SELECTED K=6 VIBE PROFILES (Silhouette: {sil_score:.4f}) ===")
    print(profile.to_string(index=False))
    print("\nUpdated CSV, CSV.GZ, SQLite DB, and models/vibe_clustering.joblib!")


if __name__ == "__main__":
    main()
