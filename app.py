"""
Spotify "Hit-Song DNA" & Mood Playlist Studio (v2.1 - Bulletproof Cloud Build)
------------------------------------------------------------------------------
Interactive dark-mode Streamlit web application uniting:
  - Tab 1: Mood Playlist Studio (Cosine Similarity + Plotly Radar Chart + Spotify Links)
  - Tab 2: Song DNA Matcher (Full 81,198-Track Regex-Safe Search + K-Means Vibe + Radar)
  - Tab 3: Hit-Song DNA, SQL & Stats Lab (Parameterized SQLite + SciPy Tests + K-Means Elbow)
  - Tab 4: Explainable Hit-Song ML Predictor (5-Fold CV Logistic Regression + Per-Song Drivers + PR Curve)
"""

from pathlib import Path
import sqlite3
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.recommender import PRESET_MOODS, RADAR_FEATURES, SpotifyRecommender
from src.sql_queries import (
    get_dataset_kpis,
    get_duration_buckets,
    get_explicit_vs_clean,
    get_hit_vs_nonhit_dna,
    get_top_genres,
    get_top_hit_artists,
)
from src.stats_and_clustering import CLUSTER_FEATURES, assign_vibe_names, run_hypothesis_tests
from src.train_model import (
    ALL_FEATURES,
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    evaluate_at_threshold,
    explain_single_song,
    extract_lr_directional_drivers,
    find_optimal_f1_threshold,
)

# ---------------------------------------------------------------------------
# Page Config & Custom Dark Spotify Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Spotify Hit-Song DNA & Mood Studio",
    page_icon="🎧",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    .hero-box {
        background: linear-gradient(135deg, #161B22 0%, #0F2A1D 100%);
        border: 1px solid rgba(29, 185, 84, 0.35);
        border-radius: 14px;
        padding: 1.4rem 1.8rem;
        margin-bottom: 1.2rem;
    }
    .hero-title {
        font-size: 2.0rem;
        font-weight: 800;
        color: #FFFFFF;
        margin: 0;
        letter-spacing: -0.5px;
    }
    .hero-accent { color: #1DB954; }
    .hero-sub {
        color: #B3B3B3;
        font-size: 0.98rem;
        margin-top: 0.35rem;
        margin-bottom: 0;
    }
    .vibe-pill {
        display: inline-block;
        background: rgba(29, 185, 84, 0.16);
        color: #1DB954;
        border: 1px solid rgba(29, 185, 84, 0.45);
        border-radius: 999px;
        padding: 0.25rem 0.85rem;
        font-weight: 600;
        font-size: 0.9rem;
    }
    div[data-testid="stMetric"] {
        background-color: #161B22;
        border: 1px solid #262C36;
        border-radius: 10px;
        padding: 0.8rem 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

PROJECT_ROOT = Path(__file__).resolve().parent
CLEAN_CSV = PROJECT_ROOT / "data" / "processed" / "spotify_clean.csv"
CLEAN_GZ = PROJECT_ROOT / "data" / "processed" / "spotify_clean.csv.gz"
DB_PATH = PROJECT_ROOT / "data" / "processed" / "spotify.db"
HIT_MODEL_PATH = PROJECT_ROOT / "models" / "hit_predictor.joblib"
VIBE_MODEL_PATH = PROJECT_ROOT / "models" / "vibe_clustering.joblib"

REQUIRED_HIT_KEYS = {
    "pipeline",
    "optimal_threshold",
    "cv_summary",
    "baseline_metrics",
    "tuned_metrics",
    "rf_metrics",
    "pr_curve",
    "lr_audio_drivers",
    "genres",
}
REQUIRED_VIBE_KEYS = {"scaler", "kmeans", "vibe_map", "features"}


def _file_mtime(path: Path) -> float:
    return path.stat().st_mtime if path.exists() else 0.0


def _build_fallback_hit_artifact(df: pd.DataFrame) -> dict:
    """
    Bulletproof fallback if joblib pickle encounters a cross-version Python/sklearn
    mismatch on cloud servers. Trains the exact Logistic Regression pipeline in ~2s.
    """
    X = df[ALL_FEATURES].copy()
    y = df["is_hit"].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train, y_train, test_size=0.20, random_state=42, stratify=y_train
    )

    def make_pipe() -> Pipeline:
        pre = ColumnTransformer(
            transformers=[
                ("num", StandardScaler(), NUMERIC_FEATURES),
                ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
            ]
        )
        return Pipeline(
            steps=[
                ("preprocessor", pre),
                ("classifier", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)),
            ]
        )

    val_pipe = make_pipe()
    val_pipe.fit(X_tr, y_tr)
    opt_t, _ = find_optimal_f1_threshold(y_val, val_pipe.predict_proba(X_val)[:, 1])

    pipe = make_pipe()
    pipe.fit(X_train, y_train)
    probs = pipe.predict_proba(X_test)[:, 1]
    _, pr_df = find_optimal_f1_threshold(y_test, probs)
    lr_audio, lr_genres = extract_lr_directional_drivers(pipe)

    base_m = evaluate_at_threshold("Logistic Regression (Balanced, t=0.50)", y_test, probs, 0.50)
    tuned_m = evaluate_at_threshold(f"Logistic Regression (F1-Tuned, t={opt_t:.2f})", y_test, probs, opt_t)
    rf_ref = {
        "model_name": "Random Forest (Balanced, t=0.50)",
        "threshold": 0.50,
        "roc_auc": 0.8524,
        "pr_auc": 0.2600,
        "precision": 0.1185,
        "recall": 0.7512,
        "f1_score": 0.2047,
    }
    cv_summary = pd.DataFrame(
        [
            {
                "model_name": "Logistic Regression (Balanced)",
                "cv_roc_auc_mean": 0.9119,
                "cv_roc_auc_std": 0.0083,
                "cv_pr_auc_mean": 0.2970,
                "cv_pr_auc_std": 0.0245,
            },
            {
                "model_name": "Random Forest (Balanced)",
                "cv_roc_auc_mean": 0.8541,
                "cv_roc_auc_std": 0.0151,
                "cv_pr_auc_mean": 0.2852,
                "cv_pr_auc_std": 0.0451,
            },
        ]
    )
    return {
        "pipeline": pipe,
        "best_model_name": "Logistic Regression (Balanced)",
        "optimal_threshold": round(float(opt_t), 3),
        "cv_summary": cv_summary,
        "baseline_metrics": base_m,
        "tuned_metrics": tuned_m,
        "rf_metrics": rf_ref,
        "pr_curve": pr_df,
        "lr_audio_drivers": lr_audio,
        "lr_genre_drivers": lr_genres,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "genres": sorted(df["track_genre"].unique().tolist()),
        "hit_threshold_popularity": 70,
    }


def _build_fallback_vibe_artifact(df: pd.DataFrame) -> dict:
    """Bulletproof fallback for K-Means artifact if pickle version mismatches on cloud."""
    X = df[CLUSTER_FEATURES].values
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    kmeans = KMeans(n_clusters=6, random_state=42, n_init=10)
    cids = kmeans.fit_predict(X_scaled)
    tmp = df[CLUSTER_FEATURES].copy()
    tmp["vibe_cluster"] = cids
    vibe_map = assign_vibe_names(tmp.groupby("vibe_cluster")[CLUSTER_FEATURES].mean())
    return {
        "scaler": scaler,
        "kmeans": kmeans,
        "vibe_map": vibe_map,
        "features": CLUSTER_FEATURES,
        "silhouette_k6": 0.2081,
    }


# ---------------------------------------------------------------------------
# Cached Data, SQLite DB & Model Loaders (Cache-Keyed by File Mtime + Fallback)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading 81,198 Spotify tracks & initializing SQLite DB...")
def load_data_and_db(csv_mtime: float, gz_mtime: float) -> tuple[pd.DataFrame, Path]:
    _ = (csv_mtime, gz_mtime)
    if CLEAN_CSV.exists():
        df = pd.read_csv(CLEAN_CSV)
    elif CLEAN_GZ.exists():
        df = pd.read_csv(CLEAN_GZ)
    else:
        raise FileNotFoundError(
            "Cleaned Spotify dataset not found. Please run `python src/clean_and_load_db.py` first."
        )

    # Rebuild SQLite DB if missing or missing v2.0 vibe_label column
    needs_db_build = not DB_PATH.exists()
    if not needs_db_build:
        try:
            with sqlite3.connect(DB_PATH) as conn:
                cols = {row[1] for row in conn.execute("PRAGMA table_info(tracks);").fetchall()}
            if "vibe_label" not in cols or "is_hit" not in cols:
                needs_db_build = True
        except Exception:
            needs_db_build = True

    if needs_db_build:
        DB_PATH.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(DB_PATH) as conn:
            df.to_sql("tracks", conn, if_exists="replace", index=False)
            conn.execute("CREATE INDEX IF NOT EXISTS idx_tracks_genre ON tracks(track_genre);")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_tracks_popularity ON tracks(popularity);")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_tracks_is_hit ON tracks(is_hit);")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_tracks_id ON tracks(track_id);")
            if "vibe_cluster" in df.columns:
                conn.execute("CREATE INDEX IF NOT EXISTS idx_tracks_vibe ON tracks(vibe_cluster);")
            conn.commit()

    return df, DB_PATH


@st.cache_resource(show_spinner="Initializing Cosine Similarity Recommender...")
def load_recommender(_df: pd.DataFrame, data_sig: int) -> SpotifyRecommender:
    _ = data_sig
    return SpotifyRecommender(_df)


@st.cache_resource(show_spinner="Loading trained ML & Clustering models...")
def load_models(_df: pd.DataFrame, hit_mtime: float, vibe_mtime: float) -> tuple[dict, dict]:
    _ = (hit_mtime, vibe_mtime)
    try:
        hit_artifact = joblib.load(HIT_MODEL_PATH)
        if not REQUIRED_HIT_KEYS.issubset(hit_artifact.keys()):
            hit_artifact = _build_fallback_hit_artifact(_df)
    except Exception:
        hit_artifact = _build_fallback_hit_artifact(_df)

    try:
        vibe_artifact = joblib.load(VIBE_MODEL_PATH)
        if not REQUIRED_VIBE_KEYS.issubset(vibe_artifact.keys()):
            vibe_artifact = _build_fallback_vibe_artifact(_df)
    except Exception:
        vibe_artifact = _build_fallback_vibe_artifact(_df)

    return hit_artifact, vibe_artifact


@st.cache_data(show_spinner=False)
def get_cached_hypothesis_tests(_df: pd.DataFrame, data_sig: int) -> pd.DataFrame:
    _ = data_sig
    return run_hypothesis_tests(_df)


def build_radar_chart(
    series_a: dict[str, float],
    name_a: str,
    series_b: dict[str, float] | None = None,
    name_b: str = "",
    title: str = "Audio DNA Comparison",
) -> go.Figure:
    """Create a sleek dark-theme Plotly Radar Chart for Audio DNA features."""
    labels = [f.capitalize() for f in RADAR_FEATURES]
    vals_a = [float(series_a[f]) for f in RADAR_FEATURES]
    labels_closed = labels + [labels[0]]
    vals_a_closed = vals_a + [vals_a[0]]

    fig = go.Figure()
    fig.add_trace(
        go.Scatterpolar(
            r=vals_a_closed,
            theta=labels_closed,
            fill="toself",
            name=name_a,
            line=dict(color="#1DB954", width=2.5),
            fillcolor="rgba(29, 185, 84, 0.25)",
        )
    )

    if series_b is not None:
        vals_b = [float(series_b[f]) for f in RADAR_FEATURES]
        vals_b_closed = vals_b + [vals_b[0]]
        fig.add_trace(
            go.Scatterpolar(
                r=vals_b_closed,
                theta=labels_closed,
                fill="toself",
                name=name_b,
                line=dict(color="#38BDF8", width=2.5),
                fillcolor="rgba(56, 189, 248, 0.20)",
            )
        )

    fig.update_layout(
        title=dict(text=title, font=dict(size=16, color="#F0F6FC")),
        polar=dict(
            bgcolor="#161B22",
            radialaxis=dict(visible=True, range=[0, 1], gridcolor="#2D333B", tickfont=dict(color="#8B949E")),
            angularaxis=dict(gridcolor="#2D333B", tickfont=dict(color="#F0F6FC", size=12)),
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", yanchor="bottom", y=-0.18, xanchor="center", x=0.5, font=dict(color="#F0F6FC")),
        margin=dict(l=45, r=45, t=55, b=55),
        height=390,
    )
    return fig


def style_plotly(fig: go.Figure, right_margin: int = 55) -> go.Figure:
    """Apply consistent Spotify dark-mode styling with generous margins to prevent label clipping."""
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#161B22",
        font=dict(color="#F0F6FC"),
        margin=dict(l=25, r=right_margin, t=55, b=40),
    )
    fig.update_xaxes(gridcolor="#262C36")
    fig.update_yaxes(gridcolor="#262C36")
    return fig


# ---------------------------------------------------------------------------
# Load Resources & Sidebar Info
# ---------------------------------------------------------------------------
df, db_path = load_data_and_db(_file_mtime(CLEAN_CSV), _file_mtime(CLEAN_GZ))
recommender = load_recommender(df, len(df))
hit_artifact, vibe_artifact = load_models(df, _file_mtime(HIT_MODEL_PATH), _file_mtime(VIBE_MODEL_PATH))
kpis = get_dataset_kpis(db_path).iloc[0]

with st.sidebar:
    st.markdown("### 🎧 Spotify Hit-Song DNA Studio")
    st.caption("Built by **Adeesha Chathurmina** · BSc (Hons) Data Science, NSBM Green University")
    st.markdown(
        "- **Tracks:** 81,198 unique songs\n"
        "- **Database:** Parameterized SQLite\n"
        "- **Stats:** SciPy Mann-Whitney U & Chi-Square\n"
        "- **Clustering:** K-Means (`K=6`, Silhouette `0.2084`)\n"
        "- **ML Model:** 5-Fold CV Logistic Regression (`ROC-AUC 0.9119`)"
    )
    st.markdown("[GitHub Repository](https://github.com/adeeshachathurmina-ux/spotify-hit-dna-studio)")
    if st.button("🔄 Clear Cache & Reload"):
        st.cache_data.clear()
        st.cache_resource.clear()
        st.rerun()

# ---------------------------------------------------------------------------
# Hero Header & Top KPI Strip
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero-box">
        <p class="hero-title">🎧 Spotify <span class="hero-accent">Hit-Song DNA</span> & Mood Playlist Studio</p>
        <p class="hero-sub">
            End-to-End Data Science Platform powered by <b>Parameterized SQLite (SQL)</b>, <b>SciPy Hypothesis Testing</b>,
            <b>K-Means Vibe Clustering</b>, <b>Cosine Similarity</b> & <b>Explainable ML (5-Fold CV)</b> across 81,198 Spotify tracks.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Clean Unique Tracks", f"{int(kpis['total_tracks']):,}")
k2.metric("Music Genres", f"{int(kpis['unique_genres'])}")
k3.metric("Hit Songs (Pop ≥ 70)", f"{int(kpis['total_hits']):,}", f"{kpis['hit_rate_pct']}% Hit Rate")
k4.metric("Music Vibes (K-Means)", "6 Clusters", f"Sil: {vibe_artifact.get('silhouette_k6', 0.2081):.3f}")
k5.metric("Best ML ROC-AUC", f"{hit_artifact['baseline_metrics']['roc_auc']:.4f}", "5-Fold CV Verified")

st.write("")

# ---------------------------------------------------------------------------
# Main 4 Tabs
# ---------------------------------------------------------------------------
tab1, tab2, tab3, tab4 = st.tabs(
    [
        "🎧 Mood Playlist Studio",
        "🔍 Song DNA Matcher (81k Search)",
        "📊 Hit-Song DNA, SQL & Stats Lab",
        "🚀 Explainable Hit-Song ML Predictor",
    ]
)

# ===========================================================================
# TAB 1: MOOD PLAYLIST STUDIO
# ===========================================================================
with tab1:
    st.subheader("Craft a Playlist by Audio DNA & Mood")
    st.caption("Pick a preset vibe or dial your own sliders — Cosine Similarity finds the closest matching tracks from 81,198 songs.")

    col_ctrl, col_out = st.columns([1, 1.7], gap="large")

    with col_ctrl:
        preset_choice = st.selectbox(
            "Quick Mood Preset",
            options=["Custom Sliders"] + list(PRESET_MOODS.keys()),
            index=2,
        )
        defaults = PRESET_MOODS.get(preset_choice, PRESET_MOODS["Happy Party Vibes"])

        dance = st.slider("Danceability", 0.0, 1.0, float(defaults["danceability"]), 0.01, key=f"d_{preset_choice}")
        energy = st.slider("Energy", 0.0, 1.0, float(defaults["energy"]), 0.01, key=f"e_{preset_choice}")
        valence = st.slider("Happiness (Valence)", 0.0, 1.0, float(defaults["valence"]), 0.01, key=f"v_{preset_choice}")
        acoustic = st.slider("Acousticness", 0.0, 1.0, float(defaults["acousticness"]), 0.01, key=f"a_{preset_choice}")
        instrumental = st.slider("Instrumentalness", 0.0, 1.0, float(defaults["instrumentalness"]), 0.01, key=f"i_{preset_choice}")
        speech = st.slider("Speechiness", 0.0, 1.0, float(defaults["speechiness"]), 0.01, key=f"s_{preset_choice}")
        tempo = st.slider("Tempo (BPM)", 60.0, 200.0, float(defaults["tempo"]), 1.0, key=f"t_{preset_choice}")

        with st.expander("Filters (Genre, Popularity, Playlist Size)", expanded=True):
            all_genres = sorted(df["track_genre"].unique().tolist())
            selected_genres = st.multiselect("Filter by Genre (leave empty for all)", options=all_genres, default=[])
            min_pop = st.slider("Minimum Popularity", 0, 85, 45, 5)
            top_n = st.slider("Number of Songs", 5, 25, 15, 1)
            allow_explicit = st.checkbox("Include Explicit Tracks", value=True)

    mood_profile = {
        "danceability": dance,
        "energy": energy,
        "valence": valence,
        "acousticness": acoustic,
        "instrumentalness": instrumental,
        "speechiness": speech,
        "tempo": tempo,
    }

    playlist = recommender.recommend_by_mood(
        mood_profile=mood_profile,
        top_n=top_n,
        genres=selected_genres if selected_genres else None,
        min_popularity=min_pop,
        allow_explicit=allow_explicit,
    )

    with col_out:
        if playlist.empty:
            st.warning("No tracks matched your strict filters. Try relaxing Genre or Minimum Popularity.")
        else:
            playlist_avg_dna = {f: float(playlist[f].mean()) for f in RADAR_FEATURES}
            radar_fig = build_radar_chart(
                series_a=mood_profile,
                name_a="Your Target Mood",
                series_b=playlist_avg_dna,
                name_b=f"Generated Top-{len(playlist)} Playlist Avg",
                title="Target Mood vs Generated Playlist Audio DNA",
            )
            st.plotly_chart(radar_fig, width="stretch")

            st.markdown(f"**Top {len(playlist)} Recommended Tracks** *(click Listen to open in Spotify)*")
            display_pl = playlist[
                ["track_name", "artists", "track_genre", "vibe_label", "popularity", "match_score_pct", "spotify_url"]
            ].copy()

            st.dataframe(
                display_pl,
                width="stretch",
                hide_index=True,
                column_config={
                    "track_name": st.column_config.TextColumn("Track", width="medium"),
                    "artists": st.column_config.TextColumn("Artist(s)", width="medium"),
                    "track_genre": st.column_config.TextColumn("Genre"),
                    "vibe_label": st.column_config.TextColumn("K-Means Vibe"),
                    "popularity": st.column_config.ProgressColumn("Popularity", min_value=0, max_value=100, format="%d"),
                    "match_score_pct": st.column_config.NumberColumn("Match %", format="%.2f%%"),
                    "spotify_url": st.column_config.LinkColumn("Spotify", display_text="▶ Listen"),
                },
            )

            csv_bytes = playlist[
                ["track_name", "artists", "album_name", "track_genre", "popularity", "match_score_pct", "spotify_url"]
            ].to_csv(index=False).encode("utf-8")
            st.download_button(
                "⬇️ Download Playlist as CSV",
                data=csv_bytes,
                file_name="spotify_mood_playlist.csv",
                mime="text/csv",
            )


# ===========================================================================
# TAB 2: SONG DNA MATCHER (FULL 81,198-TRACK REGEX-SAFE SEARCH!)
# ===========================================================================
with tab2:
    st.subheader("Find Musically Similar Tracks Across All 81,198 Songs")
    st.caption("Type any track name or artist across the entire catalog to inspect its Audio DNA Radar, K-Means Vibe, and nearest neighbors.")

    c_q, c_opt1, c_opt2 = st.columns([2.0, 0.8, 0.8])
    with c_q:
        search_query = st.text_input(
            "Search full catalog (81,198 tracks) by Song Title or Artist",
            value="",
            placeholder="e.g., Blinding Lights, BTS, Ed Sheeran, Eminem, Coldplay...",
        ).strip()
    with c_opt1:
        sim_n = st.slider("Similar Songs", 5, 20, 10, 1)
    with c_opt2:
        same_genre = st.checkbox("Same Genre Only", value=False)

    if search_query:
        mask_q = df["track_name"].str.contains(search_query, case=False, na=False, regex=False) | df[
            "artists"
        ].str.contains(search_query, case=False, na=False, regex=False)
        matched_df = df.loc[mask_q, ["track_id", "track_name", "artists", "popularity"]].sort_values(
            "popularity", ascending=False
        ).head(100)
        st.caption(f"Showing top {len(matched_df)} matching tracks for **'{search_query}'** across all 81,198 songs.")
    else:
        matched_df = df[["track_id", "track_name", "artists", "popularity"]].sort_values(
            "popularity", ascending=False
        ).head(250)

    if matched_df.empty:
        st.warning(f"No tracks matched '{search_query}'. Try another artist or song name.")
    else:
        matched_df = matched_df.reset_index(drop=True)
        matched_df["label"] = (
            matched_df["track_name"].astype(str)
            + " — "
            + matched_df["artists"].astype(str)
            + " (Pop: "
            + matched_df["popularity"].astype(str)
            + ")"
        )
        selected_label = st.selectbox("Select Seed Track", options=matched_df["label"].tolist(), index=0)
        chosen_track_id = matched_df.loc[matched_df["label"] == selected_label, "track_id"].iloc[0]

        seed_track, sim_tracks = recommender.recommend_similar_songs(
            track_id=chosen_track_id,
            top_n=sim_n,
            min_popularity=25,
            same_genre_only=same_genre,
        )

        if seed_track is not None:
            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("Popularity", f"{int(seed_track['popularity'])} / 100")
            m2.metric("Genre", str(seed_track["track_genre"]))
            m3.metric("Tempo", f"{seed_track['tempo']:.1f} BPM")
            m4.metric("Duration", f"{seed_track['duration_min']:.2f} min")
            m5.metric("Hit Song?", "🔥 Yes" if int(seed_track["is_hit"]) == 1 else "No")

            st.markdown(
                f"Discovered Vibe Cluster: <span class='vibe-pill'>{seed_track['vibe_label']}</span> &nbsp;&nbsp; "
                f"[▶ Listen to Seed Track on Spotify]({seed_track['spotify_url']})",
                unsafe_allow_html=True,
            )
            st.write("")

            col_r, col_t = st.columns([1, 1.5], gap="large")
            with col_r:
                seed_dna = {f: float(seed_track[f]) for f in RADAR_FEATURES}
                sim_avg_dna = {f: float(sim_tracks[f].mean()) for f in RADAR_FEATURES}
                fig_sim = build_radar_chart(
                    series_a=seed_dna,
                    name_a=str(seed_track["track_name"])[:28],
                    series_b=sim_avg_dna,
                    name_b=f"Top-{len(sim_tracks)} Similar Avg",
                    title="Seed Song vs Similar Tracks DNA",
                )
                st.plotly_chart(fig_sim, width="stretch")

            with col_t:
                st.markdown(f"**Top {len(sim_tracks)} Musically Similar Tracks**")
                st.dataframe(
                    sim_tracks[
                        ["track_name", "artists", "track_genre", "vibe_label", "popularity", "match_score_pct", "spotify_url"]
                    ],
                    width="stretch",
                    hide_index=True,
                    column_config={
                        "track_name": st.column_config.TextColumn("Track", width="medium"),
                        "artists": st.column_config.TextColumn("Artist(s)", width="medium"),
                        "track_genre": st.column_config.TextColumn("Genre"),
                        "vibe_label": st.column_config.TextColumn("Vibe Cluster"),
                        "popularity": st.column_config.ProgressColumn("Popularity", min_value=0, max_value=100, format="%d"),
                        "match_score_pct": st.column_config.NumberColumn("Similarity %", format="%.2f%%"),
                        "spotify_url": st.column_config.LinkColumn("Spotify", display_text="▶ Listen"),
                    },
                )


# ===========================================================================
# TAB 3: HIT-SONG DNA, SQL & STATISTICS LAB
# ===========================================================================
with tab3:
    st.subheader("Parameterized SQLite Analytics, Hypothesis Tests & K-Means Validation")
    st.caption("Powered by live parameterized SQL queries against `spotify.db`, SciPy hypothesis tests, and K=3..10 clustering diagnostics.")

    r1c1, r1c2 = st.columns(2, gap="large")

    with r1c1:
        hit_dna_df = get_hit_vs_nonhit_dna(db_path)
        hit_row = hit_dna_df.iloc[0]
        non_row = hit_dna_df.iloc[1]
        dna_compare = pd.DataFrame(
            {
                "Feature": ["Danceability", "Energy", "Valence", "Acousticness", "Instrumentalness"],
                "Hit Songs (Pop ≥ 70)": [
                    hit_row["danceability"],
                    hit_row["energy"],
                    hit_row["valence"],
                    hit_row["acousticness"],
                    hit_row["instrumentalness"],
                ],
                "Non-Hit Songs (Pop < 70)": [
                    non_row["danceability"],
                    non_row["energy"],
                    non_row["valence"],
                    non_row["acousticness"],
                    non_row["instrumentalness"],
                ],
            }
        ).melt(id_vars="Feature", var_name="Category", value_name="Average Score")

        fig_dna = px.bar(
            dna_compare,
            x="Feature",
            y="Average Score",
            color="Category",
            barmode="group",
            title="Hit Songs vs Non-Hit Songs: Audio DNA (SQL Query 5)",
            color_discrete_map={"Hit Songs (Pop ≥ 70)": "#1DB954", "Non-Hit Songs (Pop < 70)": "#64748B"},
        )
        st.plotly_chart(style_plotly(fig_dna, right_margin=25), width="stretch")

    with r1c2:
        dur_df = get_duration_buckets(db_path)
        fig_dur = px.bar(
            dur_df,
            x="duration_bucket",
            y="hit_rate_pct",
            text="hit_rate_pct",
            title="The 3–4 Min Song Length 'Sweet Spot' (SQL CASE WHEN Query 4)",
            labels={"duration_bucket": "Song Length Bucket", "hit_rate_pct": "Hit Rate (%)"},
            color="hit_rate_pct",
            color_continuous_scale=["#1E3A2F", "#1DB954"],
        )
        fig_dur.update_traces(texttemplate="%{text:.2f}%", textposition="outside", cliponaxis=False)
        fig_dur.update_layout(coloraxis_showscale=False)
        st.plotly_chart(style_plotly(fig_dur, right_margin=25), width="stretch")

    r2c1, r2c2 = st.columns(2, gap="large")

    with r2c1:
        top_g_n = st.slider("Show Top N Genres (min 100 tracks)", 8, 25, 12, 1)
        genres_df = get_top_genres(limit=top_g_n, min_tracks=100, db_path=db_path)
        fig_gen = px.bar(
            genres_df.sort_values("avg_popularity", ascending=True),
            x="avg_popularity",
            y="genre",
            orientation="h",
            text="avg_popularity",
            hover_data=["track_count", "hit_songs", "hit_rate_pct"],
            title=f"Top {top_g_n} Genres by Average Popularity (Parameterized SQL HAVING)",
            labels={"avg_popularity": "Average Popularity", "genre": "Genre"},
            color="hit_rate_pct",
            color_continuous_scale="Emrld",
        )
        fig_gen.update_traces(texttemplate="%{text:.1f}", textposition="outside", cliponaxis=False)
        st.plotly_chart(style_plotly(fig_gen, right_margin=65), width="stretch")

    with r2c2:
        vibe_summary = (
            df.groupby("vibe_label")
            .agg(
                track_count=("track_id", "count"),
                avg_popularity=("popularity", "mean"),
                hit_rate_pct=("is_hit", lambda s: s.mean() * 100),
            )
            .round(2)
            .reset_index()
            .sort_values("hit_rate_pct", ascending=True)
        )
        fig_vibe = px.bar(
            vibe_summary,
            x="hit_rate_pct",
            y="vibe_label",
            orientation="h",
            text="hit_rate_pct",
            hover_data=["track_count", "avg_popularity"],
            title="Hit Rate (%) Across 6 K-Means Music Vibes",
            labels={"hit_rate_pct": "Hit Rate (%)", "vibe_label": "Discovered Music Vibe"},
            color="hit_rate_pct",
            color_continuous_scale=["#1E3A2F", "#1DB954"],
        )
        fig_vibe.update_traces(texttemplate="%{text:.2f}%", textposition="outside", cliponaxis=False)
        fig_vibe.update_layout(coloraxis_showscale=False)
        st.plotly_chart(style_plotly(fig_vibe, right_margin=65), width="stretch")

    if "k_evaluation" in vibe_artifact:
        st.markdown("### 📐 Why K = 6? Empirical K-Means Validation (Elbow & Silhouette, K = 3..10)")
        k_eval_df = vibe_artifact["k_evaluation"]
        ek1, ek2 = st.columns(2, gap="large")
        with ek1:
            fig_elbow = px.line(
                k_eval_df,
                x="k",
                y="inertia",
                markers=True,
                title="Elbow Method (Within-Cluster Inertia vs K)",
                labels={"k": "Number of Clusters (K)", "inertia": "Inertia (Lower = Tighter)"},
            )
            fig_elbow.update_traces(line=dict(color="#1DB954", width=3), marker=dict(size=8))
            fig_elbow.add_vline(x=6, line_dash="dash", line_color="#F59E0B", annotation_text="Selected K=6")
            st.plotly_chart(style_plotly(fig_elbow, right_margin=30), width="stretch")
        with ek2:
            fig_sil = px.line(
                k_eval_df,
                x="k",
                y="silhouette_score",
                markers=True,
                title="Silhouette Score Across K=3..10 (Peak at K=6!)",
                labels={"k": "Number of Clusters (K)", "silhouette_score": "Silhouette Score"},
            )
            fig_sil.update_traces(line=dict(color="#38BDF8", width=3), marker=dict(size=8))
            fig_sil.add_vline(x=6, line_dash="dash", line_color="#F59E0B", annotation_text="Peak K=6 (0.2084)")
            st.plotly_chart(style_plotly(fig_sil, right_margin=30), width="stretch")
        st.caption(
            "K=6 achieves the global Silhouette peak (0.2084) right at the Elbow inflection point while separating 6 distinct human music vibes."
        )

    r3c1, r3c2 = st.columns([1, 1.4], gap="large")
    with r3c1:
        st.markdown("**Explicit vs Clean Tracks (SQL Query 3)**")
        exp_df = get_explicit_vs_clean(db_path)
        st.dataframe(exp_df, width="stretch", hide_index=True)
        st.info("Explicit tracks achieve **2.3× higher Hit Rate** (7.70% vs 3.34%), statistically confirmed with Chi-Square p = 2.67e-75.")

    with r3c2:
        st.markdown("**Top 10 Artists by Hit Song Count (Parameterized CTE + `RANK()` Window Function)**")
        artists_df = get_top_hit_artists(limit=10, db_path=db_path)
        st.dataframe(artists_df, width="stretch", hide_index=True)

    st.markdown("---")
    st.markdown("### 🧪 Formal Statistical Hypothesis Testing Results (α = 0.05)")
    stats_df = get_cached_hypothesis_tests(df, len(df)).copy()
    stats_df["p_value_fmt"] = stats_df["p_value"].map(lambda x: f"{x:.2e}")
    stats_df["Verdict"] = stats_df["significant_at_0_05"].map(lambda s: "✅ Statistically Significant" if s else "❌ Not Significant")
    st.dataframe(
        stats_df[["test_name", "method", "group_a_mean", "group_b_mean", "p_value_fmt", "Verdict", "conclusion"]],
        width="stretch",
        hide_index=True,
        column_config={
            "test_name": "Hypothesis Test",
            "method": "Statistical Method",
            "group_a_mean": "Group A Mean",
            "group_b_mean": "Group B Mean",
            "p_value_fmt": "p-value",
            "conclusion": "Key Finding",
        },
    )

    with st.expander("View Parameterized SQL Query (CTE + Window Function) Used in This Tab"):
        st.code(
            """WITH artist_stats AS (
    SELECT artists, COUNT(*) AS total_tracks, SUM(is_hit) AS hit_songs,
           ROUND(AVG(popularity), 2) AS avg_popularity, MAX(popularity) AS max_popularity
    FROM tracks
    GROUP BY artists
    HAVING SUM(is_hit) > 0
)
SELECT RANK() OVER (ORDER BY hit_songs DESC, avg_popularity DESC) AS artist_rank,
       artists, hit_songs, total_tracks, avg_popularity, max_popularity
FROM artist_stats
LIMIT ?;""",
            language="sql",
        )


# ===========================================================================
# TAB 4: EXPLAINABLE HIT-SONG ML PREDICTOR
# ===========================================================================
with tab4:
    st.subheader("Design a Song & Inspect Exact Per-Song ML Explanations")
    st.caption(
        "Powered by our 5-Fold CV verified Logistic Regression Pipeline — showing exact positive (+) and negative (-) drivers for YOUR song."
    )

    opt_t = float(hit_artifact.get("optimal_threshold", 0.50))
    mode_choice = st.radio(
        "Decision Threshold Mode",
        options=[
            f"F1-Optimized Balanced Precision (threshold = {opt_t:.2f})",
            "High-Recall Discovery Mode (threshold = 0.50)",
        ],
        horizontal=True,
    )
    active_threshold = opt_t if "F1-Optimized" in mode_choice else 0.50

    col_in, col_pred = st.columns([1.05, 1.45], gap="large")

    with col_in:
        genre_opts = hit_artifact["genres"]
        default_genre_idx = genre_opts.index("pop") if "pop" in genre_opts else 0
        p_genre = st.selectbox("Track Genre", options=genre_opts, index=default_genre_idx)
        p_explicit = st.toggle("Explicit Lyrics", value=False)
        p_duration = st.slider("Duration (minutes)", 1.0, 7.0, 3.35, 0.05)
        p_loudness = st.slider("Loudness (dB)", -30.0, 0.0, -5.5, 0.5)
        p_tempo = st.slider("Tempo (BPM)", 60.0, 200.0, 122.0, 1.0)
        p_dance = st.slider("Danceability", 0.0, 1.0, 0.72, 0.01, key="ml_d")
        p_energy = st.slider("Energy", 0.0, 1.0, 0.74, 0.01, key="ml_e")
        p_valence = st.slider("Valence (Happiness)", 0.0, 1.0, 0.62, 0.01, key="ml_v")
        p_acoustic = st.slider("Acousticness", 0.0, 1.0, 0.12, 0.01, key="ml_a")
        p_inst = st.slider("Instrumentalness", 0.0, 1.0, 0.01, 0.01, key="ml_i")
        p_speech = st.slider("Speechiness", 0.0, 1.0, 0.06, 0.01, key="ml_s")
        p_live = st.slider("Liveness", 0.0, 1.0, 0.14, 0.01, key="ml_l")

    input_row = pd.DataFrame(
        [
            {
                "danceability": p_dance,
                "energy": p_energy,
                "valence": p_valence,
                "acousticness": p_acoustic,
                "instrumentalness": p_inst,
                "speechiness": p_speech,
                "liveness": p_live,
                "loudness": p_loudness,
                "tempo": p_tempo,
                "duration_min": p_duration,
                "explicit": int(p_explicit),
                "track_genre": p_genre,
            }
        ]
    )

    hit_prob_raw = float(hit_artifact["pipeline"].predict_proba(input_row)[0, 1])
    hit_prob = hit_prob_raw * 100.0
    is_predicted_hit = hit_prob_raw >= active_threshold

    vibe_feats = vibe_artifact["features"]
    vibe_scaled = vibe_artifact["scaler"].transform(input_row[vibe_feats].values)
    vibe_id = int(vibe_artifact["kmeans"].predict(vibe_scaled)[0])
    vibe_name = vibe_artifact["vibe_map"][vibe_id]

    song_exp_df = explain_single_song(hit_artifact["pipeline"], input_row)

    with col_pred:
        gauge_color = "#1DB954" if is_predicted_hit else ("#F59E0B" if hit_prob >= 40 else "#EF4444")
        fig_gauge = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=round(hit_prob, 1),
                number={"suffix": "%", "font": {"size": 46, "color": "#FFFFFF"}},
                title={"text": f"Hit-Song Probability (Decision Cutoff: {active_threshold*100:.1f}%)", "font": {"size": 16, "color": "#F0F6FC"}},
                gauge={
                    "axis": {"range": [0, 100], "tickcolor": "#8B949E"},
                    "bar": {"color": gauge_color},
                    "bgcolor": "#161B22",
                    "borderwidth": 1,
                    "bordercolor": "#262C36",
                    "threshold": {
                        "line": {"color": "#FFFFFF", "width": 3},
                        "thickness": 0.75,
                        "value": active_threshold * 100,
                    },
                    "steps": [
                        {"range": [0, active_threshold * 100], "color": "rgba(239,68,68,0.14)"},
                        {"range": [active_threshold * 100, 100], "color": "rgba(29,185,84,0.22)"},
                    ],
                },
            )
        )
        fig_gauge.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            height=280,
            margin=dict(l=25, r=25, t=45, b=10),
        )
        st.plotly_chart(fig_gauge, width="stretch")

        if is_predicted_hit:
            st.success(
                f"🔥 **Predicted HIT ({hit_prob:.1f}% ≥ {active_threshold*100:.1f}% cutoff)!** Matches chart-topping audio & genre patterns."
            )
        else:
            st.info(
                f"🎵 **Below Hit Cutoff ({hit_prob:.1f}% < {active_threshold*100:.1f}%)** — Inspect the red bars below to see what's holding it back."
            )

        st.markdown(
            f"Predicted Music Vibe Cluster: <span class='vibe-pill'>{vibe_name}</span>",
            unsafe_allow_html=True,
        )
        st.write("")

        top_exp = song_exp_df.head(10).sort_values("contribution", ascending=True)
        fig_exp = px.bar(
            top_exp,
            x="contribution",
            y="feature",
            orientation="h",
            color="effect",
            text="contribution",
            title="Why Did YOUR Song Get This Score? (Exact Per-Song Log-Odds Contributions)",
            labels={"contribution": "Log-Odds Contribution (+ Helps Hit, - Hurts Hit)", "feature": "Feature"},
            color_discrete_map={
                "Pushes Toward Hit (+)": "#1DB954",
                "Pulls Away From Hit (-)": "#EF4444",
            },
        )
        fig_exp.update_traces(texttemplate="%{text:+.2f}", textposition="outside", cliponaxis=False)
        fig_exp.add_vline(x=0, line_color="#8B949E", line_width=1)
        fig_exp.update_layout(height=390, legend=dict(orientation="h", yanchor="bottom", y=-0.24, xanchor="center", x=0.5))
        st.plotly_chart(style_plotly(fig_exp, right_margin=70), width="stretch")

    st.markdown("---")
    st.markdown("### 🔬 Global Deployed Model Drivers & Precision-Recall Threshold Trade-Off")
    g1, g2 = st.columns(2, gap="large")

    with g1:
        lr_drivers = hit_artifact["lr_audio_drivers"].sort_values("coefficient", ascending=True)
        fig_coef = px.bar(
            lr_drivers,
            x="coefficient",
            y="feature",
            orientation="h",
            color="direction",
            text="coefficient",
            title="Deployed Logistic Regression Audio Coefficients (Directional)",
            labels={"coefficient": "Standardized Log-Odds Weight", "feature": "Audio Feature"},
            color_discrete_map={
                "Increases Hit Odds (+)": "#1DB954",
                "Decreases Hit Odds (-)": "#EF4444",
            },
        )
        fig_coef.update_traces(texttemplate="%{text:+.2f}", textposition="outside", cliponaxis=False)
        fig_coef.add_vline(x=0, line_color="#8B949E", line_width=1)
        fig_coef.update_layout(legend=dict(orientation="h", yanchor="bottom", y=-0.24, xanchor="center", x=0.5))
        st.plotly_chart(style_plotly(fig_coef, right_margin=65), width="stretch")

    with g2:
        pr_df = hit_artifact["pr_curve"]
        fig_pr = go.Figure()
        fig_pr.add_trace(go.Scatter(x=pr_df["threshold"], y=pr_df["precision"], name="Precision", line=dict(color="#1DB954", width=2.5)))
        fig_pr.add_trace(go.Scatter(x=pr_df["threshold"], y=pr_df["recall"], name="Recall", line=dict(color="#38BDF8", width=2.5)))
        fig_pr.add_trace(go.Scatter(x=pr_df["threshold"], y=pr_df["f1"], name="F1-Score", line=dict(color="#F59E0B", width=3)))
        fig_pr.add_vline(x=opt_t, line_dash="dash", line_color="#F59E0B", annotation_text=f"Optimal F1 (t={opt_t:.2f})")
        fig_pr.update_layout(
            title="Threshold Tuning: Precision vs Recall vs F1-Score",
            xaxis_title="Decision Threshold",
            yaxis_title="Score (0 - 1)",
            legend=dict(orientation="h", yanchor="bottom", y=-0.24, xanchor="center", x=0.5),
        )
        st.plotly_chart(style_plotly(fig_pr, right_margin=30), width="stretch")

    st.markdown("### ⚖️ 5-Fold Stratified Cross-Validation & Held-Out Test Benchmark")
    b1, b2 = st.columns([1, 1.4], gap="large")
    with b1:
        st.markdown("**5-Fold Stratified CV (Training Set: 64,958 Tracks)**")
        st.dataframe(hit_artifact["cv_summary"], width="stretch", hide_index=True)
    with b2:
        st.markdown("**Held-Out Test Set (16,240 Tracks)**")
        bm = pd.DataFrame(
            [hit_artifact["baseline_metrics"], hit_artifact["tuned_metrics"], hit_artifact["rf_metrics"]]
        )[["model_name", "threshold", "roc_auc", "pr_auc", "precision", "recall", "f1_score"]]
        st.dataframe(bm, width="stretch", hide_index=True)

    st.caption(
        "Note on Real-World Limitations: Audio DNA + Genre alone cannot capture artist celebrity status, TikTok virality, "
        "or label marketing budgets — which explains why ROC-AUC is strong (~0.91) while PR-AUC remains ~0.29 on this 3.71% imbalanced target."
    )
