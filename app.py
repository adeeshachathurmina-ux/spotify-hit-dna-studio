"""
Spotify "Hit-Song DNA" & Mood Playlist Studio
---------------------------------------------
Interactive dark-mode Streamlit web application uniting:
  - Tab 1: Mood Playlist Studio (Cosine Similarity + Plotly Radar Chart)
  - Tab 2: Song DNA Matcher (Audio Similarity + K-Means Music Vibe)
  - Tab 3: Hit-Song DNA, SQL & Statistics Lab (SQLite Queries + Hypothesis Tests)
  - Tab 4: Hit-Song ML Predictor (Logistic Regression Pipeline, ROC-AUC 0.9078)
"""

from pathlib import Path
import sqlite3
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.recommender import MOOD_FEATURES, PRESET_MOODS, RADAR_FEATURES, SpotifyRecommender
from src.sql_queries import (
    get_dataset_kpis,
    get_duration_buckets,
    get_explicit_vs_clean,
    get_hit_vs_nonhit_dna,
    get_top_genres,
    get_top_hit_artists,
)
from src.stats_and_clustering import run_hypothesis_tests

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


# ---------------------------------------------------------------------------
# Cached Data, SQLite DB & Model Loaders (Works Locally + Streamlit Cloud!)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading 81,198 Spotify tracks & initializing SQLite DB...")
def load_data_and_db() -> tuple[pd.DataFrame, Path]:
    if CLEAN_CSV.exists():
        df = pd.read_csv(CLEAN_CSV)
    elif CLEAN_GZ.exists():
        df = pd.read_csv(CLEAN_GZ)
    else:
        raise FileNotFoundError(
            "Cleaned Spotify dataset not found. Please run `python src/clean_and_load_db.py` first."
        )

    # Auto-create SQLite DB if missing (e.g., fresh Streamlit Community Cloud deploy)
    if not DB_PATH.exists():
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
def load_recommender(_df: pd.DataFrame) -> SpotifyRecommender:
    return SpotifyRecommender(_df)


@st.cache_resource(show_spinner="Loading trained ML models...")
def load_models() -> tuple[dict, dict]:
    hit_artifact = joblib.load(HIT_MODEL_PATH)
    vibe_artifact = joblib.load(VIBE_MODEL_PATH)
    return hit_artifact, vibe_artifact


@st.cache_data(show_spinner=False)
def get_cached_hypothesis_tests(_df: pd.DataFrame) -> pd.DataFrame:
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
        margin=dict(l=40, r=40, t=55, b=50),
        height=390,
    )
    return fig


def style_plotly(fig: go.Figure) -> go.Figure:
    """Apply consistent Spotify dark-mode styling to Plotly figures."""
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#161B22",
        font=dict(color="#F0F6FC"),
        margin=dict(l=20, r=20, t=50, b=30),
    )
    fig.update_xaxes(gridcolor="#262C36")
    fig.update_yaxes(gridcolor="#262C36")
    return fig


# ---------------------------------------------------------------------------
# Load Resources
# ---------------------------------------------------------------------------
df, db_path = load_data_and_db()
recommender = load_recommender(df)
hit_artifact, vibe_artifact = load_models()
kpis = get_dataset_kpis(db_path).iloc[0]

# ---------------------------------------------------------------------------
# Hero Header & Top KPI Strip
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero-box">
        <p class="hero-title">🎧 Spotify <span class="hero-accent">Hit-Song DNA</span> & Mood Playlist Studio</p>
        <p class="hero-sub">
            End-to-End Data Science App powered by <b>SQLite (SQL)</b>, <b>Statistical Hypothesis Testing</b>,
            <b>K-Means Vibe Clustering</b>, <b>Cosine Similarity</b> & <b>Machine Learning</b> across 81,198 clean Spotify tracks.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Clean Unique Tracks", f"{int(kpis['total_tracks']):,}")
k2.metric("Music Genres", f"{int(kpis['unique_genres'])}")
k3.metric("Hit Songs (Pop ≥ 70)", f"{int(kpis['total_hits']):,}", f"{kpis['hit_rate_pct']}% Hit Rate")
k4.metric("Music Vibes (K-Means)", "6 Clusters")
k5.metric("Best ML ROC-AUC", f"{hit_artifact['baseline_metrics']['roc_auc']:.4f}", "Logistic Regression")

st.write("")

# ---------------------------------------------------------------------------
# Main 4 Tabs
# ---------------------------------------------------------------------------
tab1, tab2, tab3, tab4 = st.tabs(
    [
        "🎧 Mood Playlist Studio",
        "🔍 Song DNA Matcher",
        "📊 Hit-Song DNA, SQL & Stats Lab",
        "🚀 Hit-Song ML Predictor",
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
            index=2,  # Default to Gym Workout & Pump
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
# TAB 2: SONG DNA MATCHER
# ===========================================================================
with tab2:
    st.subheader("Find Musically Similar Tracks by Audio DNA")
    st.caption("Search any popular song to inspect its Audio DNA Radar, K-Means Music Vibe Cluster, and Top-N nearest neighbors.")

    # Sort by popularity so well-known songs appear first in the searchable selectbox
    search_df = df.sort_values("popularity", ascending=False)[
        ["track_id", "track_name", "artists", "popularity"]
    ].head(10000).reset_index(drop=True)
    search_df["label"] = (
        search_df["track_name"].astype(str)
        + " — "
        + search_df["artists"].astype(str)
        + " (Pop: "
        + search_df["popularity"].astype(str)
        + ")"
    )

    c_sel, c_opt1, c_opt2 = st.columns([2.2, 0.8, 0.8])
    with c_sel:
        selected_label = st.selectbox("Search a Song (Top 10,000 most popular tracks)", options=search_df["label"].tolist(), index=0)
    with c_opt1:
        sim_n = st.slider("Similar Songs", 5, 20, 10, 1)
    with c_opt2:
        same_genre = st.checkbox("Same Genre Only", value=False)

    chosen_track_id = search_df.loc[search_df["label"] == selected_label, "track_id"].iloc[0]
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
    st.subheader("SQLite Analytics, Statistical Hypothesis Tests & K-Means Vibes")
    st.caption("Every chart below is powered by live SQL queries against `spotify.db` and formal statistical tests (Mann-Whitney U & Chi-Square).")

    # Row 1: Hit vs Non-Hit DNA & Duration Sweet Spot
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
        st.plotly_chart(style_plotly(fig_dna), width="stretch")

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
        fig_dur.update_traces(texttemplate="%{text:.2f}%", textposition="outside")
        fig_dur.update_layout(coloraxis_showscale=False)
        st.plotly_chart(style_plotly(fig_dur), width="stretch")

    # Row 2: Top Genres & K-Means Vibe Clusters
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
            title=f"Top {top_g_n} Genres by Average Popularity (SQL HAVING Query 2)",
            labels={"avg_popularity": "Average Popularity", "genre": "Genre"},
            color="hit_rate_pct",
            color_continuous_scale="Emrld",
        )
        fig_gen.update_traces(texttemplate="%{text:.1f}", textposition="outside")
        st.plotly_chart(style_plotly(fig_gen), width="stretch")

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
        fig_vibe.update_traces(texttemplate="%{text:.2f}%", textposition="outside")
        fig_vibe.update_layout(coloraxis_showscale=False)
        st.plotly_chart(style_plotly(fig_vibe), width="stretch")

    # Row 3: Explicit vs Clean & Top Hit Artists (CTE + RANK)
    r3c1, r3c2 = st.columns([1, 1.4], gap="large")
    with r3c1:
        st.markdown("**Explicit vs Clean Tracks (SQL Query 3)**")
        exp_df = get_explicit_vs_clean(db_path)
        st.dataframe(exp_df, width="stretch", hide_index=True)
        st.info("Explicit tracks achieve **2.3x higher Hit Rate** (7.70% vs 3.34%), statistically confirmed with Chi-Square p = 2.67e-75.")

    with r3c2:
        st.markdown("**Top 10 Artists by Hit Song Count (SQL CTE + `RANK()` Window Function)**")
        artists_df = get_top_hit_artists(limit=10, db_path=db_path)
        st.dataframe(artists_df, width="stretch", hide_index=True)

    # Row 4: Formal Hypothesis Testing Table
    st.markdown("---")
    st.markdown("### 🧪 Formal Statistical Hypothesis Testing Results (α = 0.05)")
    stats_df = get_cached_hypothesis_tests(df).copy()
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

    with st.expander("View Sample SQL Query (CTE + Window Function) Used in This Tab"):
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
LIMIT 10;""",
            language="sql",
        )


# ===========================================================================
# TAB 4: HIT-SONG ML PREDICTOR
# ===========================================================================
with tab4:
    st.subheader("Design a Song & Predict Its Hit-Song Potential (ML Lab)")
    st.caption(
        "Powered by our balanced Logistic Regression Pipeline (ROC-AUC 0.9078, Recall 85.9%), selected over Random Forest (ROC-AUC 0.8524) on held-out test data."
    )

    col_in, col_pred = st.columns([1.05, 1.45], gap="large")

    with col_in:
        p_genre = st.selectbox("Track Genre", options=hit_artifact["genres"], index=hit_artifact["genres"].index("pop"))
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

    hit_prob = float(hit_artifact["pipeline"].predict_proba(input_row)[0, 1]) * 100.0

    # Predict K-Means Music Vibe for the user's custom song
    vibe_feats = vibe_artifact["features"]
    vibe_scaled = vibe_artifact["scaler"].transform(input_row[vibe_feats].values)
    vibe_id = int(vibe_artifact["kmeans"].predict(vibe_scaled)[0])
    vibe_name = vibe_artifact["vibe_map"][vibe_id]

    with col_pred:
        # Probability Gauge Chart
        gauge_color = "#1DB954" if hit_prob >= 65 else ("#F59E0B" if hit_prob >= 40 else "#EF4444")
        fig_gauge = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=round(hit_prob, 1),
                number={"suffix": "%", "font": {"size": 46, "color": "#FFFFFF"}},
                title={"text": "Predicted Hit-Song Potential Score", "font": {"size": 17, "color": "#F0F6FC"}},
                gauge={
                    "axis": {"range": [0, 100], "tickcolor": "#8B949E"},
                    "bar": {"color": gauge_color},
                    "bgcolor": "#161B22",
                    "borderwidth": 1,
                    "bordercolor": "#262C36",
                    "steps": [
                        {"range": [0, 40], "color": "rgba(239,68,68,0.18)"},
                        {"range": [40, 65], "color": "rgba(245,158,11,0.18)"},
                        {"range": [65, 100], "color": "rgba(29,185,84,0.22)"},
                    ],
                },
            )
        )
        fig_gauge.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            height=290,
            margin=dict(l=25, r=25, t=45, b=10),
        )
        st.plotly_chart(fig_gauge, width="stretch")

        if hit_prob >= 65:
            st.success(f"🔥 **Strong Hit Potential ({hit_prob:.1f}%)!** Matches chart-topping audio & genre patterns.")
        elif hit_prob >= 40:
            st.warning(f"⚡ **Moderate Hit Potential ({hit_prob:.1f}%)** — Try tuning duration (3–4 min), loudness, or lower instrumentalness.")
        else:
            st.info(f"🎵 **Niche / Underground Profile ({hit_prob:.1f}%)** — Great for focused/specialized audiences rather than mainstream charts.")

        st.markdown(
            f"Predicted Music Vibe Cluster: <span class='vibe-pill'>{vibe_name}</span>",
            unsafe_allow_html=True,
        )
        st.write("")

        # Feature Importance Chart
        imp_df = hit_artifact["feature_importance"].sort_values("importance_pct", ascending=True)
        fig_imp = px.bar(
            imp_df,
            x="importance_pct",
            y="feature",
            orientation="h",
            text="importance_pct",
            title="What Drives Hit Potential? (Feature Importance %)",
            labels={"importance_pct": "Relative Importance (%)", "feature": "Feature"},
            color="importance_pct",
            color_continuous_scale=["#1E3A2F", "#1DB954"],
        )
        fig_imp.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        fig_imp.update_layout(coloraxis_showscale=False, height=360)
        st.plotly_chart(style_plotly(fig_imp), width="stretch")

    st.markdown("---")
    st.markdown("### ⚖️ Model Evaluation Benchmark (Held-Out Test Set: 16,240 Tracks)")
    bm = pd.DataFrame([hit_artifact["baseline_metrics"], hit_artifact["rf_metrics"]])[
        ["model_name", "roc_auc", "pr_auc", "precision", "recall", "f1_score"]
    ]
    st.dataframe(bm, width="stretch", hide_index=True)
    st.caption(
        "Why Logistic Regression won: With 114 one-hot encoded genres and strong class imbalance (3.71% Hits), "
        "balanced Logistic Regression achieved higher ROC-AUC (0.9078 vs 0.8524) and Recall (85.9% vs 75.1%) while staying ultra-lightweight (<5 KB)."
    )
