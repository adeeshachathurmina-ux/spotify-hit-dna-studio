"""
Step 5: Spotify "Hit-Song DNA" & Mood Playlist Studio (Streamlit Web App)
-------------------------------------------------------------------------
Clean, student-friendly 4-Tab interactive web application:
  - Tab 1: Mood Playlist Studio (Presets/Sliders + Cosine Similarity + Radar Chart)
  - Tab 2: Similar Song Finder (Search all 81,198 tracks + Radar Chart + Spotify Links)
  - Tab 3: Data Insights (Simple SQLite SQL Queries + 2 Chi-Square Statistical Tests)
  - Tab 4: Hit-Song Predictor (Logistic Regression ML + Gauge + Your Song vs Avg Hit Radar)
"""

from pathlib import Path
import sqlite3
import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.live_spotify import (
    EXAMPLE_LIVE_TRACKS,
    extract_spotify_track_id,
    fetch_live_track_dna,
    fetch_spotify_oembed_title,
    get_spotify_embed_url,
)
from src.recommender import MOOD_FEATURES, PRESET_MOODS, RADAR_FEATURES, SpotifyRecommender
from src.sql_analysis import (
    get_explicit_vs_clean,
    get_hit_vs_regular_dna,
    get_song_length_stats,
    get_summary_kpis,
    get_top_genres,
    get_top_hit_artists,
    run_simple_stat_tests,
)
from src.train_model import CATEGORICAL_FEATURES, NUMERIC_FEATURES

# ---------------------------------------------------------------------------
# 1. Page Setup & Spotify Dark Theme Styling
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
        padding: 1.3rem 1.7rem;
        margin-bottom: 1.2rem;
    }
    .hero-title { font-size: 1.95rem; font-weight: 800; color: #FFFFFF; margin: 0; }
    .hero-accent { color: #1DB954; }
    .hero-sub { color: #B3B3B3; font-size: 0.96rem; margin-top: 0.3rem; margin-bottom: 0; }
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
MODEL_PATH = PROJECT_ROOT / "models" / "hit_predictor.joblib"


RECOMMENDER_PATH = PROJECT_ROOT / "src" / "recommender.py"
CACHE_VERSION = "v3"


def _mtime(path: Path) -> float:
    return path.stat().st_mtime if path.exists() else 0.0


# ---------------------------------------------------------------------------
# 2. Cached Data, SQLite DB & Model Loaders (Versioned to Avoid Stale Cloud Cache)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading Spotify dataset...")
def load_data_and_db(csv_m: float, gz_m: float, version: str = CACHE_VERSION) -> tuple[pd.DataFrame, Path]:
    _ = (csv_m, gz_m, version)
    df = pd.read_csv(CLEAN_CSV) if CLEAN_CSV.exists() else pd.read_csv(CLEAN_GZ)

    # Create/refresh SQLite DB automatically on Streamlit Cloud
    if not DB_PATH.exists():
        DB_PATH.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(DB_PATH) as conn:
            df.to_sql("tracks", conn, if_exists="replace", index=False)
    return df, DB_PATH


@st.cache_resource(show_spinner="Setting up recommender...")
def load_recommender(_df: pd.DataFrame, rec_m: float, version: str = CACHE_VERSION) -> SpotifyRecommender:
    _ = (rec_m, version)
    return SpotifyRecommender(_df)


@st.cache_resource(show_spinner="Loading Hit-Song ML model...")
def load_hit_model(_df: pd.DataFrame, model_m: float, version: str = CACHE_VERSION) -> dict:
    _ = (model_m, version)
    try:
        saved = joblib.load(MODEL_PATH)
        if {"pipeline", "metrics", "genres"}.issubset(saved.keys()):
            return saved
    except Exception:
        pass

    # Safe fallback: train the simple Logistic Regression model if pickle versions differ on Cloud
    X = _df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = _df["is_hit"].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)
    pre = ColumnTransformer(
        [("num", StandardScaler(), NUMERIC_FEATURES), ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES)]
    )
    pipe = Pipeline([("preprocessor", pre), ("classifier", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42))])
    pipe.fit(X_train, y_train)
    probs = pipe.predict_proba(X_test)[:, 1]
    preds = (probs >= 0.50).astype(int)
    return {
        "pipeline": pipe,
        "metrics": {
            "roc_auc": round(float(roc_auc_score(y_test, probs)), 3),
            "recall": round(float(recall_score(y_test, preds)), 3),
            "precision": round(float(precision_score(y_test, preds)), 3),
        },
        "genres": sorted(_df["track_genre"].unique().tolist()),
    }


@st.cache_data(ttl=3600, show_spinner="Fetching live Spotify Audio DNA...")
def cached_live_lookup(track_id: str, _local_df: pd.DataFrame) -> dict | None:
    return fetch_live_track_dna(track_id, local_df=_local_df)


def render_spotify_player(track_id: str, height: int = 152) -> None:
    """Embed Spotify's official dark-theme audio player directly inside the app."""
    components.iframe(get_spotify_embed_url(track_id), height=height)


def make_radar_chart(series_a: dict, name_a: str, series_b: dict, name_b: str, title: str, height: int = 370) -> go.Figure:
    """Plot a Spotify-themed Plotly Radar Chart comparing two Audio DNA profiles."""
    labels = [f.capitalize() for f in RADAR_FEATURES]
    vals_a = [float(series_a[f]) for f in RADAR_FEATURES]
    vals_b = [float(series_b[f]) for f in RADAR_FEATURES]

    fig = go.Figure()
    fig.add_trace(
        go.Scatterpolar(
            r=vals_a + [vals_a[0]], theta=labels + [labels[0]], fill="toself",
            name=name_a, line=dict(color="#1DB954", width=2.5), fillcolor="rgba(29, 185, 84, 0.25)",
        )
    )
    fig.add_trace(
        go.Scatterpolar(
            r=vals_b + [vals_b[0]], theta=labels + [labels[0]], fill="toself",
            name=name_b, line=dict(color="#38BDF8", width=2.5), fillcolor="rgba(56, 189, 248, 0.20)",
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
        legend=dict(orientation="h", yanchor="bottom", y=-0.20, xanchor="center", x=0.5),
        margin=dict(l=45, r=45, t=55, b=55),
        height=height,
    )
    return fig


def style_chart(fig: go.Figure, right_margin: int = 50) -> go.Figure:
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#161B22",
        font=dict(color="#F0F6FC"),
        margin=dict(l=25, r=right_margin, t=50, b=35),
    )
    fig.update_xaxes(gridcolor="#262C36")
    fig.update_yaxes(gridcolor="#262C36")
    return fig


# ---------------------------------------------------------------------------
# 3. Load Data, Sidebar & Header
# ---------------------------------------------------------------------------
df, db_path = load_data_and_db(_mtime(CLEAN_CSV), _mtime(CLEAN_GZ), CACHE_VERSION)
recommender = load_recommender(df, _mtime(RECOMMENDER_PATH), CACHE_VERSION)
hit_model = load_hit_model(df, _mtime(MODEL_PATH), CACHE_VERSION)
kpis = get_summary_kpis(db_path).iloc[0]
dna_summary = get_hit_vs_regular_dna(db_path)

with st.sidebar:
    st.markdown("### 🎧 About This App")
    st.caption("Built by **Adeesha Chathurmina** · BSc (Hons) in Data Science, NSBM Green University")
    st.markdown(
        "**Core Stack:**\n"
        "- Python (`pandas`, `numpy`, `scipy`)\n"
        "- SQLite (`GROUP BY`, `HAVING`, `CASE WHEN`)\n"
        "- Scikit-Learn (`Cosine Similarity`, `Logistic Regression`)\n"
        "- Plotly & Streamlit + GitHub Actions CI/CD"
    )
    st.markdown("[View Source on GitHub](https://github.com/adeeshachathurmina-ux/spotify-hit-dna-studio)")
    if st.button("🔄 Clear Cache & Reload"):
        st.cache_data.clear()
        st.cache_resource.clear()
        st.rerun()

st.markdown(
    """
    <div class="hero-box">
        <p class="hero-title">🎧 Spotify <span class="hero-accent">Hit-Song DNA</span> & Mood Playlist Studio</p>
        <p class="hero-sub">
            Interactive Data Science Web App built with <b>Python, SQLite (SQL), Statistics, Scikit-Learn, Plotly & Streamlit</b> on 81,198 Spotify tracks.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Clean Spotify Tracks", f"{int(kpis['total_tracks']):,}")
c2.metric("Music Genres", f"{int(kpis['total_genres'])}")
c3.metric("Hit Songs (Pop ≥ 70)", f"{int(kpis['total_hits']):,}", f"{kpis['hit_rate_pct']}% of catalog")
c4.metric("ML Model ROC-AUC", f"{hit_model['metrics']['roc_auc']:.3f}", "Logistic Regression")
st.write("")

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    [
        "🎧 Mood Playlist Studio",
        "🔍 Similar Song Finder",
        "📊 Data Insights (SQL & Stats)",
        "🚀 Hit-Song Predictor (ML)",
        "🔴 Live Spotify Analyzer",
    ]
)

# ===========================================================================
# TAB 1: MOOD PLAYLIST STUDIO
# ===========================================================================
with tab1:
    st.subheader("Create a Custom Mood Playlist")
    st.caption("Pick a mood preset or adjust the Audio DNA sliders — Cosine Similarity finds the closest matching tracks from 81,198 songs.")

    col_left, col_right = st.columns([1, 1.7], gap="large")
    with col_left:
        preset = st.selectbox("Mood Preset", ["Custom Sliders"] + list(PRESET_MOODS.keys()), index=2)
        d = PRESET_MOODS.get(preset, PRESET_MOODS["Happy Party Vibes"])

        dance = st.slider("Danceability", 0.0, 1.0, float(d["danceability"]), 0.01, key=f"d_{preset}")
        energy = st.slider("Energy", 0.0, 1.0, float(d["energy"]), 0.01, key=f"e_{preset}")
        valence = st.slider("Happiness (Valence)", 0.0, 1.0, float(d["valence"]), 0.01, key=f"v_{preset}")
        acoustic = st.slider("Acousticness", 0.0, 1.0, float(d["acousticness"]), 0.01, key=f"a_{preset}")
        inst = st.slider("Instrumentalness", 0.0, 1.0, float(d["instrumentalness"]), 0.01, key=f"i_{preset}")
        speech = st.slider("Speechiness", 0.0, 1.0, float(d["speechiness"]), 0.01, key=f"s_{preset}")
        tempo = st.slider("Tempo (BPM)", 60.0, 200.0, float(d["tempo"]), 1.0, key=f"t_{preset}")

        with st.expander("Playlist Filters", expanded=True):
            genres_sel = st.multiselect("Genre (optional)", sorted(df["track_genre"].unique().tolist()))
            min_pop = st.slider("Minimum Popularity", 0, 85, 45, 5)
            top_n = st.slider("Number of Songs", 5, 25, 15, 1)
            allow_exp = st.checkbox("Include Explicit Songs", value=True)

    mood_profile = {
        "danceability": dance, "energy": energy, "valence": valence,
        "acousticness": acoustic, "instrumentalness": inst, "speechiness": speech, "tempo": tempo,
    }
    playlist = recommender.recommend_by_mood(mood_profile, top_n, genres_sel or None, min_pop, allow_exp)
    if not playlist.empty and "match_pct" not in playlist.columns and "match_score_pct" in playlist.columns:
        playlist = playlist.rename(columns={"match_score_pct": "match_pct"})

    with col_right:
        if playlist.empty:
            st.warning("No songs matched those strict filters. Try lowering Minimum Popularity or clearing the Genre filter.")
        else:
            avg_dna = {f: float(playlist[f].mean()) for f in RADAR_FEATURES}
            st.plotly_chart(
                make_radar_chart(mood_profile, "Your Target Mood", avg_dna, f"Top-{len(playlist)} Playlist Avg", "Mood vs Generated Playlist DNA"),
                width="stretch",
            )
            st.markdown(f"**Top {len(playlist)} Matching Tracks** *(click `▶ Listen` to play on Spotify)*")
            st.dataframe(
                playlist[["track_name", "artists", "track_genre", "popularity", "match_pct", "spotify_url"]],
                width="stretch",
                hide_index=True,
                column_config={
                    "track_name": st.column_config.TextColumn("Track", width="medium"),
                    "artists": st.column_config.TextColumn("Artist(s)", width="medium"),
                    "track_genre": "Genre",
                    "popularity": st.column_config.ProgressColumn("Popularity", min_value=0, max_value=100, format="%d"),
                    "match_pct": st.column_config.NumberColumn("Match %", format="%.1f%%"),
                    "spotify_url": st.column_config.LinkColumn("Spotify", display_text="▶ Listen"),
                },
            )
            csv_data = playlist[["track_name", "artists", "track_genre", "popularity", "match_pct", "spotify_url"]].to_csv(index=False).encode("utf-8")
            st.download_button("⬇️ Download Playlist (CSV)", csv_data, "my_spotify_playlist.csv", "text/csv")


# ===========================================================================
# TAB 2: SIMILAR SONG FINDER
# ===========================================================================
with tab2:
    st.subheader("Find Songs Similar to Your Favorite Track")
    st.caption("Search any song title or artist across all 81,198 Spotify tracks.")

    q_col, n_col, g_col = st.columns([2.2, 0.9, 0.8])
    with q_col:
        query = st.text_input("Search Song or Artist", placeholder="e.g., Blinding Lights, BTS, Ed Sheeran, Adele...").strip()
    with n_col:
        sim_n = st.slider("Similar Songs", 5, 20, 10, 1)
    with g_col:
        same_genre = st.checkbox("Same Genre Only", value=False)

    if query:
        mask = df["track_name"].str.contains(query, case=False, na=False, regex=False) | df["artists"].str.contains(query, case=False, na=False, regex=False)
        total_matches = int(mask.sum())
        found = df.loc[mask, ["track_id", "track_name", "artists", "popularity"]].sort_values("popularity", ascending=False).head(100)
        st.caption(f"Found **{total_matches:,}** matching tracks (showing top {len(found)} by popularity).")
    else:
        found = df[["track_id", "track_name", "artists", "popularity"]].sort_values("popularity", ascending=False).head(200)

    if found.empty:
        st.warning(f"No songs found matching '{query}'. Try a shorter keyword or artist name.")
    else:
        found = found.reset_index(drop=True)
        found["label"] = (
            found["track_name"].astype(str) + " — " + found["artists"].astype(str) + " (Pop: " + found["popularity"].astype(str) + ")"
        )
        chosen_label = st.selectbox("Select Song", found["label"].tolist())
        chosen_id = found.loc[found["label"] == chosen_label, "track_id"].iloc[0]

        seed, similar = recommender.recommend_similar_songs(chosen_id, top_n=sim_n, same_genre_only=same_genre)
        if not similar.empty and "match_pct" not in similar.columns and "match_score_pct" in similar.columns:
            similar = similar.rename(columns={"match_score_pct": "match_pct"})
        if seed is not None:
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Popularity", f"{int(seed['popularity'])} / 100")
            m2.metric("Genre", str(seed["track_genre"]))
            m3.metric("Tempo", f"{seed['tempo']:.1f} BPM")
            m4.metric("Duration", f"{seed['duration_min']:.2f} min")
            render_spotify_player(str(seed["track_id"]), height=152)

            r_col, t_col = st.columns([1, 1.5], gap="large")
            with r_col:
                seed_dna = {f: float(seed[f]) for f in RADAR_FEATURES}
                sim_dna = {f: float(similar[f].mean()) for f in RADAR_FEATURES}
                st.plotly_chart(
                    make_radar_chart(seed_dna, str(seed["track_name"])[:25], sim_dna, "Similar Songs Avg", "Audio DNA Match"),
                    width="stretch",
                )
            with t_col:
                st.markdown(f"**Top {len(similar)} Musically Similar Tracks**")
                st.dataframe(
                    similar[["track_name", "artists", "track_genre", "popularity", "match_pct", "spotify_url"]],
                    width="stretch",
                    hide_index=True,
                    column_config={
                        "track_name": st.column_config.TextColumn("Track", width="medium"),
                        "artists": st.column_config.TextColumn("Artist(s)", width="medium"),
                        "track_genre": "Genre",
                        "popularity": st.column_config.ProgressColumn("Popularity", min_value=0, max_value=100, format="%d"),
                        "match_pct": st.column_config.NumberColumn("Match %", format="%.1f%%"),
                        "spotify_url": st.column_config.LinkColumn("Spotify", display_text="▶ Listen"),
                    },
                )


# ===========================================================================
# TAB 3: DATA INSIGHTS (SQL & STATISTICS)
# ===========================================================================
with tab3:
    st.subheader("What Makes a Spotify Hit? (SQLite Queries & Statistics)")
    st.caption("All charts and tables below are powered directly by SQL queries on `spotify.db` and Chi-Square tests.")

    col_a, col_b = st.columns(2, gap="large")
    with col_a:
        dna_long = dna_summary.melt(
            id_vars="group_name",
            value_vars=["danceability", "energy", "valence", "acousticness", "instrumentalness"],
            var_name="Feature",
            value_name="Average Score",
        )
        dna_long["Feature"] = dna_long["Feature"].str.capitalize()
        fig_dna = px.bar(
            dna_long, x="Feature", y="Average Score", color="group_name", barmode="group",
            title="Hit Songs vs Regular Songs (Audio DNA)",
            color_discrete_map={"Hit Songs (Pop >= 70)": "#1DB954", "Regular Songs": "#64748B"},
        )
        st.plotly_chart(style_chart(fig_dna, right_margin=25), width="stretch")

    with col_b:
        len_df = get_song_length_stats(db_path)
        fig_len = px.bar(
            len_df, x="length_group", y="hit_rate_pct", text="hit_rate_pct",
            title="Song Length Sweet Spot (3–4 Minutes Wins!)",
            labels={"length_group": "Song Length", "hit_rate_pct": "Hit Rate (%)"},
            color="hit_rate_pct", color_continuous_scale=["#1E3A2F", "#1DB954"],
        )
        fig_len.update_traces(texttemplate="%{text:.2f}%", textposition="outside", cliponaxis=False)
        fig_len.update_layout(coloraxis_showscale=False)
        st.plotly_chart(style_chart(fig_len, right_margin=25), width="stretch")

    col_c, col_d = st.columns([1.3, 1], gap="large")
    with col_c:
        top_g_n = st.slider("Show Top N Genres (min 100 songs)", 6, 20, 12, 1)
        top_g = get_top_genres(limit=top_g_n, db_path=db_path).sort_values("avg_popularity", ascending=True)
        fig_g = px.bar(
            top_g, x="avg_popularity", y="genre", orientation="h", text="avg_popularity",
            hover_data=["track_count", "hit_rate_pct"],
            title=f"Top {top_g_n} Genres by Average Popularity (SQL GROUP BY)",
            labels={"avg_popularity": "Avg Popularity", "genre": "Genre"},
            color="hit_rate_pct", color_continuous_scale="Emrld",
        )
        fig_g.update_traces(texttemplate="%{text:.1f}", textposition="outside", cliponaxis=False)
        st.plotly_chart(style_chart(fig_g, right_margin=60), width="stretch")

    with col_d:
        st.markdown("**Top 10 Artists by Hit Songs (SQL `GROUP BY`)**")
        st.dataframe(get_top_hit_artists(limit=10, db_path=db_path), width="stretch", hide_index=True)

    st.markdown("---")
    s1, s2 = st.columns([1, 1.5], gap="large")
    with s1:
        st.markdown("**Explicit vs Clean Tracks (SQL Query)**")
        st.dataframe(get_explicit_vs_clean(db_path), width="stretch", hide_index=True)
        st.info("Explicit tracks achieve **more than 2× the Hit Rate** (7.70% vs 3.34%).")
    with s2:
        st.markdown("**Statistical Significance Tests (Chi-Square, α = 0.05)**")
        st.dataframe(run_simple_stat_tests(df), width="stretch", hide_index=True)
        st.caption("Since both p-values are far below 0.05, these patterns are statistically real and not due to random chance.")

    with st.expander("View Sample SQL Query Used in This Tab"):
        st.code(
            """SELECT
    track_genre AS genre,
    COUNT(*) AS track_count,
    ROUND(AVG(popularity), 1) AS avg_popularity,
    ROUND(100.0 * SUM(is_hit) / COUNT(*), 2) AS hit_rate_pct
FROM tracks
GROUP BY track_genre
HAVING COUNT(*) >= 100
ORDER BY avg_popularity DESC
LIMIT 12;""",
            language="sql",
        )


# ===========================================================================
# TAB 4: HIT-SONG PREDICTOR (MACHINE LEARNING)
# ===========================================================================
with tab4:
    st.subheader("Predict Hit-Song Potential (Logistic Regression ML)")
    st.caption("Design a song using the controls on the left to predict its Hit Potential and compare its Audio DNA against average Spotify Hits.")

    in_col, out_col = st.columns([1.15, 1.35], gap="large")
    with in_col:
        genres_list = hit_model["genres"]
        p_genre = st.selectbox("Track Genre", genres_list, index=genres_list.index("pop") if "pop" in genres_list else 0)
        p_exp = st.toggle("Explicit Lyrics", value=False)

        # Compact 2-column slider grid so everything fits cleanly without long scrolling
        sl1, sl2 = st.columns(2)
        with sl1:
            p_dur = st.slider("Duration (min)", 1.0, 7.0, 3.35, 0.05)
            p_loud = st.slider("Loudness (dB)", -30.0, 0.0, -5.5, 0.5)
            p_tempo = st.slider("Tempo (BPM)", 60.0, 200.0, 122.0, 1.0)
            p_dance = st.slider("Danceability", 0.0, 1.0, 0.72, 0.01, key="p_d")
            p_energy = st.slider("Energy", 0.0, 1.0, 0.74, 0.01, key="p_e")
        with sl2:
            p_val = st.slider("Happiness (Valence)", 0.0, 1.0, 0.62, 0.01, key="p_v")
            p_acoust = st.slider("Acousticness", 0.0, 1.0, 0.12, 0.01, key="p_a")
            p_inst = st.slider("Instrumentalness", 0.0, 1.0, 0.01, 0.01, key="p_i")
            p_speech = st.slider("Speechiness", 0.0, 1.0, 0.06, 0.01, key="p_s")
            p_live = st.slider("Liveness", 0.0, 1.0, 0.14, 0.01, key="p_l")

        st.markdown("#### Model Test Metrics (20% Unseen Split)")
        mc1, mc2, mc3 = st.columns(3)
        mc1.metric("ROC-AUC", f"{hit_model['metrics']['roc_auc']:.3f}")
        mc2.metric("Hit Recall", f"{hit_model['metrics']['recall']*100:.1f}%")
        mc3.metric("Precision", f"{hit_model['metrics']['precision']*100:.1f}%")
        st.caption(
            "Balanced Logistic Regression (`class_weight='balanced'`) trained on an 80/20 stratified split. "
            "Audio features alone cannot measure artist fame or social media trends."
        )

    song_row = pd.DataFrame(
        [{
            "danceability": p_dance, "energy": p_energy, "valence": p_val,
            "acousticness": p_acoust, "instrumentalness": p_inst, "speechiness": p_speech,
            "liveness": p_live, "loudness": p_loud, "tempo": p_tempo,
            "duration_min": p_dur, "explicit": int(p_exp), "track_genre": p_genre,
        }]
    )
    prob = float(hit_model["pipeline"].predict_proba(song_row)[0, 1]) * 100.0

    with out_col:
        bar_color = "#1DB954" if prob >= 50 else "#EF4444"
        fig_gauge = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=round(prob, 1),
                number={"suffix": "%", "font": {"size": 44, "color": "#FFFFFF"}},
                title={"text": "Predicted Hit-Song Potential", "font": {"size": 17, "color": "#F0F6FC"}},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": bar_color},
                    "bgcolor": "#161B22",
                    "steps": [
                        {"range": [0, 50], "color": "rgba(239,68,68,0.16)"},
                        {"range": [50, 100], "color": "rgba(29,185,84,0.22)"},
                    ],
                },
            )
        )
        fig_gauge.update_layout(paper_bgcolor="rgba(0,0,0,0)", height=265, margin=dict(l=25, r=25, t=45, b=5))
        st.plotly_chart(fig_gauge, width="stretch")

        if prob >= 50:
            st.success(f"🔥 **High Hit Potential ({prob:.1f}%)!** Matches chart-topping Spotify audio & genre patterns.")
        else:
            st.info(f"🎵 **Low Mainstream Hit Potential ({prob:.1f}%)** — Try pop/edm genres, 3–4 min length, louder mix, or vocals (low instrumentalness).")

        # Visual comparison: Your Custom Song vs Average Spotify Hit Song (simple & intuitive!)
        hit_avg = dna_summary.iloc[0]
        user_dna = {
            "danceability": p_dance, "energy": p_energy, "valence": p_val,
            "acousticness": p_acoust, "instrumentalness": p_inst, "speechiness": p_speech,
        }
        hit_dna = {f: float(hit_avg[f]) for f in RADAR_FEATURES}
        st.plotly_chart(
            make_radar_chart(user_dna, "Your Designed Song", hit_dna, "Average Spotify Hit", "Your Song vs Average Spotify Hit DNA", height=340),
            width="stretch",
        )


# ===========================================================================
# TAB 5: LIVE SPOTIFY ANALYZER (ANY REAL-TIME SPOTIFY TRACK URL!)
# ===========================================================================
with tab5:
    st.subheader("🔴 Live Spotify Track Analyzer (Any New or Future Song!)")
    st.caption(
        "Paste any Spotify Track link (even brand-new releases not in the 81k dataset) — powered by the free ReccoBeats REST API & Spotify Embed Player."
    )

    ex_col, url_col = st.columns([1.1, 1.9], gap="medium")
    with ex_col:
        example_pick = st.selectbox(
            "Quick Live Example (New Releases)",
            options=["Custom Spotify URL"] + list(EXAMPLE_LIVE_TRACKS.keys()),
            index=1,
        )
    default_url = EXAMPLE_LIVE_TRACKS.get(example_pick, "")
    with url_col:
        raw_url = st.text_input(
            "Paste Spotify Track Link or 22-char Track ID",
            value=default_url,
            placeholder="https://open.spotify.com/track/2plbrEY59IikOBgBGLjaoe",
        )

    g_col, e_col, btn_col = st.columns([1.2, 0.8, 1.0])
    genres_list_live = hit_model["genres"]
    with g_col:
        live_genre_pick = st.selectbox(
            "Genre (for ML Hit Prediction)",
            options=genres_list_live,
            index=genres_list_live.index("pop") if "pop" in genres_list_live else 0,
            key="live_genre",
        )
    with e_col:
        st.write("")
        live_explicit = st.toggle("Explicit Lyrics", value=False, key="live_exp")
    with btn_col:
        st.write("")
        analyze_clicked = st.button("🔍 Analyze Live Spotify Track", type="primary", width="stretch")

    # Remember the last analyzed track so widgets stay responsive
    if analyze_clicked:
        st.session_state["live_track_input"] = raw_url
    active_input = st.session_state.get("live_track_input", "")

    if not active_input:
        st.info("Select an example song above or paste any Spotify Track link and click **🔍 Analyze Live Spotify Track**!")
    else:
        tid = extract_spotify_track_id(active_input)
        if not tid:
            st.error("Invalid Spotify Track link or ID. Please paste a link like `https://open.spotify.com/track/2plbrEY59IikOBgBGLjaoe`.")
        else:
            live_track = cached_live_lookup(tid, df)

            # Always render the official embedded Spotify Player right inside the app!
            render_spotify_player(tid, height=152)

            if live_track is None:
                fallback_title = fetch_spotify_oembed_title(tid) or "This Spotify Track"
                st.warning(
                    f"**{fallback_title}** is playable above, but its live Audio DNA is not yet indexed in ReccoBeats API "
                    "(this can happen for very recent releases). Try another popular Spotify link or test custom sliders in Tab 4!"
                )
            else:
                # Header Metrics
                lm1, lm2, lm3, lm4, lm5 = st.columns(5)
                lm1.metric("Track", live_track["track_name"][:22])
                lm2.metric("Artist(s)", live_track["artists"][:22])
                lm3.metric(
                    "Live Popularity",
                    f"{live_track['popularity']} / 100" if live_track["popularity"] is not None else "N/A",
                )
                lm4.metric("Tempo", f"{live_track['tempo']:.1f} BPM")
                lm5.metric("Data Source", live_track["source"])

                # Predict Hit Potential with our Logistic Regression ML model
                genre_for_ml = live_track["track_genre"] if live_track["track_genre"] in genres_list_live else live_genre_pick
                live_row = pd.DataFrame(
                    [{
                        "danceability": live_track["danceability"],
                        "energy": live_track["energy"],
                        "valence": live_track["valence"],
                        "acousticness": live_track["acousticness"],
                        "instrumentalness": live_track["instrumentalness"],
                        "speechiness": live_track["speechiness"],
                        "liveness": live_track["liveness"],
                        "loudness": live_track["loudness"],
                        "tempo": live_track["tempo"],
                        "duration_min": live_track["duration_min"],
                        "explicit": int(live_track["explicit"] or live_explicit),
                        "track_genre": genre_for_ml,
                    }]
                )
                live_prob = float(hit_model["pipeline"].predict_proba(live_row)[0, 1]) * 100.0

                lc1, lc2 = st.columns([1, 1.15], gap="large")
                with lc1:
                    l_color = "#1DB954" if live_prob >= 50 else "#EF4444"
                    fig_lg = go.Figure(
                        go.Indicator(
                            mode="gauge+number",
                            value=round(live_prob, 1),
                            number={"suffix": "%", "font": {"size": 44, "color": "#FFFFFF"}},
                            title={"text": f"Predicted Hit Potential (Genre: {genre_for_ml})", "font": {"size": 16, "color": "#F0F6FC"}},
                            gauge={
                                "axis": {"range": [0, 100]},
                                "bar": {"color": l_color},
                                "bgcolor": "#161B22",
                                "steps": [
                                    {"range": [0, 50], "color": "rgba(239,68,68,0.16)"},
                                    {"range": [50, 100], "color": "rgba(29,185,84,0.22)"},
                                ],
                            },
                        )
                    )
                    fig_lg.update_layout(paper_bgcolor="rgba(0,0,0,0)", height=290, margin=dict(l=20, r=20, t=45, b=10))
                    st.plotly_chart(fig_lg, width="stretch")

                with lc2:
                    live_dna = {f: float(live_track[f]) for f in RADAR_FEATURES}
                    hit_avg_live = {f: float(dna_summary.iloc[0][f]) for f in RADAR_FEATURES}
                    st.plotly_chart(
                        make_radar_chart(
                            live_dna,
                            live_track["track_name"][:24],
                            hit_avg_live,
                            "Average Spotify Hit",
                            "Live Track DNA vs Average Spotify Hit",
                            height=330,
                        ),
                        width="stretch",
                    )

                # Recommend Top 10 Similar Songs from our 81,198 catalog!
                live_mood_vec = {f: float(live_track[f]) for f in MOOD_FEATURES}
                live_similar = recommender.recommend_by_mood(live_mood_vec, top_n=11, min_popularity=35)
                live_similar = live_similar[live_similar["track_id"] != tid].head(10)

                st.markdown(f"**🎧 Top {len(live_similar)} Similar Songs to _{live_track['track_name']}_ (from 81,198 Catalog)**")
                st.dataframe(
                    live_similar[["track_name", "artists", "track_genre", "popularity", "match_pct", "spotify_url"]],
                    width="stretch",
                    hide_index=True,
                    column_config={
                        "track_name": st.column_config.TextColumn("Track", width="medium"),
                        "artists": st.column_config.TextColumn("Artist(s)", width="medium"),
                        "track_genre": "Genre",
                        "popularity": st.column_config.ProgressColumn("Popularity", min_value=0, max_value=100, format="%d"),
                        "match_pct": st.column_config.NumberColumn("Match %", format="%.1f%%"),
                        "spotify_url": st.column_config.LinkColumn("Spotify", display_text="▶ Listen"),
                    },
                )
