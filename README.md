<div align="center">

# 🎧 Spotify "Hit-Song DNA" & Mood Playlist Studio

### End-to-End Music Intelligence, Statistical Analytics & Machine Learning Platform

<p>
  <a href="https://spotify-hit-dna-studio.streamlit.app/">
    <img src="https://img.shields.io/badge/🚀_LIVE_WEB_APP-Launch_Studio-1DB954?style=for-the-badge&logo=streamlit&logoColor=white" alt="Launch Live App" />
  </a>
  <a href="https://github.com/adeeshachathurmina-ux/spotify-hit-dna-studio">
    <img src="https://img.shields.io/badge/GitHub-Source_Code-161B22?style=for-the-badge&logo=github&logoColor=white" alt="GitHub Repo" />
  </a>
</p>

<p>
  <img src="https://img.shields.io/badge/Python-3.13-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/SQLite-SQL_Analytics-003B57?style=flat-square&logo=sqlite&logoColor=white" alt="SQLite" />
  <img src="https://img.shields.io/badge/Scikit--Learn-ML_Pipeline-F7931E?style=flat-square&logo=scikitlearn&logoColor=white" alt="Scikit-Learn" />
  <img src="https://img.shields.io/badge/SciPy-Hypothesis_Testing-8CAAE6?style=flat-square&logo=scipy&logoColor=white" alt="SciPy" />
  <img src="https://img.shields.io/badge/Plotly-Interactive_Charts-3F4F75?style=flat-square&logo=plotly&logoColor=white" alt="Plotly" />
  <img src="https://img.shields.io/badge/Tracks_Analyzed-81,198-1DB954?style=flat-square" alt="Tracks Analyzed" />
  <img src="https://img.shields.io/badge/Best_ROC--AUC-0.9078-1DB954?style=flat-square" alt="ROC-AUC 0.9078" />
</p>

<p>
  <a href="#-live-demo">Live Demo</a> •
  <a href="#-why-this-project-stands-out">Why It Stands Out</a> •
  <a href="#%EF%B8%8F-system-architecture">Architecture</a> •
  <a href="#-key-data-science-findings">Findings & Stats</a> •
  <a href="#%EF%B8%8F-ml-model-benchmark">ML Benchmark</a> •
  <a href="#-run-locally">Quick Start</a>
</p>

</div>

---

## 🌐 Live Demo

> **Experience the interactive 4-tab dark-mode web application live in your browser (zero setup required):**
>
> ### 👉 [**https://spotify-hit-dna-studio.streamlit.app/**](https://spotify-hit-dna-studio.streamlit.app/)

*Craft custom mood playlists with live **Spotify playback links**, inspect any song's **Audio DNA Radar Chart**, explore **SQL & Hypothesis Testing insights**, and design your own track to predict its **Hit-Song Potential** in real time.*

---

## 🏆 Why This Project Stands Out

Most music data projects stop at a single Jupyter Notebook running `.fit()` on a static CSV. This repository was engineered as a **modular, production-style Data Science system** covering the full lifecycle from messy raw data to live cloud deployment:

| Dimension | Typical Notebook Project | Spotify Hit-Song DNA Studio (This Repo) |
| :--- | :--- | :--- |
| **Data Quality** | Assumes Kaggle CSV is clean | Audited 114,000 rows; removed **32,802** multi-genre duplicates, zero-BPM tracks & nulls → **81,198** clean unique tracks |
| **Data Layer** | Reads flat CSV in memory | Indexed **SQLite relational database** queried via `GROUP BY / HAVING`, `CASE WHEN`, **CTEs (`WITH`)**, and **`RANK() OVER`** |
| **Statistical Rigor** | Visual charts only | Formal **Mann-Whitney U** & **Chi-Square** hypothesis testing (`α = 0.05`) proving every key claim mathematically |
| **Unsupervised ML** | Skipped or unlabeled clusters | `StandardScaler` + **K-Means (`K=6`)** with centroid-audited human-readable **Music Vibe** labels |
| **Imbalanced ML** | Reports misleading `Accuracy` | Stratified 80/20 split on **3.71% Hit class**, leak-free `Pipeline + ColumnTransformer`, evaluated on **ROC-AUC, PR-AUC & Recall** |
| **Model Selection** | Blindly picks a complex model | Benchmarked **Logistic Regression vs Random Forest** — proved linear model wins (`0.9078` vs `0.8524` ROC-AUC) at `< 5 KB` |
| **Delivery & UX** | Static `.ipynb` file | **4-Tab Dark-Mode Streamlit Web App** deployed live on Streamlit Cloud with Plotly Radar Charts, CSV export & Spotify links |

---

## 🏗️ System Architecture

```mermaid
flowchart LR
    A["Raw Spotify Dataset<br/>114,000 Tracks (21 Cols)"] --> B["Cleaning & Feature Eng.<br/>src/clean_and_load_db.py"]
    B --> C["Clean Dataset<br/>81,198 Unique Tracks"]
    C --> D[("SQLite DB (Indexed)<br/>spotify.db")]
    C --> E["Cloud Artifact<br/>spotify_clean.csv.gz"]
    D --> F["SQL Analytics Engine<br/>src/sql_queries.py"]
    C --> G["SciPy Hypothesis Tests<br/>& K-Means (6 Vibes)"]
    C --> H["Cosine Similarity Engine<br/>src/recommender.py"]
    C --> I["Balanced ML Pipeline<br/>src/train_model.py"]
    G --> J["vibe_clustering.joblib"]
    I --> K["hit_predictor.joblib<br/>(ROC-AUC 0.9078)"]
    F --> L["4-Tab Dark-Mode Web App<br/>app.py (Streamlit + Plotly)"]
    G --> L
    H --> L
    J --> L
    K --> L
    L --> M["Live Cloud Deployment<br/>spotify-hit-dna-studio.streamlit.app"]
```

---

## ✨ Interactive Studio Features (4 Tabs)

| Tab | Module / Engine | What Users Can Do |
| :--- | :--- | :--- |
| **1. 🎧 Mood Playlist Studio** | `MinMaxScaler` + `Cosine Similarity` | Choose from 5 mood presets (*Deep Study, Gym Workout, Party, Late Night Chill, Rainy Day*) or tune 7 Audio DNA sliders + Genre/Popularity filters → instant **Top-N Playlist**, **Target vs Playlist Plotly Radar Chart**, clickable **`▶ Listen` Spotify links**, and **CSV Export**. |
| **2. 🔍 Song DNA Matcher** | Vector Nearest Neighbors + `K-Means` | Search across the **Top 10,000** most popular Spotify tracks → inspect its **Audio DNA Radar**, assigned **K-Means Music Vibe badge**, and **Top-N musically closest tracks** (cross-genre or same-genre). |
| **3. 📊 Hit-Song DNA, SQL & Stats Lab** | `SQLite` + `SciPy` | Explore live SQL-powered charts (Hit vs Non-Hit DNA, 3–4 min Length Sweet Spot, Top Genres, Top Hit Artists via CTE + `RANK()`), 6 K-Means Vibe hit rates, the **Formal Hypothesis Testing table**, and an interactive **SQL Code Viewer**. |
| **4. 🚀 Hit-Song ML Predictor** | `Scikit-Learn Pipeline` | Design a custom track (Genre, Explicit, Duration, Loudness, Tempo & 7 Audio DNA sliders) → real-time **Hit-Potential Gauge (0–100%)**, **Predicted Vibe Cluster**, **Feature Importance chart**, and **Model Benchmark table**. |

---

## 🧹 Data Quality Engineering (`114,000 → 81,198`)

Real-world data inspection (`src/clean_and_load_db.py`) uncovered major noise hidden inside the raw Spotify dataset:

* **24,259 duplicate `track_id` rows** — identical songs duplicated across multiple genre tags (sorted by highest popularity before deduplicating so recommendations never repeat tracks).
* **8,384 duplicate `(track_name, artists)` re-releases** — identical tracks appearing under compilation albums.
* **157 invalid zero-BPM tracks (`tempo <= 0`)** & **1 zero-duration track (`duration_ms <= 0`)** — silence/non-musical anomalies removed.
* **Missing metadata rows** (`artists`, `album_name`, `track_name`) cleanly dropped.
* **Engineered Features:** `duration_min` (human-readable minutes), `is_hit` (`1` if `popularity >= 70`, capturing **3,015 Hit Songs = 3.71%**), and direct `spotify_url` playback links.

---

## 📊 Key Data Science Findings (SQL + Statistical Validation)

Every visual insight discovered via SQL was formally validated with non-parametric and categorical hypothesis tests (`α = 0.05`):

| Hypothesis Tested | Method | Group A Mean | Group B Mean | `p-value` | Statistically Proven Conclusion |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Explicit vs Clean Hit Rate (%)** | Chi-Square | `7.70%` | `3.34%` | `2.67e-75` | Explicit tracks achieve **2.3× higher Hit Rate** |
| **3–4 min vs Other Lengths (Hit Rate %)** | Chi-Square | `5.21%` | `2.89%` | `2.15e-62` | **3–4 minutes** is the proven Hit-Song Sweet Spot |
| **Hit vs Non-Hit Instrumentalness** | Mann-Whitney U | `0.035` | `0.190` | `9.62e-115` | Vocal tracks overwhelmingly dominate chart hits |
| **Hit vs Non-Hit Loudness (dB)** | Mann-Whitney U | `-6.76` | `-8.64` | `2.11e-89` | Hit songs are mastered significantly louder |
| **Hit vs Non-Hit Danceability** | Mann-Whitney U | `0.621` | `0.558` | `9.23e-79` | Hit songs are significantly more danceable |
| **Hit vs Non-Hit Valence (Happiness)** | Mann-Whitney U | `0.510` | `0.462` | `4.76e-26` | Hit tracks lean significantly more upbeat |

### 🎵 6 Natural Music Vibes Discovered via K-Means (`StandardScaler` + `K=6`)

| Discovered Music Vibe | Tracks | Hit Rate % | Audio DNA Signature |
| :--- | :---: | :---: | :--- |
| 🎉 **Feel-Good Dance & Party** | `26,038` | **`5.82%`** 🏆 | High Danceability (`0.70`), High Valence (`0.70`), Energy (`0.72`) |
| 🎸 **High-Energy Rock & Workout** | `20,116` | `3.98%` | Peak Energy (`0.82`), Fast Tempo (`139.4 BPM`), Low Acoustic (`0.08`) |
| 🍂 **Acoustic Vocal & Chill** | `17,091` | `3.41%` | High Acoustic (`0.68`), Vocal (`Inst 0.04`), Soft Energy (`0.39`) |
| 🎧 **Electronic & Instrumental Beats** | `10,104` | `0.64%` | High Energy (`0.75`), High Instrumental (`0.79`), Tempo (`126.9 BPM`) |
| 🎹 **Calm Piano & Deep Study** | `6,308` | `0.48%` | Peak Acoustic (`0.87`), High Instrumental (`0.78`), Very Low Energy (`0.18`) |
| 🎤 **Spoken Word / Comedy & Rap** | `1,541` | `1.43%` | Peak Speechiness (`0.72`), Tempo (`105.6 BPM`) |

<details>
<summary><b>🔎 Click to inspect sample SQL Query (CTE + Window Function) used in <code>src/sql_queries.py</code></b></summary>

```sql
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
LIMIT 10;
```

*Top Ranked Artists Returned:* **#1 BTS** (50 hits), **#2 Billie Eilish** (26/28 tracks), **#3 Bad Bunny** (22/22 — 100% hit rate, max popularity 97).

</details>

---

## ⚖️ ML Model Benchmark & Feature Importance

Because only **3.71%** of tracks are Hit Songs (`popularity >= 70`), optimizing raw accuracy is misleading (a dummy "never-hit" model gets 96.3% accuracy with 0% recall). Both models were trained with **`class_weight="balanced"`** inside leak-free **`Pipeline + ColumnTransformer`** architectures on an **80/20 stratified split** (`64,958` train / `16,240` test):

| Model | ROC-AUC | PR-AUC | Recall (Hits Caught) | Precision | F1-Score | Artifact Size |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 🏆 **Logistic Regression (Balanced)** | **`0.9078`** | **`0.2933`** | **`85.90%`** | **`0.1386`** | **`0.2387`** | **`< 5 KB`** |
| Random Forest (Balanced, `max_depth=16`) | `0.8524` | `0.2600` | `75.12%` | `0.1185` | `0.2047` | `~4 MB` |

> **Why Logistic Regression Beat Random Forest:**
> One-hot encoding `114` music genres creates a wide sparse feature matrix (`125` columns). Regularized linear models learn clean, global additive weights across high-dimensional sparse genre indicators without overfitting, achieving **+5.5% higher ROC-AUC**, **+10.8% higher Recall**, and near-instant inference in production.

### Relative Feature Importance (Top Drivers of Hit Potential)

```text
track_genre        ██████████████████████████████  42.94%
instrumentalness   ██████████                      14.37%
energy             █████                            6.73%
acousticness       ████                             6.43%
loudness           ████                             6.31%
duration_min       ███                              4.76%
liveness           ███                              4.59%
danceability       ███                              3.73%
valence            ██                               3.03%
explicit           ██                               2.78%
speechiness        ██                               2.28%
tempo              █                                2.06%
```

---

## 🗂️ Repository Structure

```text
spotify-hit-dna-studio/
├── .streamlit/
│   └── config.toml                 # Spotify Dark-Mode UI Theme (#1DB954 / #0E1117)
├── data/processed/
│   └── spotify_clean.csv.gz        # Compact cleaned dataset (7.34 MB, cloud-ready)
├── models/
│   ├── hit_predictor.joblib        # Serialized Best ML Pipeline (ROC-AUC 0.9078)
│   └── vibe_clustering.joblib      # Fitted StandardScaler + K-Means (K=6)
├── src/
│   ├── __init__.py
│   ├── clean_and_load_db.py        # Step 2: Cleaning, Feature Engineering & SQLite Loader
│   ├── sql_queries.py              # Step 3: 6 Analytical SQL Queries (CTEs, Window Functions)
│   ├── stats_and_clustering.py     # Step 4: Hypothesis Tests (SciPy) & K-Means Vibe Clustering
│   ├── recommender.py              # Step 5A: Cosine Similarity Mood & Song DNA Recommender
│   └── train_model.py              # Step 5B: Baseline vs Random Forest ML Benchmark Pipeline
├── app.py                          # Step 6: 4-Tab Interactive Streamlit Web Application
├── requirements.txt                # Pinned Python dependencies
└── README.md
```

---

## 🚀 Run Locally

### Option 1: Launch the App Immediately *(uses included cleaned cloud artifact & models)*
```bash
git clone https://github.com/adeeshachathurmina-ux/spotify-hit-dna-studio.git
cd spotify-hit-dna-studio

python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

### Option 2: Reproduce the Entire Data & ML Pipeline from Scratch
Place the raw [Spotify Tracks Dataset](https://huggingface.co/datasets/maharshipandya/spotify-tracks-dataset) at `data/raw/dataset.csv`, then run:
```bash
python src/clean_and_load_db.py       # Clean 114k -> 81,198 tracks & build indexed spotify.db
python src/sql_queries.py             # Run 6 analytical SQL queries
python src/stats_and_clustering.py    # Run SciPy hypothesis tests & K-Means (K=6)
python src/recommender.py             # Smoke-test Cosine Similarity recommendations
python src/train_model.py             # Train & benchmark ML classifiers -> models/hit_predictor.joblib
streamlit run app.py                  # Launch interactive studio at http://localhost:8501
```

---

## 🗺️ Future Roadmap (v2.0)

- [ ] **SHAP Per-Track Explanations:** Waterfall charts showing *why* a specific user-designed song received its exact Hit Probability score.
- [ ] **Spotify OAuth Integration:** One-click export of generated Mood Playlists directly into a user's personal Spotify account.
- [ ] **CI/CD Quality Gate:** Automated `pytest` + Streamlit `AppTest` verification via GitHub Actions on every push.

---

## 👨‍💻 Author

**Adeesha Chathurmina**
*BSc (Honors) in Data Science Undergraduate — NSBM Green University*

<p>
  <a href="https://github.com/adeeshachathurmina-ux">
    <img src="https://img.shields.io/badge/GitHub-adeeshachathurmina--ux-161B22?style=flat-square&logo=github&logoColor=white" alt="GitHub Profile" />
  </a>
  <a href="https://spotify-hit-dna-studio.streamlit.app/">
    <img src="https://img.shields.io/badge/Live_App-Spotify_Hit--Song_DNA_Studio-1DB954?style=flat-square&logo=streamlit&logoColor=white" alt="Live App" />
  </a>
</p>

---
<div align="center">
  <sub>Built with Python, SQLite, SciPy, Scikit-Learn, Plotly & Streamlit • Dataset: Maharshi Pandya Spotify Tracks Dataset</sub>
</div>
