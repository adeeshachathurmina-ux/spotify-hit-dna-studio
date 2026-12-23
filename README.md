<div align="center">

# 🎧 Spotify "Hit-Song DNA" & Mood Playlist Studio

### End-to-End Music Intelligence, Statistical Analytics & Explainable ML Platform

<p>
  <a href="https://spotify-hit-dna-studio.streamlit.app/">
    <img src="https://img.shields.io/badge/🚀_LIVE_WEB_APP-Launch_Studio-1DB954?style=for-the-badge&logo=streamlit&logoColor=white" alt="Launch Live App" />
  </a>
  <a href="https://github.com/adeeshachathurmina-ux/spotify-hit-dna-studio/actions/workflows/ci.yml">
    <img src="https://github.com/adeeshachathurmina-ux/spotify-hit-dna-studio/actions/workflows/ci.yml/badge.svg" alt="CI Quality Gate" />
  </a>
  <a href="https://github.com/adeeshachathurmina-ux/spotify-hit-dna-studio">
    <img src="https://img.shields.io/badge/GitHub-Source_Code-161B22?style=for-the-badge&logo=github&logoColor=white" alt="GitHub Repo" />
  </a>
</p>

<p>
  <img src="https://img.shields.io/badge/Python-3.13-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/SQLite-Parameterized_SQL-003B57?style=flat-square&logo=sqlite&logoColor=white" alt="SQLite" />
  <img src="https://img.shields.io/badge/Scikit--Learn-5--Fold_CV_Pipeline-F7931E?style=flat-square&logo=scikitlearn&logoColor=white" alt="Scikit-Learn" />
  <img src="https://img.shields.io/badge/SciPy-Hypothesis_Testing-8CAAE6?style=flat-square&logo=scipy&logoColor=white" alt="SciPy" />
  <img src="https://img.shields.io/badge/Plotly-Interactive_Charts-3F4F75?style=flat-square&logo=plotly&logoColor=white" alt="Plotly" />
  <img src="https://img.shields.io/badge/Tracks_Analyzed-81,198-1DB954?style=flat-square" alt="Tracks Analyzed" />
  <img src="https://img.shields.io/badge/5--Fold_CV_ROC--AUC-0.9119-1DB954?style=flat-square" alt="5-Fold CV ROC-AUC" />
</p>

<p>
  <a href="#-live-demo">Live Demo</a> •
  <a href="#-why-this-project-stands-out">Why It Stands Out</a> •
  <a href="#%EF%B8%8F-system-architecture">Architecture</a> •
  <a href="#-key-data-science-findings">Findings & Stats</a> •
  <a href="#%EF%B8%8F-ml-model-benchmark--explainability">ML & Explainability</a> •
  <a href="#-known-limitations">Limitations</a> •
  <a href="#-run-locally">Quick Start</a>
</p>

</div>

---

## 🌐 Live Demo

> **Experience the interactive 4-tab dark-mode web application live in your browser (zero setup required):**
>
> ### 👉 [**https://spotify-hit-dna-studio.streamlit.app/**](https://spotify-hit-dna-studio.streamlit.app/)

*Craft custom mood playlists with live **Spotify playback links**, search across all **81,198 tracks** to inspect any song's **Audio DNA Radar**, explore **parameterized SQL & Hypothesis Testing insights**, and design your own track with **exact per-song ML explanations** in real time.*

---

## 🏆 Why This Project Stands Out

Most music data projects stop at a single Jupyter Notebook running `.fit()` on a static CSV. This repository was engineered as a **modular, CI-tested, production-style Data Science system**:

| Dimension | Typical Notebook Project | Spotify Hit-Song DNA Studio (v2.0) |
| :--- | :--- | :--- |
| **Data Quality** | Assumes Kaggle CSV is clean | Audited 114,000 rows; removed **32,802** multi-genre duplicates, zero-BPM tracks & nulls → **81,198** clean unique tracks |
| **Data Layer** | Reads flat CSV in memory | Indexed **SQLite DB** with **100% parameterized SQL (`?`)**, `HAVING`, `CASE WHEN`, **CTEs (`WITH`)**, & **`RANK() OVER`** |
| **Statistical Rigor** | Visual intuition only | Formal **Mann-Whitney U** & **Chi-Square** hypothesis tests (`α = 0.05`) proving every key insight mathematically |
| **Clustering Validation** | Picks arbitrary `K` | Evaluated **K=3..10** (Elbow Inertia & Silhouette) proving **`K=6` hits the global Silhouette peak (`0.2084`)** |
| **Imbalanced ML & CV** | Single split + misleading Accuracy | **5-Fold Stratified CV (`0.9119 ± 0.0083` ROC-AUC)** + leak-free **Decision Threshold Tuning (`t=0.85` → +52% F1)** |
| **Explainability** | Black-box prediction only | Exact **per-song linear log-odds explanations** (green `+` vs red `-` drivers) matching the deployed winning model |
| **Engineering & CI** | No tests, messy scripts | Automated **`pytest` + Streamlit `AppTest`** suite running via **GitHub Actions CI** on every commit |

---

## 🏗️ System Architecture

```mermaid
flowchart LR
    A["Raw Spotify Dataset<br/>114,000 Tracks (21 Cols)"] --> B["Cleaning & Feature Eng.<br/>src/clean_and_load_db.py"]
    B --> C["Clean Dataset<br/>81,198 Unique Tracks"]
    C --> D[("SQLite DB (Indexed)<br/>spotify.db")]
    C --> E["Cloud Artifact<br/>spotify_clean.csv.gz"]
    D --> F["Parameterized SQL Engine<br/>src/sql_queries.py"]
    C --> G["SciPy Hypothesis Tests<br/>& K-Means (K=3..10 -> 6)"]
    C --> H["Cosine Similarity Engine<br/>src/recommender.py"]
    C --> I["5-Fold CV & Tuned ML<br/>src/train_model.py"]
    G --> J["vibe_clustering.joblib"]
    I --> K["hit_predictor.joblib<br/>(8.9 KB, Per-Song Exp.)"]
    F --> L["4-Tab Dark-Mode Web App<br/>app.py (Streamlit + Plotly)"]
    G --> L
    H --> L
    J --> L
    K --> L
    L --> M["GitHub Actions CI<br/>pytest + AppTest"]
    L --> N["Live Cloud Deployment<br/>spotify-hit-dna-studio.streamlit.app"]
```

---

## ✨ Interactive Studio Features (4 Tabs)

| Tab | Engine / Methods | What Users Can Do |
| :--- | :--- | :--- |
| **1. 🎧 Mood Playlist Studio** | `MinMaxScaler` + `Cosine Similarity` | Choose from 5 mood presets (*Deep Study, Gym Workout, Party, Late Night Chill, Rainy Day*) or tune 7 Audio DNA sliders + Genre/Popularity filters → instant **Top-N Playlist**, **Target vs Playlist Plotly Radar Chart**, clickable **`▶ Listen` Spotify links**, and **CSV Export**. |
| **2. 🔍 Song DNA Matcher (81k Search)** | Full-Catalog Search + `K-Means` | Search **any song or artist across all 81,198 tracks** → inspect its **Audio DNA Radar**, assigned **K-Means Music Vibe badge**, and **Top-N musically closest tracks** (cross-genre or same-genre). |
| **3. 📊 Hit-Song DNA, SQL & Stats Lab** | Parameterized `SQLite` + `SciPy` | Explore live SQL charts (Hit vs Non-Hit DNA, 3–4 min Length Sweet Spot, Top Genres, Top Hit Artists via CTE + `RANK()`), **K=3..10 Elbow & Silhouette validation**, the **Hypothesis Testing table**, and an interactive **SQL Code Viewer**. |
| **4. 🚀 Explainable Hit-Song ML Predictor** | 5-Fold CV `Pipeline` + Linear Contributions | Design a custom track → switch between **F1-Optimized (`t=0.85`)** & **High-Recall (`t=0.50`)** modes, view live **Hit-Potential Gauge**, inspect **exact Per-Song `+`/`-` Drivers**, global directional coefficients, and the **Precision-Recall Threshold Curve**. |

---

## 🧹 Data Quality Engineering (`114,000 → 81,198`)

Real-world data inspection (`src/clean_and_load_db.py`) uncovered major noise hidden inside the raw Spotify dataset:

* **24,259 duplicate `track_id` rows** — identical songs duplicated across multiple genre tags (sorted by highest popularity before deduplicating so recommendations never repeat tracks).
* **8,384 duplicate `(track_name, artists)` re-releases** — identical tracks appearing under compilation albums.
* **157 invalid zero-BPM tracks (`tempo <= 0`)** & **1 zero-duration track (`duration_ms <= 0`)** — silence/non-musical anomalies removed.
* **Missing metadata rows** (`artists`, `album_name`, `track_name`) cleanly dropped.
* **Engineered Features:** `duration_min` (minutes), `is_hit` (`1` if `popularity >= 70`, capturing **3,015 Hit Songs = 3.71%**), and direct `spotify_url` playback links.

---

## 📊 Key Data Science Findings (SQL + Statistical Validation)

Every visual insight discovered via parameterized SQL was formally validated with non-parametric and categorical hypothesis tests (`α = 0.05`):

| Hypothesis Tested | Method | Group A Mean | Group B Mean | `p-value` | Statistically Proven Conclusion |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Explicit vs Clean Hit Rate (%)** | Chi-Square | `7.70%` | `3.34%` | `2.67e-75` | Explicit tracks achieve **2.3× higher Hit Rate** |
| **3–4 min vs Other Lengths (Hit Rate %)** | Chi-Square | `5.21%` | `2.89%` | `2.15e-62` | **3–4 minutes** is the proven Hit-Song Sweet Spot |
| **Hit vs Non-Hit Instrumentalness** | Mann-Whitney U | `0.035` | `0.190` | `9.62e-115` | Vocal tracks overwhelmingly dominate chart hits |
| **Hit vs Non-Hit Loudness (dB)** | Mann-Whitney U | `-6.76` | `-8.64` | `2.11e-89` | Hit songs are mastered significantly louder |
| **Hit vs Non-Hit Danceability** | Mann-Whitney U | `0.621` | `0.558` | `9.23e-79` | Hit songs are significantly more danceable |
| **Hit vs Non-Hit Valence (Happiness)** | Mann-Whitney U | `0.510` | `0.462` | `4.76e-26` | Hit tracks lean significantly more upbeat |

### 🎵 Empirical K-Means Validation (`K=3..10`) → 6 Optimal Music Vibes

Testing `K=3` through `K=10` confirmed that **`K=6` achieves the highest Silhouette Score (`0.2084`)** right at the Elbow inflection point:

| Discovered Music Vibe | Tracks | Hit Rate % | Audio DNA Signature |
| :--- | :---: | :---: | :--- |
| 🎉 **Feel-Good Dance & Party** | `26,038` | **`5.82%`** 🏆 | High Danceability (`0.70`), High Valence (`0.70`), Energy (`0.72`) |
| 🎸 **High-Energy Rock & Workout** | `20,116` | `3.98%` | Peak Energy (`0.82`), Fast Tempo (`139.4 BPM`), Low Acoustic (`0.08`) |
| 🍂 **Acoustic Vocal & Chill** | `17,091` | `3.41%` | High Acoustic (`0.68`), Vocal (`Inst 0.04`), Soft Energy (`0.39`) |
| 🎧 **Electronic & Instrumental Beats** | `10,104` | `0.64%` | High Energy (`0.75`), High Instrumental (`0.79`), Tempo (`126.9 BPM`) |
| 🎹 **Calm Piano & Deep Study** | `6,308` | `0.48%` | Peak Acoustic (`0.87`), High Instrumental (`0.78`), Very Low Energy (`0.18`) |
| 🎤 **Spoken Word / Comedy & Rap** | `1,541` | `1.43%` | Peak Speechiness (`0.72`), Tempo (`105.6 BPM`) |

<details>
<summary><b>🔎 Click to inspect parameterized SQL Query (CTE + Window Function) in <code>src/sql_queries.py</code></b></summary>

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
LIMIT ?;
```

*Top Ranked Artists Returned:* **#1 BTS** (50 hits), **#2 Billie Eilish** (26/28 tracks), **#3 Bad Bunny** (22/22 — 100% hit rate, max popularity 97).

</details>

---

## ⚖️ ML Model Benchmark & Explainability

Because only **3.71%** of tracks are Hit Songs (`popularity >= 70`), optimizing raw accuracy is misleading. Both models were validated using **5-Fold Stratified Cross-Validation** on the `64,958`-track training set inside leak-free **`Pipeline + ColumnTransformer`** workflows, followed by **leak-free Decision Threshold Optimization** on a separate validation split before testing on the held-out `16,240`-track test set:

### 1. 5-Fold Stratified Cross-Validation (Training Set)

| Model | CV ROC-AUC (Mean ± Std) | CV PR-AUC (Mean ± Std) |
| :--- | :---: | :---: |
| 🏆 **Logistic Regression (Balanced)** | **`0.9119 ± 0.0083`** | **`0.2970 ± 0.0245`** |
| Random Forest (Balanced) | `0.8541 ± 0.0151` | `0.2852 ± 0.0451` |

### 2. Held-Out Test Set Benchmark & Threshold Tuning (`16,240` Tracks)

| Model & Decision Threshold | ROC-AUC | PR-AUC | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression (High-Recall, `t = 0.50`)** | `0.9078` | `0.2933` | `13.86%` | **`85.90%`** | `0.2387` |
| 🏆 **Logistic Regression (F1-Tuned, `t = 0.85`)** | **`0.9078`** | **`0.2933`** | **`28.50%`** | `49.92%` | **`0.3629`** |
| Random Forest (Balanced, `t = 0.50`) | `0.8524` | `0.2600` | `11.85%` | `75.12%` | `0.2047` |

> **Engineering Takeaways:**
> * **Why Logistic Regression Beat Random Forest:** One-hot encoding `114` music genres produces a wide sparse feature space (`125` columns). Regularized linear models learn global weights cleanly across sparse genre indicators without overfitting (**+5.8% CV ROC-AUC**), while staying ultra-compact (**8.9 KB**).
> * **Threshold Tuning Impact:** Raising the decision threshold from `0.50` to `0.85` (tuned without touching the test set) **more than doubled Precision (`13.86% → 28.50%`)** and boosted **F1-Score by +52% (`0.2387 → 0.3629`)**.

### 3. True Deployed Model Audio Drivers (Standardized Log-Odds Weights)

```text
loudness           [+]  ███████████       +0.220  (Louder mastering boosts Hit odds)
explicit           [+]  █████████         +0.171  (Explicit tracks boost Hit odds)
danceability       [+]  ███████           +0.148  (Higher danceability helps Hits)
valence            [+]  █                 +0.019  (Slightly more upbeat)
--------------------------------------------------------------------------------
instrumentalness   [-]  ██████████████████ -0.375  (Vocal tracks strongly beat instrumental)
acousticness       [-]  █████████████      -0.267  (Overly acoustic tracks lower Hit odds)
energy             [-]  ██████████         -0.197  (Once genre/loudness controlled)
liveness           [-]  ██████████         -0.196  (Studio recordings beat live tracks)
speechiness        [-]  █████              -0.110  (Spoken-word lowers chart Hit odds)
```

---

## ⚠️ Known Limitations

Honest recognition of real-world data boundaries:
1. **Unobserved External Factors:** Audio DNA and Genre alone cannot observe **artist celebrity/fanbase size**, **TikTok/social virality**, or **record label marketing spend** — which explains why ROC-AUC is strong (`0.91`) while PR-AUC plateaus around `0.29` on this 3.71% imbalanced target.
2. **Temporal Popularity Snapshot:** Spotify's `popularity` metric is dynamic and decays over time; the dataset captures a single historical snapshot rather than longitudinal chart trajectories.

---

## 🗂️ Repository Structure

```text
spotify-hit-dna-studio/
├── .github/workflows/
│   └── ci.yml                      # Automated GitHub Actions CI (pytest + Streamlit AppTest)
├── .streamlit/
│   └── config.toml                 # Spotify Dark-Mode UI Theme (#1DB954 / #0E1117)
├── data/processed/
│   └── spotify_clean.csv.gz        # Compact cleaned dataset (7.34 MB, cloud-ready)
├── models/
│   ├── hit_predictor.joblib        # Serialized 5-Fold CV Pipeline + PR Curve (8.9 KB)
│   └── vibe_clustering.joblib      # Fitted StandardScaler + K-Means (K=6) + Elbow curve
├── notebooks/
│   └── 01_eda_and_modeling.ipynb   # Companion reproducible EDA & Benchmarking notebook
├── src/
│   ├── __init__.py
│   ├── clean_and_load_db.py        # Data Cleaning, Feature Engineering & SQLite Loader
│   ├── sql_queries.py              # 6 Parameterized SQL Queries (CTEs, Window Functions)
│   ├── stats_and_clustering.py     # SciPy Hypothesis Tests & K-Means K=3..10 Validation
│   ├── recommender.py              # Cosine Similarity Mood & Song DNA Recommender
│   └── train_model.py              # 5-Fold CV, Threshold Tuning & Per-Song Explainability
├── tests/
│   └── test_pipeline.py            # Automated pytest Suite (SQL, Stats, ML & AppTest)
├── app.py                          # 4-Tab Interactive Streamlit Web Application
├── requirements.txt                # Production runtime dependencies
├── requirements-dev.txt            # Automated testing dependencies (pytest)
└── README.md
```

---

## 🚀 Run Locally & Run Tests

### 1. Launch the Web App Immediately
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

### 2. Run the Automated Test Suite (`pytest` + Streamlit `AppTest`)
```bash
pip install -r requirements-dev.txt
pytest -v
```

### 3. Reproduce the Full Data & ML Pipeline from Scratch
Place the raw [Spotify Tracks Dataset](https://huggingface.co/datasets/maharshipandya/spotify-tracks-dataset) at `data/raw/dataset.csv`, then run:
```bash
python src/clean_and_load_db.py       # Clean 114k -> 81,198 tracks & build indexed spotify.db
python src/sql_queries.py             # Run 6 parameterized SQL queries
python src/stats_and_clustering.py    # Run SciPy hypothesis tests & K-Means K=3..10 evaluation
python src/recommender.py             # Smoke-test Cosine Similarity recommendations
python src/train_model.py             # Run 5-Fold CV, Threshold Tuning & save ML artifact
```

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
  <sub>Built with Python, SQLite, SciPy, Scikit-Learn, Plotly, Pytest & Streamlit • Dataset: Maharshi Pandya Spotify Tracks Dataset</sub>
</div>
