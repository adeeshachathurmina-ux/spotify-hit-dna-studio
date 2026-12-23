# 🎧 Spotify "Hit-Song DNA" & Mood Playlist Studio

An end-to-end Data Science & Machine Learning web application built with **Python, SQLite (SQL), Statistics, Scikit-Learn, Plotly, and Streamlit** using **114,000+ Spotify tracks** across 114 music genres.

---

## 🌟 What Makes This Project Stand Out?
Instead of a single static Jupyter Notebook, this project delivers a complete, modular, production-style Data Science system:
1. **Real-World Data Cleaning (`src/clean_and_load_db.py`):** Identified and removed `24,259` multi-genre duplicate `track_id` rows, `157` invalid zero-BPM tracks, and missing values (`114,000 -> 81,198` unique clean tracks) + engineered `duration_min`, `is_hit`, and direct `spotify_url` links.
2. **SQLite Relational Analytics (`src/sql_queries.py`):** Indexed SQLite database queried using `GROUP BY / HAVING`, `CASE WHEN` bucketing, **CTEs (`WITH`)**, and **Window Functions (`RANK() OVER`)**.
3. **Formal Statistical Validation (`src/stats_and_clustering.py`):** Proved key insights using **Mann-Whitney U** and **Chi-Square** hypothesis tests (`α = 0.05`) instead of relying only on visual intuition.
4. **Unsupervised Learning (`K-Means`):** Discovered **6 natural Music Vibe Clusters** using `StandardScaler` + `KMeans` (`Feel-Good Dance & Party`, `High-Energy Rock & Workout`, `Acoustic Vocal & Chill`, `Electronic & Instrumental Beats`, `Calm Piano & Deep Study`, `Spoken Word / Comedy & Rap`).
5. **Vector Recommendation Engine (`src/recommender.py`):** Fast **MinMaxScaler + Cosine Similarity** engine powering both custom Mood Sliders and Song DNA Matching, with live clickable Spotify track links & CSV playlist export.
6. **Imbalanced ML Classification (`src/train_model.py`):** Handled severe class imbalance (`3.71%` Hit Songs) using stratified splitting, leak-free `Pipeline + ColumnTransformer`, and `class_weight="balanced"`.

---

## 📊 Key Data Science Findings
* **3–4 Minute "Sweet Spot":** Songs between 3 and 4 minutes achieve a **5.21% Hit Rate** vs **2.89%** for all other lengths (*Chi-Square p = 2.15e-62*).
* **Explicit vs Clean:** Explicit tracks achieve **2.3x higher Hit Rate** (**7.70%** vs **3.34%**, *Chi-Square p = 2.67e-75*).
* **Hit-Song Audio DNA:** Hit tracks have dramatically lower `instrumentalness` (`0.035` vs `0.190`, *p = 9.62e-115*), louder mastering (`-6.76 dB` vs `-8.64 dB`), and higher `danceability` (`0.621` vs `0.558`).
* **Top Hit Vibe Cluster:** *Feel-Good Dance & Party* leads all 6 K-Means clusters with a **5.82% Hit Rate**.

---

## ⚖️ ML Model Benchmark (Held-Out Test Set: 16,240 Tracks)

| Model | ROC-AUC | PR-AUC | Recall (Hits Caught) | Precision | F1-Score |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 🏆 **Logistic Regression (Balanced)** | **0.9078** | **0.2933** | **85.90%** | 0.1386 | **0.2387** |
| Random Forest (Balanced) | 0.8524 | 0.2600 | 75.12% | 0.1185 | 0.2047 |

> **Key Takeaway:** Balanced Logistic Regression outperformed Random Forest by **+5.5% ROC-AUC** because linear models handle 114 one-hot encoded genre columns cleanly without overfitting, while keeping the production model artifact under **5 KB**.

---

## 🗂️ Project Structure
```text
spotify-hit-dna-studio/
├── .streamlit/config.toml        # Spotify Dark-Mode UI Theme
├── data/processed/
│   └── spotify_clean.csv.gz      # Compact cleaned dataset (cloud-ready)
├── models/
│   ├── hit_predictor.joblib      # Trained ML Pipeline (ROC-AUC 0.9078)
│   └── vibe_clustering.joblib    # Fitted StandardScaler + K-Means (K=6)
├── src/
│   ├── clean_and_load_db.py      # Data Cleaning, Feature Engineering & SQLite Loader
│   ├── sql_queries.py            # 6 Analytical SQL Queries (CTEs, Window Functions)
│   ├── stats_and_clustering.py   # Hypothesis Tests & K-Means Music Vibe Clustering
│   ├── recommender.py            # Cosine Similarity Mood & Song Recommender
│   └── train_model.py            # Baseline vs Random Forest ML Pipeline
├── app.py                        # 4-Tab Interactive Streamlit Web Application
└── requirements.txt
```

---

## 🚀 Run Locally
```bash
git clone https://github.com/adeeshachathurmina-ux/spotify-hit-dna-studio.git
cd spotify-hit-dna-studio
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```
