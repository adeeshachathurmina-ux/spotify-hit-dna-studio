<div align="center">

# 🎧 Spotify "Hit-Song DNA" & Mood Playlist Studio

### Data Science Web Application for Music Analytics, Mood Recommendations & Hit-Song Prediction

<p>
  <a href="https://spotify-hit-dna-studio.streamlit.app/">
    <img src="https://img.shields.io/badge/🚀_LIVE_WEB_APP-Try_It_Now-1DB954?style=for-the-badge&logo=streamlit&logoColor=white" alt="Live App" />
  </a>
  <a href="https://github.com/adeeshachathurmina-ux/spotify-hit-dna-studio/actions/workflows/ci.yml">
    <img src="https://github.com/adeeshachathurmina-ux/spotify-hit-dna-studio/actions/workflows/ci.yml/badge.svg" alt="CI Pipeline" />
  </a>
  <a href="https://github.com/adeeshachathurmina-ux/spotify-hit-dna-studio">
    <img src="https://img.shields.io/badge/GitHub-Source_Code-161B22?style=for-the-badge&logo=github&logoColor=white" alt="GitHub" />
  </a>
</p>

<p>
  <img src="https://img.shields.io/badge/Python-3.13-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/SQLite-SQL-003B57?style=flat-square&logo=sqlite&logoColor=white" alt="SQLite" />
  <img src="https://img.shields.io/badge/Scikit--Learn-ML-F7931E?style=flat-square&logo=scikitlearn&logoColor=white" alt="Scikit-Learn" />
  <img src="https://img.shields.io/badge/Plotly-Charts-3F4F75?style=flat-square&logo=plotly&logoColor=white" alt="Plotly" />
  <img src="https://img.shields.io/badge/Streamlit-Web_App-FF4B4B?style=flat-square&logo=streamlit&logoColor=white" alt="Streamlit" />
</p>

</div>

---

## 🌐 Live App & Screenshots

👉 **[https://spotify-hit-dna-studio.streamlit.app/](https://spotify-hit-dna-studio.streamlit.app/)**

### Dashboard Overview & Hero KPIs
![Spotify Hit-Song DNA Studio Overview](docs/screenshots/hero_overview.png)

### 🎧 Mood Playlist Studio (Cosine Similarity + Clickable Spotify Links)
![Mood Playlist Studio](docs/screenshots/mood_playlist.png)

### 🚀 Hit-Song Predictor (Logistic Regression ML + Comparison Radar)
![Hit-Song Predictor](docs/screenshots/hit_predictor.png)

---

## 📖 Project Overview

This project analyzes **114,000 Spotify tracks** (cleaned down to **81,198 unique songs** across **114 genres**) and turns the analysis into an interactive dark-mode web application.

### What You Can Do in the App
1. **🤖 AI Mood DJ (Global Multilingual AI Mode — English, Sinhala, Baila, Tamil, Hindi & More!):** Ask for ANY mood, language, or artist in plain English or Singlish (e.g., *"energetic hoda baila sinhala song ekak denna"*, *"Kasun Kalhara romantic"*, *"Tamil kuthu"*, or *"make it faster and happier!"*) → combines our **Built-in TF-IDF NLP AI** (plus optional **Google Gemini `gemini-helium`**) with **Live Global Music Search (iTunes + Deezer APIs, zero API keys!)** to return real songs in ANY language with **Album Art, 30-second in-app audio previews, Radar Charts, and Spotify links**!
2. **🎧 Mood Playlist Studio:** Pick a mood preset (*Deep Study, Gym Workout, Party, Late Night Chill, Rainy Day*) or adjust 7 Audio DNA sliders → generates a matching playlist using **Cosine Similarity**, displays a **Plotly Radar Chart**, includes direct **Spotify Listen links**, and exports to CSV.
3. **🔍 Similar Song Finder:** Search any song or artist across all **81,198 tracks** to compare its Audio DNA and discover the Top 10 most musically similar tracks.
4. **📊 Data Insights (SQL & Stats):** Explore parameterized **SQLite SQL queries** (Top Genres, Top Hit Artists, Explicit vs Clean, Song Length Sweet Spot, Hit vs Regular Audio DNA) backed by dynamic **Chi-Square statistical tests**.
5. **🚀 Hit-Song Predictor (ML):** Design a custom song and predict its **Hit-Song Potential** (`popularity >= 70`) using a balanced **Logistic Regression** model (`ROC-AUC: 0.908`, `Recall: 85.9%`) alongside a **Your Song vs Average Hit** Radar Chart.

---

## 📊 Key Findings

* **Data Cleaning (`114,000 → 81,198`):** Removed duplicate songs listed across multiple genres, missing names, and invalid zero-BPM tracks. Only **3.71%** (`3,015` songs) qualify as Hits (`popularity >= 70`).
* **3–4 Minute Sweet Spot:** Songs between **3 and 4 minutes** have the highest Hit Rate (**5.21%** vs **2.89%** for other lengths, *Chi-Square p < 0.001*).
* **Explicit vs Clean:** Explicit songs have more than **2× the Hit Rate** (**7.70%** vs **3.34%**, *Chi-Square p < 0.001*).
* **Hit-Song Audio Profile:** Hit songs tend to have **vocals** (very low `instrumentalness`: `0.035` vs `0.190`), **higher danceability** (`0.621` vs `0.558`), and **louder mastering** (`-6.76 dB` vs `-8.64 dB`).

---

## 🗂️ Simple Project Structure

```text
spotify-hit-dna-studio/
├── .github/workflows/ci.yml      # GitHub Actions CI (Syntax Check + Pytest)
├── .streamlit/config.toml        # Spotify Dark Theme
├── docs/screenshots/             # Live app preview screenshots
├── data/processed/
│   └── spotify_clean.csv.gz      # Cleaned dataset (81,198 unique tracks)
├── models/
│   └── hit_predictor.joblib      # Trained Logistic Regression pipeline
├── src/
│   ├── ai_dj.py                  # AI Mood DJ (TF-IDF NLP + optional Google Gemini)
│   ├── clean_data.py             # Step 1: Data cleaning & SQLite database creation
│   ├── sql_analysis.py           # Step 2: 6 parameterized SQLite queries + Chi-Square tests
│   ├── recommender.py            # Step 3: Cosine Similarity mood & song recommender
│   └── train_model.py            # Step 4: 80/20 Logistic Regression Hit Predictor
├── tests/
│   └── test_app.py               # Automated pytest & Streamlit AppTest suite
├── app.py                        # Step 5: 5-Tab Streamlit Web Application (with AI Mode)
├── pytest.ini
├── requirements.txt
└── README.md
```

---

## ⚙️ CI/CD Workflow

* **CI (Continuous Integration — GitHub Actions):** Every push or pull request to `main` automatically runs a 2-stage workflow (`.github/workflows/ci.yml`):
  1. **Syntax Check:** Compiles `app.py`, `src/*.py`, and `tests/*.py` to catch syntax errors immediately.
  2. **Automated Tests (`pytest`):** Verifies parameterized SQLite SQL queries, dynamic Chi-Square tests, Cosine Similarity recommender, Logistic Regression ML model, and end-to-end Streamlit UI rendering (`AppTest`).
* **CD (Continuous Deployment — Streamlit Community Cloud):** Connected directly to `main`, automatically redeploying [spotify-hit-dna-studio.streamlit.app](https://spotify-hit-dna-studio.streamlit.app/) whenever new commits are pushed.

---

## ⚠️ Known Limitations

* **Class Imbalance Trade-Off:** Because only `3.71%` of tracks qualify as Hits, `class_weight='balanced'` prioritizes catching real Hits (**85.9% Recall**), which naturally results in lower Precision (**13.9%**) at the default `50%` cutoff.
* **Audio Features Only:** Real-world chart hits also depend heavily on artist fame, marketing budgets, and social media virality, which are not captured in audio DNA alone.
* **Static Snapshot:** Uses a historical public Spotify dataset rather than live streaming counts from the Spotify Web API.

---

## 🚀 How to Run Locally

```bash
git clone https://github.com/adeeshachathurmina-ux/spotify-hit-dna-studio.git
cd spotify-hit-dna-studio

python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt

streamlit run app.py
```

*(Optional: to re-run the cleaning and model training scripts from the raw [Spotify Tracks Dataset](https://huggingface.co/datasets/maharshipandya/spotify-tracks-dataset), place `dataset.csv` in `data/raw/` and run `python src/clean_data.py` followed by `python src/train_model.py`.)*

---

## 👨‍💻 Author

**Adeesha Chathurmina**
*BSc (Honors) in Data Science Undergraduate — NSBM Green University*
GitHub: [adeeshachathurmina-ux](https://github.com/adeeshachathurmina-ux)
