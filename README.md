# Spotify "Hit-Song DNA" & Mood Playlist Studio

An end-to-end Data Science web application built using **Python, SQLite (SQL), Statistics, Scikit-Learn, Plotly, and Streamlit** on 114,000+ Spotify tracks.

## Features (In Progress)
- [x] **Step 1 & 2:** Project Setup, Data Cleaning (`114,000 -> 81,198` clean unique tracks), Feature Engineering & SQLite Database with indexes
- [x] **Step 3:** SQL Analytical Queries (`src/sql_queries.py`)
- [x] **Step 4:** Statistical Hypothesis Testing & K-Means Vibe Clustering (`src/stats_and_clustering.py`)
- [x] **Step 5:** Cosine Similarity Mood Recommender (`src/recommender.py`) & Hit-Song ML Classifier (`src/train_model.py`, ROC-AUC `0.9078`)
- [ ] **Step 6:** Interactive Dark-Mode Streamlit Web App & Live Deployment

## Quick Start
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python src/clean_and_load_db.py
```
