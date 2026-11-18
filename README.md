# Personalized TED Talks Recommendation System

Streamlit application and reproducible Python pipeline for discovering TED talks using TF-IDF content similarity, TED-curated related-talk links, and an optional session watchlist profile.

## What personalization means here

The supplied catalog has no per-user ratings, clicks, or watch history. Therefore this project cannot train a user-item collaborative-filtering model or claim learned audience preferences. It provides content-based personalization from a talk the user selects or the talks they save during the current session. The recommendation engine can also boost TED's own `related_talks` links as a curated hybrid signal. This is not user-behavior collaborative filtering.

## Setup

Use Python 3.10 or newer. From the project root:

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
```

Place the source dataset at `data/TED_Talk.csv`. The dataset is intentionally excluded from Git. Module 2 is `notebooks/Module_2_EDA.ipynb`; run it from the project root (or open it in Jupyter) to produce `data/ted_talks_processed.csv`. The dataset should contain the TED talk metadata and text columns described in `reports/data_collection_report.md`.

## Run the pipeline

```bash
python 03_feature_engineering.py
python 04_recommendation_engine.py
python 05_evaluation.py
streamlit run 06_streamlit_app.py
```

The feature pipeline creates the aligned metadata CSV, fitted TF-IDF vectorizer, and sparse matrix. Do not replace only one of those artifacts: regenerate them together after changing or reordering the catalog. The recommender uses talk IDs to connect curated related-talk edges when that field exists.

## Evaluation and limitations

There are no ground-truth user relevance labels in the supplied data. Shared-tag precision/recall are exploratory proxies, and tags are also part of the recommendation text, so those values are not independent evidence of user satisfaction. TED-curated links are editorial relations, not interaction logs. A proper collaborative-filtering evaluation requires real user-item events and a time-aware train/test split. Do not report proxy scores as user satisfaction or production performance.

## Project structure

- `notebooks/`: data collection, EDA/preprocessing, and feature engineering workflow.
- `recommender.py`: shared TF-IDF configuration, `TEDTalkRecommender` engine, sparse keyword extraction, and watchlist centroid recommender.
- `03_feature_engineering.py`: builds TF-IDF artifacts used by the app.
- `04_recommendation_engine.py`: CLI interface and re-export of `TEDTalkRecommender`.
- `05_evaluation.py`: reproducible shared-tag proxy evaluation and non-leaky curated-link retrieval benchmark.
- `06_streamlit_app.py`: TEDFLIX web app with thumbnails, synced topic filters, hybrid/content toggle, watchlist profile, and catalog explorer.
- `reports/`: data quality, preprocessing, feature, and evaluation outputs.

The watchlist lives in Streamlit session state and is cleared when that session ends. For deployment, provide the source/processed dataset and the matching model artifacts, then run `streamlit run 06_streamlit_app.py`.
