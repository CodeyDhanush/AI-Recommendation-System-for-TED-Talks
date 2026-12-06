# Personalized TED Talks Recommendation System Using Machine Learning

**Infosys Springboard Internship Project**  
**Live Deployment:** https://ai-recommendation-system-for-ted-talks-g4pao9hbrfxpo3r9pryvi2.streamlit.app/

A machine learning web application and reproducible NLP pipeline that recommends TED talks using **TF-IDF feature vectors** (`4,609 x 10,000`), **Cosine Similarity**, optional **TED editorial `related_talks` link boosting**, and **SQLite-backed user taste profiles** inside a responsive desktop and mobile Streamlit cinema UI.

---

## Key Features

1. **Content-Based & Curated Hybrid Recommendation Engine ([recommender.py](recommender.py))**
   - **TF-IDF Sparse Vector Model:** 10,000 unigram/bigram features (`ngram_range=(1, 2)`, English stopwords, `sublinear_tf=True`, `float32`).
   - **Watch & Up Next Ranking:** Computes cosine similarity with seed self-exclusion (`-1.0`), optional curated TED link boost (`+0.12`), and optional same-speaker filtering.
   - **Personalized Taste Centroid:** Automatically builds `"Recommended for You"` (Home) and `"Recommended for Your Watch Later"` feeds from a user's saved and watched talks (`0.65 * 0.12` curated boost).
   - **Explainable Keywords:** Extracts top clean shared TF-IDF terms directly from sparse vector products (`extract_shared_keywords`, `extract_profile_keywords`).
   - **Hybrid Search:** Combines TF-IDF query cosine similarity with title, speaker, tag, and event lexical boosts plus `difflib` fuzzy title fallback.

2. **Authentication & Account Persistence ([auth.py](auth.py))**
   - **Local Email / Username Accounts:** Validated sign-up and login using salted **PBKDF2-HMAC-SHA256** (`100,000` iterations, constant-time digest check).
   - **Google OAuth 2.0 (PKCE `S256`):** Optional `"Continue with Google"` flow using one-time `oauth_states` and token/userinfo exchange.
   - **SQLite Persistence (`data/users.db` in WAL mode):** Stores `users`, `user_saved_talks`, `user_history`, and `7`-day URL session tokens (`?sid=...`).

3. **Responsive YouTube-Style Cinema UI ([06_streamlit_app.py](06_streamlit_app.py))**
   - Dark cinema theme (`#080808` background, `#E50914` TED crimson accents).
   - **7 Authenticated Views:** Home Feed, Trending, Watch & Up Next, Watch Later (with CSV export), Full Catalog (`Library`), Hybrid Search Results, and Account Profile.
   - **Desktop (`>767px`) & Mobile (`<=767px`):** Single-row fixed topbar with inline clear (`✕`), Back/Forward navigation stack (`_purge_search_from_nav_stack`), swipeable category bar, full-screen mobile search view, and `48vw` mobile sidebar drawer.

---

## Tech Stack

- **Language:** Python `3.10+` (verified on Python `3.12.3`)
- **Web Framework:** Streamlit (`1.68.0`)
- **ML & NLP:** `scikit-learn` (`1.7.2`), `scipy` (`1.17.1`), `joblib` (`1.6.0`)
- **Data Processing:** `pandas` (`2.3.3`), `numpy` (`1.26.4`)
- **Auth & Persistence:** `sqlite3` (stdlib WAL mode), `requests` (`2.34.2`)
- **Testing:** `pytest` (`9.2.0`), `streamlit.testing.v1.AppTest`, Chrome DevTools Protocol (`websockets`)

---

## Project Structure

```text
ted_talks_recommandation_system/
├── 03_feature_engineering.py       # Builds TF-IDF artifacts & slim cloud .csv.gz catalog
├── 04_recommendation_engine.py     # Interactive CLI recommender interface
├── 05_evaluation.py                # Offline Precision/Recall/HR/NDCG/MAP evaluator
├── 06_streamlit_app.py             # Main Streamlit web application
├── auth.py                         # SQLite auth, PBKDF2 hashing, Google OAuth2 PKCE
├── recommender.py                  # Core TEDTalkRecommender class & text helpers
├── requirements.txt                # Production pip dependencies
├── pytest.ini                      # Pytest config targeting testing/pytest/
├── DEPLOYMENT.md                   # Cloud & Docker deployment guide
├── data/                           # Datasets (ted_talks_app.csv.gz tracked; raw/DB gitignored)
├── models/                         # Serialized tfidf_vectorizer.joblib & tfidf_matrix.npz
├── notebooks/                      # Module 1, Module 2 (EDA/Cleaning), Module 3 notebooks
├── reports/                        # Pipeline reports, evaluation CSV, & PNG figures
├── testing/
│   └── pytest/                     # Unit, AppTest, live E2E tests & pytest report
└── docs/                           # Full technical, architecture, testing, & viva documentation
    ├── TECHNICAL_DOCUMENTATION.md
    ├── TESTING_DOCUMENTATION.md
    ├── TEST_CASES.csv
    ├── PROJECT_ARCHITECTURE.md
    ├── requirements_documentation.md
    ├── VIVA_PREPARATION.md
    └── TESTING_CHECKLIST.md
```

---

## Installation Instructions

```powershell
# 1. Clone and enter project directory
git clone https://github.com/CodeyDhanush/AI-Recommendation-System-for-TED-Talks.git
cd AI-Recommendation-System-for-TED-Talks

# 2. Create and activate virtual environment (Windows PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Install runtime dependencies
pip install -r requirements.txt
```

*(Optional Google OAuth2 local setup: copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` and configure `[google_oauth]` credentials.)*

---

## Execution Instructions

```powershell
# Optional: Rebuild TF-IDF artifacts from processed dataset
python 03_feature_engineering.py

# Run interactive CLI recommender
python 04_recommendation_engine.py

# Run offline ranking evaluation (outputs reports/recommendation_evaluation_report.md)
python 05_evaluation.py

# Launch Streamlit web application (default: http://localhost:8501)
streamlit run 06_streamlit_app.py
```

---

## Testing Instructions

```powershell
# Install pytest (development only)
pip install pytest

# Run complete suite (unit + AppTest integration + live Streamlit Cloud E2E)
python -m pytest -v --durations=10

# Run offline tests only (skip live URL Chrome/HTTP checks)
$env:SKIP_LIVE_TESTS = "1"; python -m pytest -v
```

For detailed test matrices and execution results, see [docs/TESTING_DOCUMENTATION.md](docs/TESTING_DOCUMENTATION.md) and [testing/pytest/pytest_deployment_report.md](testing/pytest/pytest_deployment_report.md).

---

## Screenshots

Manual UI screenshots for the final submission should be captured as specified in [docs/TECHNICAL_DOCUMENTATION.md (Chapter 9.3)](docs/TECHNICAL_DOCUMENTATION.md#93-application-screenshots-required-for-viva--project-report-submission):
- Authentication Portal (Sign In / Create Account / Google OAuth2)
- Desktop Home Feed & Recommended for You Row
- Watch & Automatic Up Next Split View
- Watch Later Playlist & Centroid Recommendations
- Mobile Responsive Topbar, Full-Screen Search & `48vw` Sidebar Drawer

*(Pipeline analysis and TF-IDF charts are generated under `reports/figures/`.)*

---

## Limitations

- Uses lexical TF-IDF matching rather than dense neural sentence embeddings (does not capture pure synonyms without keyword overlap).
- Lacks cross-user collaborative filtering (ratings matrix not present in TED dataset).
- `518` of `4,609` talks (`11.24%`) have blank transcripts and rely on titles, descriptions, and tags.
- Free-tier Streamlit Community Cloud storage is ephemeral, resetting locally created `data/users.db` records upon container restarts.

---

## Future Enhancements *(Proposed, Not Implemented)*

- Semantic transformer embeddings (`all-MiniLM-L6-v2`) with vector search paired alongside TF-IDF.
- Managed PostgreSQL database (Supabase/Neon) for durable multi-session cloud persistence.
- Explicit user feedback capture (`thumbs up/down`, skip signals) and hybrid collaborative filtering.
- Scheduled ingestion pipeline for newer TED talks beyond the static dataset snapshot.

---

## Project Documentation (`docs/`)

- [Complete Technical Documentation (13 Chapters)](docs/TECHNICAL_DOCUMENTATION.md)
- [System Architecture & Mermaid Diagrams](docs/PROJECT_ARCHITECTURE.md)
- [Requirements & Environment Setup](docs/requirements_documentation.md)
- [Testing & Validation Documentation](docs/TESTING_DOCUMENTATION.md)
- [Structured Test Cases CSV](docs/TEST_CASES.csv)
- [Testing Stage Checklist](docs/TESTING_CHECKLIST.md)
- [Viva & Interview Q&A (45 Questions)](docs/VIVA_PREPARATION.md)
