# Personalized TED Talks AI Recommendation Platform (Live MVP)

A modern, production-ready Streamlit application and reproducible data science pipeline for discovering TED talks using TF-IDF content similarity, TED-curated related-talk link boosting, a YouTube-style cinema interface, and **database-backed user authentication** with persistent watchlists and watch history.

---

## Key Features

1. **User Authentication & Account Management (`auth.py`)**:
   - **User Sign In**: Authenticate via username or email with PBKDF2-HMAC-SHA256 salted password hashing.
   - **Account Creation**: Full sign-up validation (unique username, email format, minimum password length).
   - **Instant Demo Access**: 1-click **"⚡ Sign In with Demo Account"** (`demo_user` / `password123`) for evaluators and recruiters.
   - **Guest Explorer Mode**: Unauthenticated visitors can freely browse, search, and watch talks. Guest playlists automatically merge upon signing in.
   - **Persistent Watch Later**: Saved talks are stored permanently in an embedded SQLite database (`data/users.db`) across browser reloads and devices.
   - **User Profile & Stats**: Track total saved talks, watched history, and membership details from the **"My Profile & Stats"** page.

2. **Personalized Discovery & Recommendation Engine (`recommender.py`)**:
   - **TF-IDF Vector Space Model**: 10,000 unigram/bigram features with sublinear term-frequency scaling.
   - **Curated Hybrid Signal**: Combines cosine content similarity with TED's editorial `related_talks` connections.
   - **Session & Account Taste Profile**: Automatically derives personalized recommendations on the Home feed using a centroid of the user's saved and watched talks.
   - **Shared Theme Keywords**: Extracts salient common terms directly from sparse TF-IDF vectors to explain why talks are recommended.

3. **YouTube Cinema Interface (`06_streamlit_app.py`)**:
   - Dark cinema styling (Deep Charcoal `#080808`, TED Crimson `#E50914`, Pure White `#FFFFFF`).
   - Dedicated views: Home Feed, Trending Talks, Watch & Up Next split view, Watch Later playlist, Full Catalog table, Search Results, and My Profile.
   - Topic chips, duration filters, view count thresholds, year ranges, and live keyword search.

---

## Setup & Quick Start

Use Python 3.10 or newer. From the project root:

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
# On Windows:
.venv\Scripts\activate
# On macOS/Linux:
source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Build model artifacts (if not already generated)
python 03_feature_engineering.py

# 4. Launch the application
streamlit run 06_streamlit_app.py
```

Open the printed address (default: `http://localhost:8501`) in your web browser.

---

## Credentials for Testing

- **Demo Username**: `demo_user`
- **Demo Password**: `password123`
- Or click **"Sign In with Demo Account"** directly on the login portal.

---

## Public Deployment

See [DEPLOYMENT.md](DEPLOYMENT.md) for step-by-step instructions for deploying to:
- **Streamlit Community Cloud** (free 1-click GitHub deployment)
- **Hugging Face Spaces**
- **Docker / Render / Railway VPS**

---

## Project Structure

- `06_streamlit_app.py`: Full YouTube-style web application with user login, account registration, navigation, and recommendations.
- `auth.py`: Embedded SQLite user management, salted PBKDF2 password hashing, and user watchlist/history persistence.
- `recommender.py`: Core `TEDTalkRecommender` engine, TF-IDF vectorization, sparse keyword extraction, and watchlist centroid modeling.
- `03_feature_engineering.py`: Reproducible script building TF-IDF artifacts (`tfidf_matrix.npz`, `tfidf_vectorizer.joblib`).
- `04_recommendation_engine.py`: CLI testing interface.
- `05_evaluation.py`: Reproducible evaluation benchmarks and reports.
- `DEPLOYMENT.md`: Step-by-step public cloud hosting and deployment guide.
- `reports/`: Data collection, EDA, feature engineering, and evaluation reports.
- `models/`: Fitted vectorizer and sparse matrix artifacts.
- `data/`: Processed TED talk catalog and SQLite user database (`users.db`).
