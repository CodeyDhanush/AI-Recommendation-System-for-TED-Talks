# Public MVP Setup and Deployment Guide

## Overview

This project is a production-ready Minimum Viable Product (MVP) of the **TEDTalks AI Recommendation Platform** built with Streamlit. It includes content-based recommendation via TF-IDF cosine similarity, TED-curated related-talk link boosting, a YouTube-style Cinema interface, and a **fully functional user authentication & account management system** with persistent watchlists and watch history powered by SQLite.

---

## 1. Requirements

- Python 3.10+
- Dependencies listed in `requirements.txt` (only standard pip packages, zero external C-dependencies):
  - `streamlit>=1.50,<2.0`
  - `pandas>=2.0,<3.0`
  - `numpy>=1.24,<2.0`
  - `scikit-learn>=1.5,<1.8`
  - `scipy>=1.11,<2.0`
  - `joblib>=1.3,<2.0`
- SQLite 3 (included in Python standard library)

---

## 2. User Authentication & Persistence Architecture

The application includes an embedded user management system implemented in `auth.py`:

- **Storage**: SQLite database at `data/users.db` (auto-created on first run with Write-Ahead Logging `WAL` mode for high concurrency).
- **Security**: Cryptographically secure salted password hashing using **PBKDF2-HMAC-SHA256** with 100,000 iterations and 16-byte random salts.
- **Database Schema**:
  - `users`: `id`, `username`, `email`, `password_hash`, `salt`, `created_at`, `last_login`
  - `user_saved_talks`: `user_id`, `talk_index`, `saved_at` (persists the user's Watch Later playlist across sessions and devices)
  - `user_history`: `user_id`, `talk_index`, `viewed_at` (tracks user viewing history)
- **Pre-seeded Demo Account**:
  - **Username**: `demo_user`
  - **Password**: `password123`
  - Evaluators and public visitors can also click the **"⚡ Sign In with Demo Account"** button on the sign-in page to instantly test without registration.
- **Guest Explorer Mode**:
  - Public visitors can click **"🌐 Continue as Guest"** to immediately explore, search, and watch talks without creating an account. Any talks saved during a guest session are automatically merged into their account when they sign in or register!

---

## 3. Local Setup & Verification

From the repository root:

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
# On Windows:
.venv\Scripts\activate
# On macOS/Linux:
source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Verify / generate model artifacts (if not already built)
python 03_feature_engineering.py

# 4. Launch the application
streamlit run 06_streamlit_app.py
```

Open the printed address (default: `http://localhost:8501`) in your web browser.

---

## 4. Public Cloud Deployment (Minimum Viable Product)

### Option A: Streamlit Community Cloud (Recommended & Free)

1. Verify the slim cloud dataset (`data/ted_talks_app.csv.gz`, ~19.8 MB) and pre-built model artifacts (`models/tfidf_vectorizer.joblib`, `models/tfidf_matrix.npz`) exist so the repo stays well under GitHub's 100 MB file limit (the 145 MB raw/full CSVs remain gitignored locally).
2. Push your repository to GitHub:
   ```bash
   git add .
   git commit -m "Prepare TEDTalks Streamlit app for cloud deployment"
   git push origin student/CodeyDhanush
   ```
3. Navigate to [share.streamlit.io](https://share.streamlit.io/) and log in with GitHub.
4. Click **"Create app"** (or **"New app"**), select your repository (`springboardmentor620-ai/personalized-ted-talks-recommender`), branch (`student/CodeyDhanush` or `main`), and set the main file path to:
   ```
   06_streamlit_app.py
   ```
5. *(Optional — only if enabling Google Sign-In)* Open **Advanced settings → Secrets** in Streamlit Cloud and paste your `[google_oauth]` credentials using your live app URL as `redirect_uri`:
   ```toml
   [google_oauth]
   client_id = "YOUR_GOOGLE_CLIENT_ID.apps.googleusercontent.com"
   client_secret = "YOUR_GOOGLE_CLIENT_SECRET"
   redirect_uri = "https://your-app-name.streamlit.app"
   ```
   Also add that exact `https://your-app-name.streamlit.app` URL to **Authorized redirect URIs** in your Google Cloud Console OAuth 2.0 Client. (Without secrets configured, Email/Password sign-up, Demo Account, and Guest Mode all still work out of the box.)
6. Click **"Deploy!"**.
7. Your app will be live with a public URL (e.g., `https://tedtalks-ai.streamlit.app`).

### Option B: Hugging Face Spaces (Streamlit SDK)

1. Create a new Space on [Hugging Face](https://huggingface.co/spaces) and choose the **Streamlit** SDK.
2. Push repository files (`06_streamlit_app.py`, `auth.py`, `recommender.py`, `requirements.txt`, `models/`, `data/ted_talks_processed.csv`, `assets/`).
3. Set the app file to `06_streamlit_app.py`.

### Option C: Docker / VPS / Render / Railway

Create a minimal `Dockerfile`:
```dockerfile
FROM python:3.11-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8501
CMD ["streamlit", "run", "06_streamlit_app.py", "--server.address=0.0.0.0", "--server.port=8501"]
```

Run with:
```bash
docker build -t tedtalks-recommender .
docker run -p 8501:8501 tedtalks-recommender
```

---

## 5. Deployment Verification Checklist

- [x] Login page (`🔑 Sign In`) validates credentials with clear feedback.
- [x] Account creation page (`✨ Create Account`) checks username availability, email format, and password length.
- [x] Demo access (`⚡ Sign In with Demo Account`) allows instant 1-click evaluation.
- [x] Guest mode (`🌐 Continue as Guest`) enables seamless catalog browsing without forced sign-up.
- [x] Watch Later playlist is permanently saved to SQLite for authenticated users.
- [x] Viewing history tracks watched talks and updates user profile statistics.
- [x] User taste centroid automatically personalizes the Home feed for active users.
- [x] Fast TF-IDF similarity search and hybrid curated-talk boosting.
- [x] Database file `data/users.db` is ignored in `.gitignore` to protect user credentials.
