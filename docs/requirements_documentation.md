# System and Software Requirements Documentation

**Project:** Personalized TED Talks Recommendation System Using Machine Learning  
**Program:** Infosys Springboard Internship Program  

---

## 1. Hardware Requirements

### 1.1 Development & Verification Environment (Detected)
The project was executed, built, and tested on the following host environment:
- **Processor:** AMD64 Family 25 Model 80 Stepping 0, AuthenticAMD (`12` logical CPU cores)
- **Operating System Architecture:** 64-bit (`win32` / Windows 11)
- **Dataset & Model Footprint on Disk:**
  - `data/TED_Talk.csv`: `102,440,207` bytes (~97.7 MiB) — local training/EDA input (gitignored)
  - `data/ted_talks_processed.csv`: `145,616,804` bytes (~138.9 MiB) — local preprocessed output (gitignored)
  - `data/ted_talks_features.csv`: `145,616,804` bytes (~138.9 MiB) — local feature output (gitignored)
  - `data/ted_talks_app.csv.gz`: `19,759,720` bytes (~18.8 MiB) — packaged production catalog
  - `models/tfidf_matrix.npz`: `9,410,322` bytes (~9.0 MiB) — sparse `float32` CSR matrix (`4,609 x 10,000`)
  - `models/tfidf_vectorizer.joblib`: `298,483` bytes (~291.5 KiB)
  - `data/users.db`: `69,632` bytes (~68 KiB) initial SQLite database

### 1.2 Minimum & Recommended Hardware Specifications

| Resource | Minimum (Inference / Web App) | Recommended (Full Pipeline + Notebooks + Testing) |
| --- | --- | --- |
| **Processor** | Dual-core 64-bit x86_64 or ARM64 CPU (>= 2.0 GHz) | Quad-core or higher modern CPU (6+ cores recommended) |
| **RAM** | 2 GB (sufficient for `ted_talks_app.csv.gz` + sparse `float32` matrix) | 8 GB or higher (for loading full 138.9 MiB CSVs, Jupyter EDA, and Chrome E2E tests) |
| **Storage** | 250 MB free disk space (slim cloud app + Python environment) | 1.5 GB free disk space (raw/processed CSVs, figures, virtual environment, browser cache) |
| **Network** | Broadband connection for Streamlit Cloud hosting, Google OAuth2, and remote TED image/talk URLs | Stable HTTPS access for automated live deployment tests (`test_deployed_app.py`) |
| **Display** | Desktop (`>= 1024px`) or Mobile (`>= 360px`) viewport | `1280x800+` desktop or `390x844` mobile browser |

---

## 2. Software Requirements

### 2.1 Platform & Runtime
- **Supported Operating Systems:** Windows 10/11 (verified on `Windows-11-10.0.26300-SP0`), Linux (used by Streamlit Community Cloud containers), and macOS
- **Python Version:** Python `3.10+` documented in `README.md` / `DEPLOYMENT.md`; verified runtime on **Python `3.12.3`**
- **Database Engine:** SQLite 3 (bundled in Python standard library `sqlite3`, configured in WAL mode)
- **Web Browser Requirements:** Modern evergreen browser supporting CSS Flexbox, Grid, `:has()` selector, `100dvh`, and JavaScript (Google Chrome, Microsoft Edge, Mozilla Firefox, Safari, or Chrome on Android; verified headless testing via Google Chrome)

### 2.2 Production Dependencies (`requirements.txt`)
All application runtime packages are pure-pip wheels without external system binary requirements:

| Package | Version Constraint (`requirements.txt`) | Detected Version | Role in Project |
| --- | --- | --- | --- |
| `pandas` | `>=2.0,<3.0` | `2.3.3` | Loading CSV/`.csv.gz` catalogs, data cleaning, metadata filtering, DataFrame views, CSV playlist export |
| `numpy` | `>=1.24,<2.0` | `1.26.4` | Fast vector/mask array indexing, cosine similarity score arrays, evaluation math |
| `scikit-learn` | `>=1.5,<1.8` | `1.7.2` | `TfidfVectorizer` feature extraction and `cosine_similarity` computation |
| `scipy` | `>=1.11,<2.0` | `1.17.1` | Sparse CSR matrix serialization (`scipy.sparse.load_npz`, `save_npz`) and sparse dot products |
| `joblib` | `>=1.3,<2.0` | `1.6.0` | Persistence of fitted `TfidfVectorizer` (`models/tfidf_vectorizer.joblib`) |
| `requests` | `>=2.31,<3.0` | `2.34.2` | Server-side HTTP POST/GET calls for Google OAuth 2.0 token & userinfo exchange (`auth.py`) |
| `streamlit` | `>=1.50,<2.0` | `1.68.0` | Web UI framework, caching (`@st.cache_resource`, `@st.cache_data`), query params, `AppTest` testing harness |

### 2.3 Notebook & Testing Tools (Development / Verification Only)
Not included in production `requirements.txt`:

| Tool / Package | Detected / Usage | Role |
| --- | --- | --- |
| `pytest` | `9.2.0` | Automated unit, Streamlit `AppTest`, and live E2E test execution |
| `websockets` | Installed in local Python environment | Chrome DevTools Protocol (`CDP`) WebSocket client in `testing/pytest/test_deployed_app.py` |
| `matplotlib` / `jupyter` | Used in `notebooks/` | Generating PNG EDA and TF-IDF plots (`reports/figures/`) |
| Google Chrome | Local Windows installation | Headless browser runtime for desktop (`1280x800`) and mobile (`390x844`) verification |

---

## 3. Configuration & Environment Setup

### 3.1 Streamlit Theme Configuration (`.streamlit/config.toml`)
```toml
[theme]
base = "dark"
primaryColor = "#E50914"
backgroundColor = "#080808"
secondaryBackgroundColor = "#111111"
textColor = "#FFFFFF"
font = "sans serif"
```

### 3.2 Optional Google OAuth 2.0 Secrets (`.streamlit/secrets.toml`)
Local template provided in `.streamlit/secrets.toml.example` (never commit `.streamlit/secrets.toml`):
```toml
[google_oauth]
client_id = "YOUR_GOOGLE_CLIENT_ID.apps.googleusercontent.com"
client_secret = "YOUR_GOOGLE_CLIENT_SECRET"
redirect_uri = "http://localhost:8501"
```
Alternatively, `get_google_oauth_config()` in `06_streamlit_app.py` falls back to environment variables `GOOGLE_CLIENT_ID`, `GOOGLE_CLIENT_SECRET`, and `GOOGLE_REDIRECT_URI`.

### 3.3 Installation & Local Execution Commands
```powershell
# 1. Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install application dependencies
pip install -r requirements.txt

# 3. (Optional if model artifacts/app dataset need rebuilding from ted_talks_processed.csv)
python 03_feature_engineering.py

# 4. Run the Streamlit web application
streamlit run 06_streamlit_app.py
```

### 3.4 Running Automated Tests
```powershell
# Install pytest if not already installed
pip install pytest

# Run all 18 tests (unit + AppTest integration + live Streamlit Cloud E2E)
python -m pytest -v

# Run offline tests only (skip live URL Chrome/HTTP checks)
$env:SKIP_LIVE_TESTS = "1"; python -m pytest -v
```
