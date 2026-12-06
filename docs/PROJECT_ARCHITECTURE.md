# Project Architecture Documentation

**Project:** Personalized TED Talks Recommendation System Using Machine Learning  
**Program:** Infosys Springboard Internship Program  

---

## 1. Architectural Overview

The application is structured as a modular two-stage architecture separating **offline data preparation & TF-IDF artifact generation** from the **online interactive Streamlit web platform**:

1. **Offline Data & ML Pipeline (`notebooks/` and `03_feature_engineering.py`, `05_evaluation.py`)**:
   - Ingests `data/TED_Talk.csv` (`4,609` records, `52` columns), cleans selected text fields, deduplicates by `talk__id`, and constructs `combined_text` (`data/ted_talks_processed.csv`).
   - Fits a scikit-learn `TfidfVectorizer` (10,000 unigram/bigram features, English stop words, `sublinear_tf=True`, `min_df=2`, `max_df=0.95`, `dtype=np.float32`) and serializes `models/tfidf_vectorizer.joblib`, `models/tfidf_matrix.npz`, `data/ted_talks_features.csv`, and the compressed cloud catalog `data/ted_talks_app.csv.gz` (`19,759,720` bytes, `16` UI columns).
   - Evaluates offline ranking quality via `05_evaluation.py` against shared-tag proxies and pure-content curated-link retrieval (`related_talks`).
2. **Online Recommendation, Authentication & Web Serving Layer (`recommender.py`, `auth.py`, `06_streamlit_app.py`, `04_recommendation_engine.py`)**:
   - `TEDTalkRecommender` loads the aligned catalog and precomputed sparse CSR TF-IDF matrix (with optional fallback fitting when `allow_fallback_fit=True`).
   - `auth.py` manages local SQLite persistence (`data/users.db` in WAL mode) for salted PBKDF2-HMAC-SHA256 user accounts, Google OAuth 2.0 PKCE (`S256`) login, session tokens (`7`-day TTL), Watch Later playlists, and watch history.
   - `06_streamlit_app.py` orchestrates caching (`@st.cache_resource`, `@st.cache_data`), authentication gating, navigation history stack (`nav_stack`), hybrid search, personalized watchlist centroid recommendations, responsive desktop/mobile CSS, and multi-view rendering.

---

## 2. System Architecture Diagram

```mermaid
flowchart TD
    subgraph Offline["Offline Data & ML Pipeline"]
        RAW["data/TED_Talk.csv\n(4,609 x 52)"] --> M1["Module 1: Collection\n(Module_1_Data_collection.ipynb)"]
        M1 --> M2["Module 2: Cleaning & EDA\n(Module_2_EDA.ipynb)"]
        M2 --> PROC["data/ted_talks_processed.csv\n(4,609 x 54)"]
        PROC --> M3["Module 3: Feature Engineering\n(03_feature_engineering.py)"]
        M3 --> VEC["models/tfidf_vectorizer.joblib"]
        M3 --> MAT["models/tfidf_matrix.npz\n(4,609 x 10,000 CSR float32)"]
        M3 --> FEAT["data/ted_talks_features.csv"]
        M3 --> GZ["data/ted_talks_app.csv.gz\n(4,609 x 16 slim cloud dataset)"]
        MAT --> M5["Module 5: Offline Evaluation\n(05_evaluation.py)"]
        M5 --> REP["reports/recommendation_evaluation_report.md"]
    end

    subgraph Online["Online Serving Layer"]
        VEC --> REC["recommender.py\nTEDTalkRecommender"]
        MAT --> REC
        GZ --> REC
        REC --> CLI["04_recommendation_engine.py\n(CLI Interface)"]
        REC --> APP["06_streamlit_app.py\n(Streamlit Web UI)"]
        AUTH["auth.py\n(PBKDF2 Auth, OAuth2 PKCE, History)"] <--> DB[("data/users.db\nSQLite WAL")]
        APP <--> AUTH
        APP <-->|"OAuth 2.0 Authorization + Token"| GOOGLE["Google Identity Services"]
        USER["Desktop / Mobile Browser"] <-->|"HTTPS / WebSocket"| APP
    end
```

---

## 3. Data Flow Diagram

```mermaid
flowchart LR
    A["TED_Talk.csv\n(52 columns)"] -->|"Strip column names,\nnormalize whitespace"| B["Cleaned Text Fields\n(14 text columns)"]
    B -->|"Filter blank titles &\ndedup talk__id"| C["combined_text =\ntalk__name + talk__description +\ntalks__tags + transcript"]
    C -->|"TfidfVectorizer fit_transform"| D["Sparse CSR Matrix\n4,609 x 10,000 (1,798,377 nnz)"]
    A -->|"Parse related_talks JSON/list"| E["Curated Graph\nself.related: index -> set of indices"]

    Q["User Input:\nTalk Seed / Search Query /\nWatchlist + History"] --> F{"Mode"}
    F -->|"Seed Talk (Watch Page)"| G["cosine_similarity(matrix[idx], matrix)\n+ optional +0.12 curated boost"]
    F -->|"Profile Seeds (Home / Watch Later)"| H["Mean TF-IDF Centroid Vector\ncosine_similarity(centroid, matrix)\n+ optional +0.078 curated boost"]
    F -->|"Keyword Search"| I["cosine_similarity(vec(q), matrix)\n+ lexical title/speaker/tag/event boosts\n+ difflib fuzzy fallback"]
    G --> J["Sorted Top-N Recommendations\n+ Shared Keyword Extraction"]
    H --> J
    I --> K["Ranked Search Results\n+ Sidebar Filters Applied"]
```

---

## 4. Recommendation Pipeline Diagram

```mermaid
flowchart TD
    S["Input: Seed Talk Index i"] --> C["Compute Cosine Similarity\ncontent_scores = cosine_similarity(matrix[i], matrix)"]
    C --> EXC["Mask Seed Talk\ncontent_scores[i] = -1.0"]
    EXC --> HYB{"hybrid == True?"}
    HYB -->|"Yes"| BOOST["Add HYBRID_RELATED_BOOST (0.12)\nto curated neighbors j in related[i]\nclamped to [0.0, 1.0]"]
    HYB -->|"No"| SORT["Sort Descending via np.argsort(scores)[::-1]"]
    BOOST --> SORT
    SORT --> SPK{"exclude_same_speaker?"}
    SPK -->|"Yes"| FILTER["Skip candidates with identical speaker__name\nand non-positive scores"]
    SPK -->|"No"| TAKE["Collect top_n positive candidates"]
    FILTER --> TAKE
    TAKE --> KW{"include_keywords?"}
    KW -->|"Yes"| SHARED["Sparse Elementwise Product\nmatrix[i].multiply(matrix[cand])\nFilter via _is_clean_keyword()"]
    KW -->|"No"| OUT["Return DataFrame:\nrank, catalog_index, content_score,\nsimilarity_score, similarity_percentage, is_curated_related"]
    SHARED --> OUT
```

---

## 5. Application Execution Workflow Diagram

```mermaid
flowchart TD
    START["User Opens App\n(streamlit run 06_streamlit_app.py)"] --> LOAD["inject_pro_theme_css()\nload_engine() [@st.cache_resource]"]
    LOAD --> INIT["init_state()\nInit DB & handle OAuth2 callback / sid token / query params"]
    INIT --> GATE{"is_authenticated?"}
    GATE -->|"No"| AUTHUI["render_auth_page()\nSign In | Create Account | Continue with Google"]
    AUTHUI -->|"Login / Signup / OAuth Success"| LOGIN["login_user()\nCreate 7-day SQLite session + sync saved_talks & history"]
    LOGIN --> RERUN["st.rerun()"]
    RERUN --> GATE

    GATE -->|"Yes"| SIDE["Render Sidebar\nProfile, Sign Out, Browse Nav, Feed Filters"]
    SIDE --> MOBCHK{"mobile_search_open?"}
    MOBCHK -->|"Yes"| MOBUI["render_mobile_search_screen()\nSearch input, Clear, Recent/Suggested searches"]
    MOBCHK -->|"No"| TOPBAR["Render Fixed Topbar\nBrand, Search, Clear X, Search Btn, Mobile Search Btn, Back, Forward"]
    TOPBAR --> FILT["Apply Duration, Min Views, Year Range & Category Mask"]
    FILT --> ROUTE{"active_page"}
    ROUTE -->|"Home"| HOME["Category Chips, Auto 'Recommended for You' Grid,\nPaginated Catalog Grid"]
    ROUTE -->|"Trending"| TREND["Top 20 Filtered Talks Ranked by Views/Sort"]
    ROUTE -->|"Watch"| WATCH["Talk Stage, Save/Watch Later, Transcript,\nRight Rail 'Up Next' (top_n=8)"]
    ROUTE -->|"Watch Later"| WL["Saved Queue, Tag Summary, CSV Export,\nWatchlist Centroid Recommendations (top_n=6)"]
    ROUTE -->|"Library"| LIB["Interactive DataFrame Catalog with Column Config"]
    ROUTE -->|"Search"| SRCH["Hybrid TF-IDF + Lexical Results Ranked & Filtered"]
    ROUTE -->|"Account"| ACC["User Profile, Saved Count, Watched Count, Sign Out"]
```

---

## 6. Component Responsibilities

| Component | File | Core Responsibilities |
| --- | --- | --- |
| Recommender Engine | [recommender.py](file:///c:/Users/user/Documents/Infosys_Springboard_AI_Intern/ted_talks_recommandation_system/recommender.py) | Loads CSV / `.csv.gz` catalog and sparse TF-IDF artifacts; parses `talks__tags` and `related_talks`; implements `recommend_by_index`, `recommend_for_watchlist`, `search_talks`, `search_titles`, `extract_shared_keywords`, `extract_profile_keywords`. |
| Authentication & DB | [auth.py](file:///c:/Users/user/Documents/Infosys_Springboard_AI_Intern/ted_talks_recommandation_system/auth.py) | Manages SQLite tables (`users`, `user_saved_talks`, `user_history`, `user_sessions`, `oauth_states`); enforces input validation; PBKDF2-HMAC-SHA256 (`100,000` iterations); Google OAuth 2.0 PKCE (`S256`). |
| Web Application | [06_streamlit_app.py](file:///c:/Users/user/Documents/Infosys_Springboard_AI_Intern/ted_talks_recommandation_system/06_streamlit_app.py) | Provides responsive CSS (`>767px` desktop and `<=767px` mobile), top navigation bar with history stack (`nav_stack`, max 50 steps), Auth gateway, sidebar filters, and 7 authenticated views. |
| Feature Builder | [03_feature_engineering.py](file:///c:/Users/user/Documents/Infosys_Springboard_AI_Intern/ted_talks_recommandation_system/03_feature_engineering.py) | Generates reproducible `tfidf_vectorizer.joblib`, `tfidf_matrix.npz`, `ted_talks_features.csv`, slim `ted_talks_app.csv.gz`, and `feature_engineering_report.{md,txt}`. |
| CLI Recommender | [04_recommendation_engine.py](file:///c:/Users/user/Documents/Infosys_Springboard_AI_Intern/ted_talks_recommandation_system/04_recommendation_engine.py) | Interactive command-line interface accepting a TED Talk title and printing the top-5 recommendations. |
| Offline Evaluator | [05_evaluation.py](file:///c:/Users/user/Documents/Infosys_Springboard_AI_Intern/ted_talks_recommandation_system/05_evaluation.py) | Computes Precision@K, Recall@K, Hit Rate@K, NDCG@K, and MAP@K (`K=5, 10`, `100`-talk random sample) for shared-tag proxy and curated-link retrieval. |
| Automated Tests | `testing/pytest/` | Unit tests (`test_core.py`), local `AppTest` & dataset alignment checks (`test_app_integration.py`), and live Streamlit Cloud Chrome/HTTP E2E tests (`test_deployed_app.py`). |
