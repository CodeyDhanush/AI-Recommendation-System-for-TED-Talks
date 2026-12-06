# Personalized TED Talks Recommendation System Using Machine Learning

**Complete Technical Documentation (Infosys Springboard Internship Program)**  
**Application Entrypoint:** `06_streamlit_app.py`  
**Live Deployment:** `https://ai-recommendation-system-for-ted-talks-g4pao9hbrfxpo3r9pryvi2.streamlit.app/`

---

## Chapter 1: Introduction

### 1.1 Project Overview
The **Personalized TED Talks Recommendation System** is an end-to-end machine learning web application ("TEDTalks AI" / "TEDTube") built in Python and Streamlit. It analyzes textual talk metadata and full transcripts across **4,609 TED talks** using **TF-IDF vectorization** (`10,000` unigram/bigram features) and **Cosine Similarity**, optionally boosted by TED's editorial **`related_talks`** graph, to deliver real-time talk recommendations, hybrid keyword search, and watchlist-centroid personalization behind a responsive black-and-red cinema interface with database-backed user accounts.

### 1.2 Background of TED Talks
TED (Technology, Entertainment, Design) publishes thousands of recorded talks spanning science, artificial intelligence, education, healthcare, business, design, culture, and social policy. As the catalog grows into thousands of multi-minute talks and transcripts, simple chronological or view-count browsing cannot surface topically nuanced connections between talks delivered across different conferences (`TED2006`, `TEDGlobal`, `TEDx`, etc.).

### 1.3 Problem Statement
Users exploring a large catalog of **4,609 talks** face information overload when relying solely on manual keyword scrolling or popularity sorting. Specifically:
1. Popularity-only feeds bury niche or domain-specific talks with lower historical view counts.
2. Exact-title keyword lookup fails when users want talks covering overlapping themes, concepts, or spoken ideas without sharing identical words in the title.
3. Without persistent watchlists and viewing history, a recommender cannot dynamically adapt its Home feed to an individual user's evolving interests.

### 1.4 Motivation
Building a reproducible NLP pipeline that converts titles, descriptions, tags, and transcripts into L2-normalized TF-IDF vectors allows millisecond similarity computation (`cosine_similarity`) across all 4,609 talks without GPU infrastructure. Pairing this sparse ML retrieval engine with persistent SQLite user profiles (`data/users.db`) and responsive desktop/mobile Streamlit design creates a deployable, practical recommendation product suitable for cloud hosting.

### 1.5 Project Objectives
1. Collect, audit, clean, and preprocess the raw `TED_Talk.csv` dataset (`4,609 x 52`) into a validated NLP corpus (`data/ted_talks_processed.csv`) and compact cloud deployment catalog (`data/ted_talks_app.csv.gz`).
2. Engineer a `4,609 x 10,000` sparse TF-IDF feature representation (`models/tfidf_matrix.npz` and `models/tfidf_vectorizer.joblib`) capturing both unigrams and bigrams.
3. Implement `TEDTalkRecommender` (`recommender.py`) supporting single-talk "Up Next" recommendations, multi-talk Watch Later centroid recommendations, shared-keyword explainability, and hybrid TF-IDF + lexical search.
4. Build an authenticated, responsive YouTube-style Streamlit web interface (`06_streamlit_app.py`) backed by SQLite authentication (`auth.py`), PBKDF2 password hashing, and optional Google OAuth 2.0 PKCE sign-in.
5. Evaluate ranking quality quantitatively (`05_evaluation.py`) and verify functionality through automated `pytest` unit, `AppTest`, and live deployment E2E tests (`testing/pytest/`).

### 1.6 Scope of the Project
- **In Scope:** Content-based TF-IDF modeling, optional editorial `related_talks` link boosting, sparse keyword overlap explanations, SQLite account/watchlist/history persistence, email/password + Google OAuth2 authentication, hybrid search, multi-facet sidebar filtering, responsive desktop (`>767px`) and mobile (`<=767px`) UI, and automated testing.
- **Out of Scope (Not Implemented):** Collaborative filtering across large multi-user rating matrices, deep transformer embeddings (e.g., BERT/Sentence-BERT), native in-app HTML5 video streaming (talks link externally via "Watch on TED"), or managed cloud RDBMS replication (uses local SQLite file storage).

### 1.7 Existing System
Traditional talk portals and static catalog directories typically rely on manual editorial tags, chronological publication feeds, view-count leaderboards, or exact title substring matching. Such systems lack transcript-level semantic matching, do not compute mathematical similarity percentages or shared theme terms between talks, and do not maintain personalized centroid recommendations across a user's saved and watched talks.

### 1.8 Proposed System
The proposed system introduces a two-stage pipeline:
- **Offline NLP Pipeline:** Cleans text, creates unified `combined_text`, fits `TfidfVectorizer(ngram_range=(1, 2), max_features=10_000, sublinear_tf=True)`, and saves compact model artifacts and a `19.76 MB` gzipped app catalog.
- **Online Recommendation & Web Platform:** Computes pairwise cosine similarity (`matrix[idx] @ matrix.T`) plus optional curated boosts (`+0.12` on single-talk recommendations, `+0.078` on watchlist centroids), extracts human-readable shared keywords from sparse term products, persists watch history and Watch Later queues in SQLite (`WAL` mode), and renders responsive desktop and mobile pages in Streamlit.

### 1.9 Advantages of the Proposed System
- **Cold-Start Friendly for Items:** Every talk is represented immediately by its metadata and transcript TF-IDF vector without requiring historical user ratings.
- **Explainable Recommendations:** Surfaces shared TF-IDF keywords (filtered by `_is_clean_keyword`) alongside match percentages and "TED Curated" indicators.
- **Lightweight Cloud Deployment:** Uses a sparse `float32` matrix (`9.41 MB`) and compressed CSV (`19.76 MB`) that deploy within Streamlit Community Cloud limits with zero external C-library or GPU dependencies.
- **Responsive Experience:** Dedicated desktop navigation bar and mobile single-row header with slide-over drawer (`48vw`) and full-screen mobile search view.

---

## Chapter 2: System Requirements

### 2.1 Hardware Requirements

#### Verified Host Development Environment
- **Processor:** AMD64 Family 25 Model 80 Stepping 0, AuthenticAMD (`12` logical cores)
- **Measured Storage Artifacts:**
  - Raw dataset (`data/TED_Talk.csv`): `102,440,207` bytes (~97.7 MiB)
  - Processed & Feature CSVs (`ted_talks_processed.csv`, `ted_talks_features.csv`): `145,616,804` bytes (~138.9 MiB) each
  - Cloud compressed dataset (`data/ted_talks_app.csv.gz`): `19,759,720` bytes (~18.8 MiB)
  - Sparse TF-IDF matrix (`models/tfidf_matrix.npz`): `9,410,322` bytes (~9.0 MiB)
  - Vectorizer (`models/tfidf_vectorizer.joblib`): `298,483` bytes (~291.5 KiB)

#### Minimum vs. Recommended Hardware

| Component | Minimum Requirement | Recommended Specification |
| --- | --- | --- |
| **CPU** | Dual-core 64-bit processor (>= 2.0 GHz) | 4+ core x86_64/ARM64 processor |
| **RAM** | 2 GB (app runtime with `.csv.gz` + sparse matrix) | 8 GB+ (running Jupyter EDA/notebooks & headless Chrome tests) |
| **Disk Space** | 250 MB free space | 1.5 GB free space |
| **Display** | Desktop `>= 1024px` or Mobile `>= 360px` | `1280x800` Desktop / `390x844` Mobile |

### 2.2 Software Requirements

| Category | Requirement / Constraint | Detected / Verified Version |
| --- | --- | --- |
| **Operating System** | Windows 10/11, Linux, macOS | `Windows-11-10.0.26300-SP0` |
| **Python Runtime** | Python `3.10+` | Python `3.12.3` |
| **Web Framework** | `streamlit>=1.50,<2.0` | `streamlit 1.68.0` |
| **Machine Learning** | `scikit-learn>=1.5,<1.8` | `scikit-learn 1.7.2` |
| **Data Processing** | `pandas>=2.0,<3.0`, `numpy>=1.24,<2.0` | `pandas 2.3.3`, `numpy 1.26.4` |
| **Sparse Linear Algebra** | `scipy>=1.11,<2.0` | `scipy 1.17.1` |
| **Model Serialization** | `joblib>=1.3,<2.0` | `joblib 1.6.0` |
| **HTTP Client (OAuth2)** | `requests>=2.31,<3.0` | `requests 2.34.2` |
| **Embedded Database** | Python stdlib `sqlite3` (WAL mode) | Built into Python `3.12.3` |
| **Testing & Validation** | `pytest` (dev only), `websockets` (live CDP) | `pytest 9.2.0`, Google Chrome headless |
| **Development Environment** | VS Code / Jupyter Notebooks / MinGit | Jupyter notebooks + Python scripts |
| **Supported Browsers** | Chrome, Edge, Firefox, Safari, Android Chrome | Verified in Google Chrome headless (`1280x800`, `390x844`) |

---

## Chapter 3: System Architecture

### 3.1 Adapted End-to-End Workflow
Based on actual code inspection, the workflow implemented in this project is:

`data/TED_Talk.csv` → **Module 1 Validation & Raw Snapshot** (`Module_1_Data_collection.ipynb`) → **Module 2 Cleaning, Deduplication & Feature Combination** (`Module_2_EDA.ipynb` → `data/ted_talks_processed.csv`) → **Module 3 TF-IDF Vectorization & Artifact Export** (`03_feature_engineering.py` → `tfidf_vectorizer.joblib`, `tfidf_matrix.npz`, `ted_talks_features.csv`, `ted_talks_app.csv.gz`) → **Recommender Scoring, Curated Boost & Ranking** (`recommender.py` → `TEDTalkRecommender`) → **Streamlit UI & SQLite Auth Session Layer** (`auth.py` + `06_streamlit_app.py`) → **Recommended TED Talks & Interactive Discovery**.

### 3.2 System Architecture Diagram

```mermaid
flowchart TD
    RAW["data/TED_Talk.csv (4,609 x 52)"] --> M1["Module 1: Collection & Schema Check"]
    M1 --> M2["Module 2: Text Cleaning, Dedup & combined_text"]
    M2 --> PROC["data/ted_talks_processed.csv (4,609 x 54)"]
    PROC --> M3["Module 3: 03_feature_engineering.py"]
    M3 --> VEC["models/tfidf_vectorizer.joblib"]
    M3 --> MAT["models/tfidf_matrix.npz (4,609 x 10,000)"]
    M3 --> SLIM["data/ted_talks_app.csv.gz (4,609 x 16)"]
    MAT --> M5["Module 5: 05_evaluation.py"]
    M5 --> EV["reports/recommendation_evaluation_report.md"]

    VEC --> REC["recommender.py: TEDTalkRecommender"]
    MAT --> REC
    SLIM --> REC
    REC --> CLI["04_recommendation_engine.py (CLI)"]
    REC --> UI["06_streamlit_app.py (Streamlit Web App)"]
    AUTH["auth.py (PBKDF2 + OAuth2 PKCE + SQLite)"] <--> DB[("data/users.db")]
    UI <--> AUTH
    BROWSER["User Browser (Desktop / Mobile)"] <--> UI
```

### 3.3 Data Flow Diagram

```mermaid
flowchart LR
    CSV["Catalog DataFrame (4,609 rows)"] -->|"Metadata + Transcript"| TF["TfidfVectorizer + Sparse CSR Matrix"]
    CSV -->|"talk__id & related_talks"| GR["Curated Neighbor Graph"]
    REQ["User Action: Talk Selection / Query / History + Watchlist"] --> DEC{"Operation Type"}
    DEC -->|"Watch / Up Next"| COS1["cosine_similarity(matrix[idx], matrix) + 0.12 curated boost"]
    DEC -->|"Home / Watch Later Profile"| COS2["cosine_similarity(mean(matrix[seeds]), matrix) + 0.078 curated boost"]
    DEC -->|"Search Query"| SCH["cosine_similarity(vec(q), matrix) + Lexical Metadata Boosts"]
    TF --> COS1
    TF --> COS2
    TF --> SCH
    GR --> COS1
    GR --> COS2
    COS1 --> RES["Ranked Talks + Shared Keywords"]
    COS2 --> RES
    SCH --> RES
```

### 3.4 Recommendation Pipeline Diagram

```mermaid
flowchart TD
    IN["Seed Index idx or Query"] --> SIM["Compute Dense Similarity Array (len 4,609)"]
    SIM --> SELF["Mask Seed Talk: content_scores[idx] = -1.0"]
    SELF --> CUR{"Curated Hybrid Enabled?"}
    CUR -->|"Yes"| ADD["Add HYBRID_RELATED_BOOST (0.12) to curated neighbors, clamp to 1.0"]
    CUR -->|"No"| ORD["Sort Indices Descending"]
    ADD --> ORD
    ORD --> SPK{"exclude_same_speaker?"}
    SPK -->|"Yes"| SKIP["Skip rows with matching speaker__name and <= 0 score"]
    SPK -->|"No"| PICK["Select top_n indices"]
    SKIP --> PICK
    PICK --> KEY["Extract Top-4 Clean Shared Keywords via Sparse Elementwise Multiply"]
    KEY --> DF["Return Ranked DataFrame"]
```

### 3.5 Application Workflow Diagram

```mermaid
flowchart TD
    START["App Launch"] --> CACHE["load_engine() loads TEDTalkRecommender & initializes users.db"]
    CACHE --> STATE["init_state() handles OAuth2 callback, sid token, URL query params"]
    STATE --> CHK{"is_authenticated?"}
    CHK -->|"False"| AUTH["Render Auth Portal: Sign In / Create Account / Google OAuth2"]
    AUTH -->|"Success"| LGN["login_user() saves 7-day token & syncs watchlist/history"]
    LGN --> RERUN["st.rerun()"]
    RERUN --> CHK
    CHK -->|"True"| SHELL["Render Sidebar + Fixed Topbar (Search, Clear, Back, Forward)"]
    SHELL --> PAGE{"Active Route"}
    PAGE -->|"Home"| H["Category Chips, Auto 'Recommended for You', Paginated Grid"]
    PAGE -->|"Trending"| T["Top 20 Filtered Talks"]
    PAGE -->|"Watch"| W["Player Stage, Watch Later Toggle, Transcript, Top-8 Up Next"]
    PAGE -->|"Watch Later"| WL["Saved Playlist, CSV Export, Top-6 Watchlist Centroid Grid"]
    PAGE -->|"Library"| L["Interactive Sortable DataFrame Catalog"]
    PAGE -->|"Search"| S["Hybrid Search Results + Filters"]
    PAGE -->|"Account"| A["Profile Stats & Sign Out"]
```

---

## Chapter 4: Dataset Description

### 4.1 Dataset Source & Pipeline Artifacts
- **Primary Source File:** `data/TED_Talk.csv` (`4,609` rows, `52` columns, `102,440,207` bytes). External upstream origin URL/author citation is **Not Available in the Current Implementation** inside repository code or reports.
- **Preprocessed Output:** `data/ted_talks_processed.csv` (`4,609` rows, `54` columns, `145,616,804` bytes; adds `combined_text` and `combined_word_count`).
- **Feature Output:** `data/ted_talks_features.csv` (`4,609` rows, `54` columns, `145,616,804` bytes; written row-aligned with `models/tfidf_matrix.npz`).
- **Cloud Deployment Subset (`APP_DATA_PATH`):** `data/ted_talks_app.csv.gz` (`4,609` rows, `16` columns, `19,759,720` bytes) generated by `03_feature_engineering.py` to stay well under GitHub's 100 MB limit.

### 4.2 Cloud Catalog Schema (16 Active UI Columns in `APP_DATA_COLUMNS`)

| # | Column Name | Usage in Application & Recommender | Missing in Raw (`TED_Talk.csv`) |
| --- | --- | --- | --- |
| 1 | `talk__id` | Unique talk identifier; used to build `related_talks` index graph | 0 (0.00%) |
| 2 | `talk__name` | Talk title displayed on cards, watch stage, and search lexical boosts | 0 (0.00%) |
| 3 | `speaker__name` | Speaker display, optional same-speaker exclusion, and lexical search boost | 1 (0.02%) |
| 4 | `speaker__who_he_is` | Speaker biography/role subtitle on the Watch page | 550 (11.93%) |
| 5 | `talk__description` | Core NLP description feature and search/card summary text | 0 (0.00%) |
| 6 | `talks__tags` | Stringified tag list parsed for topic chips, category filter, and `05_evaluation.py` proxy | 0 (0.00%) |
| 7 | `event` | Conference name (e.g., `TED2006`) displayed in metadata and event search boost | 0 (0.00%) |
| 8 | `recording_date` | Parsed by `load_engine()` to extract `year_num` | 1 (0.02%) |
| 9 | `published_timestamp` | Fallback year source when `recording_date` is missing/unparseable | 0 (0.00%) |
| 10 | `url__webpage` | Canonical external TED talk link ("Watch on TED" & "Open" column) | 0 (0.00%) |
| 11 | `url__photo__talk` | Talk thumbnail image URL | 0 (0.00%) |
| 12 | `url__photo__speaker` | Speaker portrait URL for circular channel avatar | 834 (18.10%) |
| 13 | `transcript` | Full spoken talk transcript fed into `combined_text` and Watch page expander | 518 (11.24%) |
| 14 | `view_count` | Parsed as `view_count_num` for sorting ("Most viewed") and minimum view filters | 0 (0.00%) |
| 15 | `duration` | Seconds; parsed as `duration_num` for `MM:SS` badges and duration bucket filters | 0 (0.00%) |
| 16 | `related_talks` | Serialized list of curated TED recommendations parsed by `build_related_links()` | 0 (0.00%) |

*(All 52 raw columns and their exact missing counts are recorded in [data_collection_report.md](file:///c:/Users/user/Documents/Infosys_Springboard_AI_Intern/ted_talks_recommandation_system/reports/data_collection_report.md) and [missing_values_after.csv](file:///c:/Users/user/Documents/Infosys_Springboard_AI_Intern/ted_talks_recommandation_system/reports/missing_values_after.csv).)*

### 4.3 Dataset Quality Summary (`Module_1` & `Module_2` Verified)
- **Total Records Before & After Cleaning:** `4,609` rows before cleaning, `4,609` rows after cleaning (`0` blank titles removed, `0` duplicate `talk__id` rows removed, `0` empty `combined_text` rows removed).
- **Exact Duplicate Rows:** `0` in `TED_Talk.csv`.
- **Total Missing Cells:** Reduced from **`27,574`** (before processing across 52 columns) to **`18,035`** (after Module 2 cleaning across 54 columns).
- **Combined Text Length Statistics (`combined_word_count`):** Minimum `10` words, Median `1,636.0` words, Maximum `6,144` words.
- **Unrelated High-Missing Metadata Retained Intentionally:** `talk__recommendations` (`3,604` / `78.19%`), `has_talk_citation` (`2,510` / `54.46%`), `talk__more_resources` (`2,510` / `54.46%`), `talks__take_action` (`2,510` / `54.46%`), `url__audio` (`1,928` / `41.83%`), `comment_count` (`1,144` / `24.82%`).

### 4.4 Dataset Limitations
- **518 talks (`11.24%`) have blank transcripts:** These talks rely only on `talk__name`, `talk__description`, and `talks__tags` for TF-IDF representation.
- **Static Snapshot:** Catalog metadata, view counts, and publication years remain fixed as of the CSV export (`1972`–`2020`).
- **Missing Speaker Photos:** `834` talks (`18.10%`) lack `url__photo__speaker`, triggering initials avatar fallback (`speaker_avatar_html`).
- **No Native Video Stream Files Stored:** `url__webpage` opens external TED web pages; local video playback is not embedded.

---

## Chapter 5: Data Preprocessing

Preprocessing occurs in two documented stages: **offline pipeline preparation** (`notebooks/Module_2_EDA.ipynb` + `03_feature_engineering.py`) and **runtime UI normalization** (`06_streamlit_app.py` / `recommender.py`).

### 5.1 Preprocessing Steps

| Step | Purpose | Implementation & Code Reference | Verifiable Example |
| --- | --- | --- | --- |
| 1. Column Header & Whitespace Cleaning | Strip accidental whitespace in CSV headers and normalize repeated spaces/newlines in 14 text columns | `clean_text(value)` in `Module_2_EDA.ipynb` Cell 7 uses `re.sub(r"\s+", " ", str(value)).strip()` and maps `NaN` to `""`. | `NaN` → `""`; `"Title\n\n  Sub"` → `"Title Sub"` |
| 2. Missing Value Policy | Prevent `NaN` propagation in text fields without fabricating unrelated columns | Recommendation text fields (`talk__name`, `talk__description`, `talks__tags`, `transcript`) converted to `""`. Unrelated metadata nulls retained (`18,035` total remaining nulls). | `518` blank `transcript` cells become `""`, retaining those talks instead of dropping them. |
| 3. Validity Filtering & Deduplication | Ensure every talk has a valid non-empty title and unique `talk__id` | `df.loc[df["talk__name"].ne("")]` and `df.drop_duplicates(subset=["talk__id"], keep="first")` (`Module_2_EDA.ipynb` Cell 9). | Removed blank titles: `0`; Removed duplicate IDs: `0` |
| 4. Feature Combination | Build unified NLP document text per talk | `df["combined_text"] = df[["talk__name", "talk__description", "talks__tags", "transcript"]].agg(" ".join, axis=1).map(clean_text)` plus `combined_word_count`. | Index `0`: `"Do schools kill creativity? Sir Ken Robinson makes an entertaining..."` (`3,174`+ words including transcript) |
| 5. Final Text Integrity Filter | Remove any row with blank `combined_text` before fitting | `03_feature_engineering.py`: `df["combined_text"].fillna("").astype(str).str.strip()` filtered on `.ne("")`. | All `4,609` rows preserved in `ted_talks_features.csv` and `ted_talks_app.csv.gz`. |
| 6. Lowercasing & Tokenization (inside TF-IDF) | Normalize vocabulary case, strip accents, remove English stopwords, tokenize alphanumerics | `TFIDF_CONFIG` in `recommender.py`: `lowercase=True`, `strip_accents="unicode"`, `stop_words="english"`, `token_pattern=r"(?u)\b(?:[a-zA-Z][a-zA-Z0-9_]+|[a-zA-Z])\b"`. | Preserves domain acronyms such as `ai` and strips accents/stop words. |
| 7. Tag List Parsing | Convert stringified lists or delimited strings into clean Python tag lists | `parse_tags(raw_tags, limit)` in `recommender.py` tries `ast.literal_eval()` and falls back to `re.split(r"[,;\|]", raw.strip("[]"))`. | `"['AI', 'Design', 'Tech']"` (limit=2) → `['AI', 'Design']` |
| 8. Runtime Numeric & Filter Blobs | Safely cast views, durations, years, and search blobs for Streamlit UI | `load_engine()` in `06_streamlit_app.py`: `pd.to_numeric(..., errors="coerce")`, `pd.to_datetime(recording_date).fillna(published_timestamp)`, builds `category_blob`. | Missing/malformed `view_count` safely coerced to `0`. |

---

## Chapter 6: Machine Learning Recommendation Algorithm

### 6.1 Content-Based + Editorial Hybrid Strategy
The core engine (`TEDTalkRecommender` in [recommender.py](file:///c:/Users/user/Documents/Infosys_Springboard_AI_Intern/ted_talks_recommandation_system/recommender.py)) is a **content-based recommender using TF-IDF vectors and Cosine Similarity**, enhanced with an **optional editorial boost (`HYBRID_RELATED_BOOST = 0.12`)** derived from TED's curated `related_talks` edges.

### 6.2 Feature Representation (`TFIDF_CONFIG`)
Exact parameters verified in `recommender.py` (lines 49–59) and `make_tfidf_vectorizer`:
- `lowercase=True`, `strip_accents="unicode"`, `stop_words="english"`
- `ngram_range=(1, 2)` (unigrams and bigrams)
- `max_features=10_000`
- `min_df=2` (for corpus size `>= 20`; `1` on tiny test fixtures)
- `max_df=0.95`
- `sublinear_tf=True` (replaces term frequency $tf$ with $1 + \log(tf)$)
- `token_pattern=r"(?u)\b(?:[a-zA-Z][a-zA-Z0-9_]+|[a-zA-Z])\b"`
- `dtype=np.float32`

**Resulting Artifact Matrix (`models/tfidf_matrix.npz`):**
- Shape: **`4,609 x 10,000`** sparse CSR matrix (`float32`)
- Non-zero entries: **`1,798,377`**
- Density: **`3.9019%`**

### 6.3 Mathematical Formulation

#### TF-IDF Weighting with Sublinear TF
For term $t$ in document $d$ over corpus of $N = 4,609$ talks (before scikit-learn's default `norm='l2'` row normalization):

$$\text{tf}_{\text{sublinear}}(t, d) = \begin{cases} 1 + \ln(\text{tf}(t, d)) & \text{if } \text{tf}(t, d) > 0 \\ 0 & \text{otherwise} \end{cases}$$

$$\text{idf}(t) = \ln\left(\frac{1 + N}{1 + \text{df}(t)}\right) + 1$$

Each row vector $\mathbf{v}_d \in \mathbb{R}^{10000}$ is then $L_2$-normalized so $\|\mathbf{v}_d\|_2 = 1$.

#### Cosine Similarity
Between talk vector $\mathbf{A}$ and candidate talk vector $\mathbf{B}$:

$$\cos(\mathbf{A}, \mathbf{B}) = \frac{\mathbf{A} \cdot \mathbf{B}}{\|\mathbf{A}\| \times \|\mathbf{B}\|}$$

**Illustrative Example:** Suppose over a 2-term slice `("education", "creativity")`, Talk A has weights $\mathbf{A} = (0.8, 0.6)$ and Talk B has weights $\mathbf{B} = (0.6, 0.8)$:
- Dot product: $\mathbf{A} \cdot \mathbf{B} = (0.8)(0.6) + (0.6)(0.8) = 0.48 + 0.48 = 0.96$
- Norms: $\|\mathbf{A}\| = \sqrt{0.8^2 + 0.6^2} = 1.0$, $\|\mathbf{B}\| = \sqrt{0.6^2 + 0.8^2} = 1.0$
- Cosine similarity: $\cos(\mathbf{A}, \mathbf{B}) = \frac{0.96}{1.0 \times 1.0} = 0.96$ (`96.0%` content similarity).

### 6.4 Scoring, Ranking, and Self-Exclusion Logic
1. **Single-Talk Recommendation (`score_all_for_index` & `recommend_by_index`):**
   - Computes `content_scores = cosine_similarity(self.matrix[idx], self.matrix).ravel()`.
   - **Self-Exclusion:** Explicitly sets `content_scores[idx] = -1.0` so the seed talk itself cannot appear in Top-$N$ outputs (`chosen_ids` also rejects `scores[cand_idx] <= 0`).
   - **Editorial Curated Boost:** If `hybrid=True` and `j in self.related[idx]`, computes:
     $$\text{final\_score}(j) = \min\big(\max(\text{content\_score}(j), 0.0) + 0.12, 1.0\big)$$
   - **Speaker Filtering (Optional):** When `exclude_same_speaker=True`, candidates sharing the exact lowercased `speaker__name` are skipped.
   - **Output Columns:** `rank`, `catalog_index`, `content_score`, `similarity_score`, `similarity_percentage`, `is_curated_related`, and optionally `shared_keywords`.
2. **Watchlist / History Centroid Recommendation (`recommend_for_watchlist`):**
   - Computes dense mean centroid of saved/watched talk vectors:
     $$\mathbf{c} = \frac{1}{|S|} \sum_{i \in S} \mathbf{v}_i$$
   - Scores all catalog rows via `cosine_similarity(centroid, self.matrix).ravel()`.
   - Applies curated boost of `0.65 * 0.12 = 0.078` to union of curated neighbors (excluding items already in $S$).
   - Masks all seed indices $i \in S$ to `-1.0`.
3. **Hybrid Search (`search_talks`):**
   - Computes TF-IDF query cosine similarity `cosine_similarity(vectorizer.transform([query]), matrix)`.
   - Adds lexical metadata boosts: exact title (`+2.0`), partial title (`+0.85`), exact speaker (`+1.4`), partial speaker (`+0.75`), tag match (`+0.45`), event match (`+0.35`), and multi-token word-boundary coverage boost (`+0.35 * hits / len(tokens)`).
   - Filters results where `score > 0.03`, falling back to `difflib.get_close_matches` fuzzy title lookup (`0.25`) if zero matches exceed threshold.
4. **Shared Keyword Explainability (`extract_shared_keywords` / `extract_profile_keywords`):**
   - Multiplies sparse vectors (`matrix[idx_a].multiply(matrix[idx_b])`) and selects top 4 positive overlap terms passing `_is_clean_keyword()` (filters contraction fragments like `'d say'`, retains valid acronyms like `ai`, `vr`, `dna`).

---

## Chapter 7: Application Development

### 7.1 Overview & Styling (`06_streamlit_app.py`)
The Streamlit web application implements a cinema-inspired dark theme (Background `#080808`, Elevated `#121212`, TED Crimson `#E50914`, Text `#FFFFFF`), loaded with `@st.cache_resource` (`load_engine()`) and `@st.cache_data` (`cached_search_talks()`).

### 7.2 Authentication & Database Persistence (`auth.py`)
1. **Authentication Gate:** Unauthenticated visitors see `render_auth_page()` (`stSidebar` hidden) with two tabs:
   - **Sign In (`🔑 Sign In`):** Authenticates by username or email against SQLite using **PBKDF2-HMAC-SHA256** (`100,000` iterations, `16`-byte random salt, constant-time `secrets.compare_digest`).
   - **Create Account (`✨ Create Account`):** Validates username (`3–30` chars, `[a-zA-Z0-9_.-]+`), email regex, and password length (`>= 6`), then signs in and redirects to `Home`.
   - **Google OAuth 2.0 (`Continue with Google`):** Uses PKCE `S256` (`create_oauth_state`, one-time `consume_oauth_state` with `10`-minute TTL, code exchange via `GOOGLE_TOKEN_URL`, profile resolution via `GOOGLE_USERINFO_URL`) opening Google's consent screen via `target="_blank" rel="noopener noreferrer"`.
2. **SQLite Schema (`data/users.db`, WAL mode):**
   - `users`, `user_saved_talks`, `user_history`, `user_sessions` (`7`-day token persisted in `?sid=...` query parameter), and `oauth_states`.

### 7.3 Core UI Components & User Workflow
- **Fixed Single-Row Top Bar (`yt_topbar`):**
  - **Desktop (`>767px`):** Sidebar toggle, `TEDTalks` brand, search input (`search_query`), inline clear button (`✕`, `top_search_clear_btn`), search button (`🔍`, `top_search_btn`), and history Back/Forward buttons (`<`, `>`). Hidden `[data-testid="stTooltipIcon"]` clones from `help="..."` are explicitly suppressed (`display: none !important`).
  - **Mobile (`<=767px`):** `TEDTalks` brand, search trigger icon (`🔍`, `top_mob_search_btn`) placed left of Back/Forward buttons, plus full-screen mobile search mode (`render_mobile_search_screen`) with Recent/Suggested searches and input clear (`✕`, `mob_search_clear_input_btn`). Expanded sidebar drawer is constrained to `48vw` (`max-width: 50vw`) with zero horizontal overflow.
- **Clearing Search & Navigation Stack:** Clicking either `✕` button clears `search_query` and `mobile_search_input`, returns from `Search` to `Home`, and invokes `_purge_search_from_nav_stack()` so Back/Forward cannot revive cleared searches.
- **Navigation Views:**
  1. **Home Feed:** Category filter chips (`All`, `Technology`, `Science`, `AI`, `Design`, `Education`, `Business`, `Health`, `Culture`, `Society`), automatic `"Recommended for You"` top-3 strip derived from the user's recent history + watchlist, and paginated 3-column grid (`12 / 24 / 48 / 96` per page).
  2. **Trending:** Top 20 filtered talks ordered by active sort (`Most viewed` default).
  3. **Watch & Up Next:** Main stage thumbnail linking out to `"Watch on TED"`, Watch Later toggle, Next (random shuffle), hashtags/stats, collapsible transcript excerpt (`3,200` chars), and right-hand `"Up Next"` rail showing top-8 hybrid recommendations with similarity bars and shared-theme pills.
  4. **Watch Later:** Saved talk playlist hero card, top-6 taste tags, Play First Talk, **Export Playlist CSV** (`st.download_button`), Clear Watch Later, individual remove buttons, and 6-item `"Recommended for Your Watch Later"` centroid grid.
  5. **Full Catalog (`Library`):** Interactive `st.dataframe` table with `ImageColumn` preview, clickable TED `LinkColumn`, sortable headers.
  6. **Search Results:** Filtered hybrid search results ranked with relative match badges and 20-per-page pagination.
  7. **Account Profile:** Displays `@username`, email, Saved count, Watched count, Member Since date, and Sign Out.

### 7.4 Error Handling
- Missing dataset or mismatched TF-IDF matrix dimensions either trigger fallback refit (`allow_fallback_fit=True`) or show a clean `st.error(...)` + `st.stop()`.
- Invalid credentials, OAuth state replay/cancellation, missing filter matches (`No talks match your active filters.`), and blank search terms all render friendly alerts (`st.error` / `st.warning` / `st.info`) rather than tracebacks.

---

## Chapter 8: Testing and Validation

### 8.1 Testing Objectives
Verify that dataset ingestion, TF-IDF vectorization, similarity math, SQLite persistence, Google OAuth2 security guards, UI responsiveness, and cloud deployment behave accurately, remain regression-free, and handle edge cases gracefully.

### 8.2 Testing Types Implemented & Planned
- **Dataset & Schema Validation Testing**
- **Data Preprocessing & TF-IDF Vectorization Testing**
- **Recommendation Engine Algorithmic Testing**
- **Authentication & Database Persistence Testing**
- **Streamlit UI Integration Testing (`AppTest`)**
- **End-to-End Live Cloud Browser Testing (`Chrome DevTools Protocol`)**
- **Manual Acceptance & Exploratory UI Testing**

### 8.3 Test Execution Instructions
```powershell
# All automated unit, integration, and live deployment tests
python -m pytest -v --durations=10

# Offline suite only (skips live network/browser tests)
$env:SKIP_LIVE_TESTS = "1"; python -m pytest -v

# Re-run offline evaluation metrics report
python 05_evaluation.py
```

### 8.4 Comprehensive Test Case Matrix

| Test Case ID | Testing Category | Test Scenario | Preconditions | Test Steps | Test Input | Expected Result | Actual Result | Status | Remarks |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| TC-DATA-001 | Dataset | Production `.csv.gz` loading & TF-IDF shape alignment | `data/ted_talks_app.csv.gz` and `models/tfidf_matrix.npz` exist | Instantiate `TEDTalkRecommender(data_path=APP_DATA_PATH)` | `APP_DATA_PATH` | Loads 4,609 rows aligned with `(4609, 10000)` matrix | Loaded 4,609 rows matching `(4609, 10000)` (`test_production_dataset_and_tfidf_alignment`) | Pass | Automated pytest |
| TC-DATA-002 | Dataset | Gzipped catalog loading with `usecols` subset | Temp `.csv.gz` fixture created | Load `TEDTalkRecommender` with `usecols` and `allow_fallback_fit=True` | 5 required columns in `.csv.gz` | Reads subset cleanly and generates top-2 recs | Passed (`test_compressed_app_dataset_loading`) | Pass | Automated pytest |
| TC-DATA-003 | Dataset | Module 1 & 2 schema, duplicate ID, & blank title checks | `data/TED_Talk.csv` present | Run `Module_1` and `Module_2` validation assertions | `4,609 x 52` raw CSV | 0 blank titles, 0 duplicate `talk__id`, 0 empty `combined_text` | Verified in `preprocessing_report.md`: `(4609, 54)`, 0 removed | Pass | Offline pipeline report |
| TC-DATA-004 | Dataset | Missing dataset file error handling | Point `data_path` to nonexistent CSV | Instantiate `TEDTalkRecommender(data_path=missing)` | Nonexistent file path | Raises `FileNotFoundError` cleanly without silent failure | Pending Execution | Not Executed | Manual / unit edge check |
| TC-PRE-001 | Preprocessing | Tag string parsing (`parse_tags`) & keyword filter (`_is_clean_keyword`) | Import from `recommender.py` | Call `parse_tags` on list/CSV strings and `None`; test `'ai'` vs `'d say'` | `"['AI', 'Design', 'Tech']"`, `None`, `'ai'`, `'d say'` | Returns clean tag lists; accepts `'ai'`, rejects `'d say'` | Passed (`test_helpers`) | Pass | Automated pytest |
| TC-PRE-002 | Preprocessing | Vectorizer artifact build (`03_feature_engineering.py`) | `data/ted_talks_processed.csv` exists | Fit `TFIDF_CONFIG` and inspect `.npz` dimensions & density | `4,609` combined_text docs | `(4609, 10000)` CSR matrix, non-zero stats logged | Verified: `4,609 x 10,000`, `1,798,377` nnz (`3.9019%`) | Pass | `feature_engineering_report.md` |
| TC-PRE-003 | Preprocessing | Fallback TF-IDF fitting when model artifacts absent | Temp CSV without `.joblib`/`.npz` | Instantiate `TEDTalkRecommender(..., allow_fallback_fit=True)` | Synthetic 4-talk CSV | Fits fallback vectorizer & matrix matching row count | Passed (`TestRecommenderModule` setUp & tests) | Pass | Automated pytest |
| TC-REC-001 | Recommendation | Hybrid recommendations, self-exclusion, & same-speaker filter | Initialized `TEDTalkRecommender` | Call `recommend_by_index(0, top_n=3, hybrid=True, exclude_same_speaker=True)` | Talk index `0` | Seed index `0` and same-speaker index `2` excluded; curated talk `1` ranked #1 | Passed (`test_recommendations_and_search`) | Pass | Automated pytest |
| TC-REC-002 | Recommendation | Watchlist centroid recommendations exclude seed talks | Initialized `TEDTalkRecommender` | Call `recommend_for_watchlist([0], top_n=2, hybrid=True)` | `saved_indices=[0]` | Returns related items excluding index `0` | Passed (`test_recommendations_and_search`) | Pass | Automated pytest |
| TC-REC-003 | Recommendation | Hybrid TF-IDF + lexical search ranking | Initialized `TEDTalkRecommender` | Call `search_talks("ai ethics")` | `"ai ethics"` | Genuine AI talk ranks above substring false match (`said`/`waiting`) | Passed (`test_recommendations_and_search`) | Pass | Automated pytest |
| TC-REC-004 | Recommendation | Ranking evaluation metrics formula check | Import `05_evaluation` | Test perfect ranking and zero-hit ranking in `ranking_metrics` | `[1,2,3,4,5]` vs `{1,2}` at `k=5` | Exact Precision `0.4`, Recall/HR/NDCG/MAP `1.0`; zero-hit returns all `0.0` | Passed (`test_ranking_metrics_perfect_and_empty`) | Pass | Automated pytest |
| TC-REC-005 | Recommendation | Invalid out-of-bounds seed index handling | Initialized `TEDTalkRecommender` | Call `recommend_by_index(999999)` | `index=999999` | Raises `IndexError("Invalid talk index.")` | Pending Execution | Not Executed | Dedicated assertion needed |
| TC-REC-006 | Recommendation | Empty Watchlist returns empty list | Initialized `TEDTalkRecommender` | Call `recommend_for_watchlist([])` | `saved_indices=[]` | Returns `[]` without error | Pending Execution | Not Executed | Dedicated assertion needed |
| TC-AUTH-001 | Auth & DB | Account registration, duplicate check, & case-insensitive login | Isolated temp SQLite DB | Test empty password, `register_user`, duplicate username, uppercase email login | `"alice_ted"`, `"ALICE@EXAMPLE.COM"` | Rejects guest/duplicate; accepts normalized email login | Passed (`test_registration_and_email_login`) | Pass | Automated pytest |
| TC-AUTH-002 | Auth & DB | Google OAuth2 PKCE URL, token/userinfo mock, & replay block | Temp SQLite DB + mocked `requests` | Build URL, exchange valid code+state, replay same state, test pw login | `code="auth-code-1"`, `state` | Creates OAuth user once; rejects state replay & password login | Passed (`test_google_oauth2_flow`) | Pass | Automated pytest |
| TC-AUTH-003 | Auth & DB | Saved talks ordering, history, stats, & session TTL expiry | Temp SQLite DB | Save talks, record view, expire session timestamp, verify rejection & logout | User `bob_ted` | Lifo saved order `[25, 10]`, stats accurate, expired/revoked tokens return `None` | Passed (`test_saved_talks_history_and_sessions`) | Pass | Automated pytest |
| TC-UI-001 | Streamlit UI | Unauthenticated Auth portal renders cleanly (`AppTest`) | Isolated temp SQLite DB | Run `AppTest.from_file("06_streamlit_app.py")` | Unauthenticated session | Renders `Sign In` and `Create Account` tabs with `0` exceptions | Passed (`test_unauthenticated_auth_page_renders`) | Pass | Automated pytest |
| TC-UI-002 | Streamlit UI | Authenticated multi-view routing (`AppTest`) | Signed-in `AppTest` session | Click `Trending`, `Watch Later`, `Library`, `Account`, `Home` | Authenticated session token | All views render with `0` exceptions and matching `active_page` | Passed (`test_authenticated_views_render_cleanly`) | Pass | Automated pytest |
| TC-UI-003 | Streamlit UI | Desktop & mobile search clear purges `nav_stack` (`AppTest`) | Signed-in `AppTest` session | Search `"happiness"`, click clear `✕`; repeat on mobile search screen | `"happiness"`, `"leadership"` | Clears query & removes `"Search"` entries from `nav_stack` | Passed (`test_desktop_search_clear_purges_nav_history`, `test_mobile_search_screen_and_clear_purges_nav_history`) | Pass | Automated pytest |
| TC-LIVE-001 | Live Cloud E2E | Deployed HTTP health & host-config endpoints | Internet access to live URL | HTTP GET `/`, `/_stcore/health`, `/_stcore/host-config` | Live Streamlit Cloud URL | All 3 endpoints return HTTP `200` | Passed (`test_live_http_endpoints_healthy`) | Pass | Automated pytest |
| TC-LIVE-002 | Live Cloud E2E | Live Auth page, OAuth PKCE button, & invalid login alert | Headless Chrome on live URL | Inspect Auth tabs, `a.google-oauth-btn` query params, submit bad credentials | Live URL `1280x800` | Google link has `S256` + live `redirect_uri`; bad login shows clean alert, `0` exceptions | Passed (`test_live_auth_screen_and_google_oauth_button`, `test_live_invalid_login_shows_clean_error`) | Pass | Automated pytest |
| TC-LIVE-003 | Live Cloud E2E | Live Desktop `1280x800` alignment & zero tooltip clones | Signed-in live Chrome session | Measure `.st-key-search_query`, `✕`, `🔍`, `<`, `>` & `[data-testid="stTooltipIcon"]` | `1280x800` viewport | Single row (`<=4px` diff), single visible control each, all tooltip clones hidden | Passed (`test_live_authenticated_desktop_topbar_and_no_duplicates`) | Pass | Automated pytest |
| TC-LIVE-004 | Live Cloud E2E | Live Search -> Clear `✕` -> Back/Forward non-revival | Signed-in live Chrome session | Search `"climate"`, click clear `✕`, verify Home & Forward disabled | `"climate"` | Input cleared to `""`, returns to Home, `top_fwd_btn` disabled | Passed (`test_live_search_clear_and_back_forward_non_revival`) | Pass | Automated pytest |
| TC-LIVE-005 | Live Cloud E2E | Live Mobile `390x844` topbar, search screen, & `48vw` sidebar | Signed-in live Chrome session | Emulate `390x844`, check `[🔍]` left of `<`/`>`, open mobile search, expand sidebar | `390x844` mobile emulation | Topbar aligned, mobile search aligned, sidebar width `40%–51%` with `0` overflow | Passed (`test_live_mobile_layout_search_and_sidebar_width`) | Pass | Automated pytest |
| TC-UI-004 | Manual UI | Interactive Watch Later CSV export download (`tedtube_watch_later.csv`) | Signed-in user with `>=1` saved talk | Open Watch Later page and click **Export Playlist CSV** | Saved talk(s) | Browser downloads valid UTF-8 CSV matching saved talks | Pending Execution | Not Executed | Manual browser download check |
| TC-UI-005 | Manual UI | Interactive Google Sign-In consent completion on live browser | Valid Google account & configured Secrets | Click **Continue with Google**, select Google account, return to callback URL | Real Google account | Redirects with `?code=&state=`, exchanges token, signs in cleanly | Pending Execution | Not Executed | Manual OAuth consent check |
| TC-UI-006 | Manual UI | Narrow screen (`<=400px`) Up Next card vertical stacking & external TED link | Live Watch page at `<400px` | Open Watch page and click **Watch on TED** | Talk URL | Up Next card image stacks vertically above metadata; TED page opens | Pending Execution | Not Executed | Manual UI visual check |

#### Execution Summary
- **Total Cataloged Test Cases:** `27`
- **Passed (Executed & Verified):** `21` (`18` automated tests via `python -m pytest -v --durations=10` passing in `47.79s`, plus `3` pipeline verification reports `TC-DATA-003`, `TC-PRE-002` backed by generated markdown reports — automated pytest execution itself is **18/18 Passed, 0 Failed, 0 Skipped**)
- **Failed:** `0`
- **Blocked:** `0`
- **Not Executed (Pending Manual/Edge Execution):** `6` (`TC-DATA-004`, `TC-REC-005`, `TC-REC-006`, `TC-UI-004`, `TC-UI-005`, `TC-UI-006`)

### 8.5 Recommendation Quality Evaluation (`05_evaluation.py` Verified Results)
Evaluated across a random `100`-talk sample (`rng = np.random.default_rng(42)`) at cutoffs $K = 5$ and $K = 10$ using `reports/recommendation_evaluation_report.md`:

#### 1. Shared-Tag Proxy Evaluation (Exploratory)
| Model | K | Evaluated Talks | Proxy Precision@K | Proxy Recall@K | Proxy Hit Rate@K | Proxy NDCG@K | Proxy MAP@K |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| content | 5 | 100 | 0.9100 | 0.0041 | 1.0000 | 0.9247 | 0.8914 |
| hybrid | 5 | 100 | 0.9360 | 0.0046 | 1.0000 | 0.9385 | 0.9119 |
| content | 10 | 100 | 0.8970 | 0.0082 | 1.0000 | 0.9104 | 0.8590 |
| hybrid | 10 | 100 | 0.9150 | 0.0085 | 1.0000 | 0.9235 | 0.8820 |

*Note: `talks__tags` participates in `combined_text`, making shared-tag proxy values optimistic indicators rather than user satisfaction proof.*

#### 2. Curated TED Related-Talk Retrieval (Content-Only, Zero-Leakage Benchmark)
| Model | K | Evaluated Talks | Curated Precision@K | Curated Recall@K | Curated Hit Rate@K | Curated NDCG@K | Curated MAP@K |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| content (zero-leakage) | 5 | 100 | 0.3080 | 0.2617 | 0.7800 | 0.3475 | 0.2340 |
| content (zero-leakage) | 10 | 100 | 0.2200 | 0.3750 | 0.8800 | 0.3758 | 0.2380 |

*Note: Measures pure TF-IDF retrieval against TED's held-out editorial `related_talks` edges without including `related_talks` inside TF-IDF input features.*

### 8.6 Defect and Issue Report Template

| Field | Template Description |
| --- | --- |
| **Issue ID** | `DEF-XXX` |
| **Issue Description** | Concise summary of unexpected UI, ML, or auth behavior |
| **Steps to Reproduce** | Numbered actions with exact inputs & viewport dimensions |
| **Expected Result** | Behavior specified by architecture/requirements |
| **Actual Result** | Observed erroneous output or layout state |
| **Severity** | Critical / High / Medium / Low |
| **Status** | Open / In Progress / Resolved / Closed |
| **Resolution** | Commit SHA, code change summary, and verification evidence |

*(No open or unresolved defects exist in the current verified build. Historical UI alignment, OAuth link navigation, mobile search row, and mobile sidebar width issues identified during deployment iteration were fixed and verified passing in commit `f168cd2`.)*

---

## Chapter 9: Results and Screenshots

### 9.1 Verified Outputs
- **Dataset & Preprocessing (`Module_2`):** Input `(4609, 52)` → Output `(4609, 54)` (`data/ted_talks_processed.csv`), `27,574` missing cells reduced to `18,035`, zero empty titles or `combined_text`.
- **Feature Matrix (`03_feature_engineering.py`):** `4,609` documents × `10,000` features, `1,798,377` non-zero values, `3.9019%` density (`models/tfidf_matrix.npz`).
- **Sample Recommendation Run (`TEDTalkRecommender.recommend('Do schools kill creativity?', top_n=5)`):**
  - Seed Talk (index `0`): *"Do schools kill creativity?"* — Sir Ken Robinson
  - Rank 1: *"Bring on the learning revolution!"* — Sir Ken Robinson (`37.45%`, Curated: `True`)
  - Rank 2: *"How to escape education's death valley"* — Sir Ken Robinson (`36.75%`, Curated: `True`)
  - Rank 3: *"How to run a company with (almost) no rules"* — Ricardo Semler (`32.25%`, Curated: `True`)
  - Rank 4: *"Why some of us don't have one true calling"* — Emilie Wapnick (`29.75%`, Curated: `True`)
  - Rank 5: *"The search for "aha!" moments"* — Matt Goldman (`29.39%`, Curated: `True`)
- **Automated Pytest Output (`python -m pytest -v --durations=10`):** `18 passed in 47.79s` across `test_app_integration.py`, `test_core.py`, and `test_deployed_app.py`.

### 9.2 Existing Pipeline Figures Available (`reports/figures/`)
- `missing_values_before.png` & `missing_values_after.png`
- `row_count_before_after.png`
- `view_count_distribution.png` & `duration_distribution.png`
- `top_tags.png`
- `combined_text_word_count.png`
- `tfidf_top_terms.png`

### 9.3 Application Screenshots Required for Viva / Project Report Submission
*(Automated terminal DOM checks passed in Chrome; visual PNG screenshots of the live UI should be captured manually for the final PDF/presentation submission):*

1. **[Placeholder: Screenshot 1 — Authentication Gateway (`1280x800`)]**: Capture the Sign In / Create Account tabs and "Continue with Google" button.
2. **[Placeholder: Screenshot 2 — Home Feed & Category Strip (`1280x800`)]**: Capture the fixed top bar (`TEDTalks`, search box, `✕`, `🔍`, `<`, `>`), category filter chips, and `"Recommended for You"` + catalog grid.
3. **[Placeholder: Screenshot 3 — Watch & Up Next Split View (`1280x800`)]**: Capture the selected talk stage, Watch Later button, transcript expander, and right-hand `"Up Next"` match percentages & shared keyword pills.
4. **[Placeholder: Screenshot 4 — Watch Later & Centroid Recommendations (`1280x800`)]**: Capture saved playlist summary, CSV Export button, and `"Recommended for Your Watch Later"` grid.
5. **[Placeholder: Screenshot 5 — Hybrid Search Results (`1280x800`)]**: Capture ranked search results for a query such as `"climate"`.
6. **[Placeholder: Screenshot 6 — Mobile Responsive Views (`390x844`)]**: Capture (a) single-row mobile top bar + feed cards, (b) full-screen mobile search UI, and (c) expanded `48vw` mobile sidebar drawer.

---

## Chapter 10: Limitations

1. **Pure Lexical/TF-IDF Content Representation:** TF-IDF relies on exact unigram/bigram overlap and cannot bridge synonyms or paraphrases (e.g., matching `"car"` with `"automobile"` if neither term appears in both talks) the way dense semantic transformers do.
2. **Lack of Multi-User Collaborative Filtering:** Although individual watchlists and histories are stored per user in `data/users.db`, there is no cross-user matrix factorization or collaborative neighborhood model across a shared user rating matrix.
3. **Ephemeral SQLite Storage on Free Cloud Tier:** On Streamlit Community Cloud, container restarts reset local filesystem files including `data/users.db`, meaning local user accounts and saved lists do not persist across container rebuilds unless backed by an external database.
4. **Incomplete Transcripts (`518` talks):** About `11.24%` of catalog entries have blank transcripts, giving them sparser TF-IDF vectors than transcript-complete talks.
5. **Static Offline Catalog:** Catalog records end at the static CSV snapshot (`1972`–`2020`); newly published TED talks are not ingested automatically.
6. **Card vs. Embedded Player Playback:** TED talks open externally (`Watch on TED` / `url__webpage`) rather than streaming inside a native HTML5 player.

---

## Chapter 11: Future Enhancements

*(The following items represent proposed enhancements and are **not** currently implemented in the repository):*

1. **Dense Semantic Embeddings & Vector Search:** Upgrade retrieval using sentence-transformer embeddings (e.g., `all-MiniLM-L6-v2`) indexed via FAISS or cosine ANN search alongside TF-IDF for conceptual synonym matching.
2. **Collaborative & Hybrid Matrix Factorization:** Incorporate implicit interaction signals (watch duration, explicit thumbs up/down, saved lists) across multiple users to train SVD/ALS or neural collaborative filtering alongside content similarity.
3. **Managed Cloud Database Persistence:** Replace local SQLite `data/users.db` with PostgreSQL (e.g., Supabase or Neon) so accounts, watchlists, and histories persist across Streamlit Cloud restarts.
4. **Explicit User Relevance Feedback Loop:** Collect in-UI `"Not interested"` or star feedback on `"Up Next"` cards to compute live online Precision@K and CTR telemetry.
5. **Scheduled Catalog Ingestion:** Add an automated refresh pipeline fetching newly released TED talks and incrementally updating TF-IDF/embedding indices.

---

## Chapter 12: Conclusion

The **Personalized TED Talks Recommendation System Using Machine Learning** successfully demonstrates an end-to-end NLP recommendation pipeline and production web application within the Infosys Springboard Internship Program. By pairing preprocessed metadata and transcripts across **4,609 TED talks** with a `4,609 x 10,000` sparse TF-IDF representation, L2-normalized cosine similarity, optional editorial `related_talks` boosting, and SQLite-backed user taste centroids, the system delivers fast, explainable recommendations on both desktop and mobile browsers. Offline ranking benchmarks (`05_evaluation.py`) confirm `0.8800` Hit Rate@10 on zero-leakage curated-link retrieval, while the automated `testing/pytest/` suite verifies all `18` unit, integration, and live Streamlit Cloud checks pass without failure.

---

## Chapter 13: References

1. **Python 3.12 Official Documentation:** https://docs.python.org/3/
2. **Streamlit Documentation (`st.cache_resource`, `st.cache_data`, `AppTest`, Query Params):** https://docs.streamlit.io/
3. **Scikit-learn `TfidfVectorizer` User Guide & API Reference:** https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html
4. **Scikit-learn `cosine_similarity` API Reference:** https://scikit-learn.org/stable/modules/generated/sklearn.metrics.pairwise.cosine_similarity.html
5. **Pandas Documentation:** https://pandas.pydata.org/docs/
6. **SciPy Sparse Matrix Documentation (`scipy.sparse`):** https://docs.scipy.org/doc/scipy/reference/sparse.html
7. **Pytest Documentation:** https://docs.pytest.org/
8. **Google Identity OAuth 2.0 for Web / Mobile Apps (PKCE):** https://developers.google.com/identity/protocols/oauth2
9. **TED Talks Public Platform:** https://www.ted.com/talks *(Specific Kaggle/external mirror download URL for `data/TED_Talk.csv` is Not Available in the Current Implementation)*
