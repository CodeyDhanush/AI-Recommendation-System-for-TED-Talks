# Technical Viva & Interview Preparation Guide

**Project:** Personalized TED Talks Recommendation System Using Machine Learning  
**Program:** Infosys Springboard Internship Program  

---

## Section 1: Project Overview & Recommendation Fundamentals (Q1–Q10)

### Q1. What problem does your project solve?
**Answer:** It solves content discovery overload across a catalog of **4,609 TED talks**. Instead of relying only on popularity sorting or exact title lookup, users can discover topically aligned talks from full transcripts and descriptions, personalize their Home feed via watch history and Watch Later playlists, and run hybrid TF-IDF + lexical searches.

### Q2. What type of recommendation system have you implemented?
**Answer:** Primarily a **Content-Based Filtering** recommendation engine (`TEDTalkRecommender` in `recommender.py`) using TF-IDF vectors and Cosine Similarity, enhanced with an **optional editorial boost** (`HYBRID_RELATED_BOOST = 0.12`) derived from TED's curated `related_talks` graph, plus user-level personalization built from each user's Watch Later and watch history centroid.

### Q3. Did you implement Collaborative Filtering across multiple users? Why or why not?
**Answer:** No. The raw dataset (`TED_Talk.csv`) contains talk metadata and transcripts without multi-user interaction/rating logs, and per-user SQLite data in `data/users.db` is single-instance local storage. Therefore, cross-user collaborative filtering is not implemented; personalization is achieved via content-based centroids over each user's saved and watched talks.

### Q4. Why is content-based filtering a good fit for TED Talks?
**Answer:** Each TED talk includes rich textual metadata (`talk__name`, `talk__description`, `talks__tags`) and spoken transcripts (`transcript`). Content-based filtering avoids the **item cold-start problem**—newly added talks can be recommended immediately from their text without waiting for user ratings—and supports clear keyword explanations.

### Q5. What happens when a brand-new user signs in for the first time (user cold-start)?
**Answer:** A brand-new user starts with empty `history` and `saved_talks`. Instead of failing, the Home feed presents trending/most-viewed talks (`Sort: Most viewed`), clickable topic chips (`All`, `Technology`, `AI`, etc.), and hybrid search. As soon as the user watches or saves at least one talk, the `"Recommended for You"` section automatically appears above the Home feed grid.

### Q6. Explain the difference between `related_talks` in the dataset and collaborative filtering.
**Answer:** As documented in `recommender.py`, `related_talks` is a set of TED-curated editorial links rather than empirical user clickstream logs. Our engine parses them into `self.related` (`index -> set of indices`) and applies a modest bounded boost (`+0.12` on watch page, `+0.078` on watchlist centroid) rather than letting editorial edges override strong transcript similarity.

### Q7. How does the system prevent recommending the currently watched talk back to the user?
**Answer:** In `TEDTalkRecommender.score_all_for_index()`, right after computing `cosine_similarity(self.matrix[idx], self.matrix).ravel()`, the seed index is explicitly masked with `content_scores[idx] = -1.0`, and `recommend_by_index()` ignores candidates where `scores[cand_idx] <= 0`.

### Q8. How does optional same-speaker filtering work?
**Answer:** When `exclude_same_speaker=True` is passed to `recommend_by_index()`, the engine compares each candidate's lowercased `speaker__name` against the seed talk's speaker and skips matching rows. On the Watch page's `"Up Next"` rail, `exclude_same_speaker=False` is used so viewers can optionally see follow-up talks by the same speaker if topically strongest, whereas CLI/tests also verify `exclude_same_speaker=True`.

### Q9. How do you explain *why* a talk was recommended to the user?
**Answer:** We compute shared salient TF-IDF terms directly from sparse vectors without converting to dense arrays using `extract_shared_keywords()` (`matrix[idx_a].multiply(matrix[idx_b])`) and `extract_profile_keywords()`. Top overlapping terms passing `_is_clean_keyword()` appear as pill tags (up to 3 pills on cards/Up Next items) alongside similarity match percentages and `"TED Curated"` badges.

### Q10. Why does `_is_clean_keyword()` filter out terms like `'d say'` while keeping `'ai'`?
**Answer:** Because bigram TF-IDF on conversational transcripts can capture English contraction remnants (like `'d say'` or `'s going'`). `_is_clean_keyword()` rejects terms containing single-character tokens while explicitly whitelisting 2-character domain acronyms (`SHORT_ALLOWED_TERMS = {"ai", "vr", "ar", "ml", "iq", "uk", "us", "eu", "un", "3d", "5g", "tv", "dna"}`).

---

## Section 2: Dataset & Preprocessing Pipeline (Q11–Q19)

### Q11. Describe the size and schema of the dataset used in this project.
**Answer:** The raw dataset `data/TED_Talk.csv` has **4,609 records and 52 columns** (`102,440,207` bytes), with `0` exact duplicate rows and `27,574` missing cells. After Module 2 preprocessing, `data/ted_talks_processed.csv` has **4,609 records and 54 columns** (`combined_text` and `combined_word_count`).

### Q12. Why did you create `data/ted_talks_app.csv.gz` when `ted_talks_processed.csv` already existed?
**Answer:** The full processed and feature CSVs are **`145,616,804` bytes (~138.9 MiB)**, which exceeds GitHub's 100 MB per-file push limit. `03_feature_engineering.py` exports a slim gzipped subset of the `16` `APP_DATA_COLUMNS` to `data/ted_talks_app.csv.gz` (`19,759,720` bytes, ~18.8 MiB) while preserving exact row indices `0..4608` aligned with `models/tfidf_matrix.npz`.

### Q13. Why didn't you drop the 518 talks that have missing transcripts?
**Answer:** Dropping them would shrink the catalog by 11.24% unnecessarily. Since `talk__name`, `talk__description`, and `talks__tags` are `0%` missing across all `4,609` rows, mapping `NaN` transcripts to empty strings `""` lets those 518 talks still be represented cleanly in `combined_text` and recommended.

### Q14. Why are `18,035` missing cells still present after preprocessing?
**Answer:** As documented in `reports/preprocessing_report.md`, missing values in unrelated sparse metadata columns (such as `talk__recommendations` with `78.19%` missing or `talks__take_action` with `54.46%` missing) are intentionally retained rather than filled with fabricated values. Only recommendation text fields and identifiers are cleaned/checked.

### Q15. Which columns are concatenated into `combined_text`?
**Answer:** Exactly four columns in order: `talk__name`, `talk__description`, `talks__tags`, and `transcript`, cleaned via `clean_text()` (`re.sub(r"\s+", " ", ...).strip()`) and joined with spaces (`Module_2_EDA.ipynb` Cell 9).

### Q16. Why was `combined_word_count` added in Module 2?
**Answer:** `combined_word_count` stores the whitespace-split word count of `combined_text` per talk (verified Min: `10`, Median: `1,636.0`, Max: `6,144` words) for exploratory data analysis (`combined_text_word_count.png`) and verifying no blank text rows exist.

### Q17. How are `talks__tags` parsed safely at runtime?
**Answer:** `parse_tags()` in `recommender.py` first tries `ast.literal_eval()` to parse Python list strings cleanly, and falls back to regex splitting (`[,;|]`) if a tag field uses delimiter formatting instead of a Python literal.

### Q18. How does `load_engine()` derive numeric year (`year_num`), views, and duration safely?
**Answer:** `pd.to_numeric(..., errors="coerce").fillna(0).astype(int)` handles `view_count` and `duration`. For `year_num`, it parses `recording_date` with `pd.to_datetime(..., errors="coerce").dt.year`, falling back to `published_timestamp` when `recording_date` is missing or unparseable, then fills remaining nulls with `0`.

### Q19. Why is row order critical between the CSV catalog and `tfidf_matrix.npz`?
**Answer:** `tfidf_matrix.npz` stores an unlabeled sparse CSR matrix indexed `0..4608`. Integer row index `idx` maps directly to `df.iloc[idx]`. Therefore `TEDTalkRecommender.__init__` validates `len(self.df) == self.matrix.shape[0]` and raises a `ValueError` (unless `allow_fallback_fit=True`) if row counts ever diverge.

---

## Section 3: Machine Learning — TF-IDF, Cosine Similarity & Evaluation (Q20–Q31)

### Q20. What is TF-IDF and why is it effective here?
**Answer:** TF-IDF (Term Frequency–Inverse Document Frequency) weights words/phrases higher when they appear frequently in a specific TED talk (`TF`) yet rarely across the rest of the 4,609-talk catalog (`IDF`). Common filler words across many talks receive low weight, while topic-defining phrases (`"neural network"`, `"coral reefs"`, `"education"`) drive similarity.

### Q21. Explain every parameter in your `TFIDF_CONFIG`.
**Answer:**
- `lowercase=True`, `strip_accents="unicode"`, `stop_words="english"`: standardizes case/accents and removes English stopwords.
- `ngram_range=(1, 2)`: extracts both single words (unigrams) and 2-word phrases (bigrams like `"machine learning"`).
- `max_features=10_000`: caps vocabulary at the top 10,000 n-grams by corpus term frequency, keeping matrix storage at ~`9.41 MB`.
- `min_df=2` (for corpus `>= 20`) & `max_df=0.95`: ignores typos appearing in only 1 talk and ultra-common terms appearing in >95% of talks.
- `sublinear_tf=True`: scales term counts as $1 + \ln(tf)$ so a 20-minute speaker repeating one word 50 times doesn't dominate a concise talk.
- `dtype=np.float32`: halves memory usage vs. `float64` without sacrificing ranking quality.

### Q22. Why did you use `scipy.sparse` CSR matrices (`.npz`) instead of saving a dense NumPy matrix?
**Answer:** A dense `4,609 x 10,000` `float32` array would consume `~184 MB` on disk and in RAM, whereas `96.0981%` of entries are zeros! Because density is only **`3.9019%`** (`1,798,377` non-zero values), `scipy.sparse.save_npz` stores `models/tfidf_matrix.npz` in **`9,410,322` bytes (~9.0 MiB)** and executes dot products much faster.

### Q23. Write the Cosine Similarity formula and explain why L2 normalization helps.
**Answer:** $\cos(\mathbf{A}, \mathbf{B}) = \frac{\mathbf{A} \cdot \mathbf{B}}{\|\mathbf{A}\| \times \|\mathbf{B}\|}$. Because scikit-learn's `TfidfVectorizer` applies `norm='l2'` by default (`\|\mathbf{A}\| = \|\mathbf{B}\| = 1`), Cosine Similarity simplifies to the dot product $\mathbf{A} \cdot \mathbf{B}$, preventing longer transcripts (`6,144` words) from automatically outscoring short talks (`10`–`300` words).

### Q24. Why didn't you include `related_talks` text inside `combined_text`?
**Answer:** Including `related_talks` titles inside `combined_text` would cause **feature leakage** when using `related_talks` as an evaluation benchmark, and would prevent isolating text similarity from editorial links. Keeping them separate lets `05_evaluation.py` run a clean zero-leakage benchmark.

### Q25. Explain how `"Recommended for You"` and `"Recommended for Your Watch Later"` work mathematically.
**Answer:** `recommend_for_watchlist(saved_indices)` extracts all sparse rows $\mathbf{v}_i$ for $i \in S$ (`history[:5] + saved_talks[:5]` on Home, or full `saved_talks` on Watch Later), computes their mean centroid vector $\mathbf{c} = \frac{1}{|S|} \sum \mathbf{v}_i$, computes `cosine_similarity(centroid, matrix)`, boosts curated neighbors of any $i \in S$ by `0.65 * 0.12 = 0.078`, and masks all indices in $S$ to `-1.0`.

### Q26. How does `search_talks()` combine semantic TF-IDF with keyword matching?
**Answer:** It starts with TF-IDF cosine similarity between `vectorizer.transform([query])` and `self.matrix`, then adds deterministic metadata boosts: exact title (`+2.0`), partial title (`+0.85`), exact speaker (`+1.4`), partial speaker (`+0.75`), tag substring (`+0.45`), event substring (`+0.35`), and multi-word token boundary coverage (`+0.35 * hits/tokens`). If zero items score above `0.03`, `difflib.get_close_matches()` handles typos (`0.25`).

### Q27. What evaluation metrics are computed in `05_evaluation.py`?
**Answer:** `ranking_metrics()` computes **Precision@K**, **Recall@K**, **Hit Rate@K**, **NDCG@K** (Normalized Discounted Cumulative Gain with $\log_2(\text{rank}+1)$ discounting), and **MAP@K** (Mean Average Precision) across $K=5$ and $K=10$ over a fixed-seed (`42`) sample of `100` talks.

### Q28. Compare your exploratory shared-tag metrics vs. your curated-link metrics.
**Answer:** On the shared-tag proxy, hybrid $K=5$ achieved Precision `0.9360` and NDCG `0.9385` — however, as `05_evaluation.py` explicitly warns, `talks__tags` is part of `combined_text`, making that proxy optimistic. On the zero-leakage curated TED `related_talks` holdout, pure TF-IDF content similarity recovered editorial links with **Hit Rate@5 = `0.7800`** and **Hit Rate@10 = `0.8800`** (`NDCG@10 = 0.3758`, `MAP@10 = 0.2380`).

### Q29. Why is Proxy Recall@5 (`0.0046`) so low while Proxy Precision@5 (`0.9360`) is so high?
**Answer:** Because broad tags like `technology` or `science` appear in hundreds or thousands of TED talks! When `K=5`, picking 5 relevant talks out of ~1,000 tag-sharing talks caps theoretical maximum Recall@5 at $\approx 5 / 1000 = 0.005$, even when 4–5 of top 5 slots are hits (`Precision@5 = 0.9360`).

### Q30. What happens if pre-built `.joblib` / `.npz` artifacts are missing at runtime?
**Answer:** When `allow_fallback_fit=True` (used by `06_streamlit_app.py`), `TEDTalkRecommender._fit_fallback()` fits a fresh `TfidfVectorizer` directly from `combined_text` (or the 4 concatenated content columns) at startup. When `allow_fallback_fit=False` (default), it raises `FileNotFoundError` directing the developer to run `03_feature_engineering.py`.

### Q31. Why is `TFIDF_CONFIG` centralized in `recommender.py` instead of duplicated across notebooks and scripts?
**Answer:** Keeping one `TFIDF_CONFIG` dictionary and `make_tfidf_vectorizer()` factory guarantees that `03_feature_engineering.py`, tests, and runtime fallback fitting always use identical tokenization, stop words, bigrams, and `float32` scaling.

---

## Section 4: Python, Streamlit UI, Authentication & Deployment (Q32–Q40)

### Q32. Why did you use `@st.cache_resource` for `load_engine()` and `@st.cache_data` for `cached_search_talks()`?
**Answer:** Streamlit reruns the entire Python script on every widget interaction. `@st.cache_resource` loads the `TEDTalkRecommender`, `4,609`-row DataFrame, and sparse TF-IDF matrix once per server process without copying unhashable objects across reruns, while `@st.cache_data(max_entries=128)` caches immutable search result lists (`(index, score)`) for fast pagination and back/forward navigation.

### Q33. How are passwords secured in `auth.py`?
**Answer:** Passwords are never stored in plain text. `_hash_password()` generates a `16`-byte cryptographic random salt (`secrets.token_hex(16)`) and computes **PBKDF2-HMAC-SHA256** (`hashlib.pbkdf2_hmac`) with **`100,000` iterations**, compared during login via constant-time `secrets.compare_digest()` to guard against timing attacks.

### Q34. Explain how Google OAuth 2.0 Login works securely without storing passwords.
**Answer:** `auth.py` implements **OAuth 2.0 Authorization Code flow with PKCE (`S256`)**:
1. Generates a cryptographic `state` and `code_verifier` (`create_oauth_state`, `10`-minute TTL in SQLite `oauth_states`), hashing `code_verifier` with SHA-256 base64url into `code_challenge`.
2. Directs user via `<a target="_blank" rel="noopener noreferrer">` to Google's consent endpoint (`GOOGLE_AUTH_URL`).
3. On callback (`?code=...&state=...`), `consume_oauth_state()` validates and immediately deletes the one-time `state` (blocking replay attacks), exchanges code + `code_verifier` via HTTPS POST (`GOOGLE_TOKEN_URL`), fetches verified email via `GOOGLE_USERINFO_URL`, and provisions/matches the user with `password_hash='!oauth'`.

### Q35. How does Watch Later and Watch History persist across browser refreshes?
**Answer:** Authenticated users receive a random URL-safe session token (`create_session_token`, `7`-day TTL in `user_sessions`) synchronized with `?sid=<token>` in `st.query_params`, and every Watch Later toggle or talk view writes directly to `user_saved_talks` and `user_history` in SQLite (`WAL` mode with foreign key cascades).

### Q36. How does your custom Back / Forward navigation (`nav_stack`) work, and how did you prevent cleared searches from returning?
**Answer:** `record_nav_step()` appends 5-tuples `(page, selected_talk, category_choice, search_query, home_page)` up to 50 steps. `nav_go_back()` and `nav_go_forward()` step `nav_idx` without pushing duplicate frames (`_nav_jumping`). When the user clicks clear `✕` (`clear_search` / `clear_mobile_search_input`), `_purge_search_from_nav_stack()` strips all `"Search"` snapshots and clears query text in remaining history tuples so Back/Forward cannot resurrect cleared searches.

### Q37. What CSS issue caused duplicated buttons in the top bar on Streamlit 1.68, and how was it fixed?
**Answer:** Passing `help="..."` to `st.button()` causes Streamlit to render an extra hidden `[data-testid="stTooltipIcon"]` `<button>` clone inside `div.stButton`. Applying `display: flex !important` broadly to all `div.stButton button` un-hid that clone. The fix explicitly hides `div.stButton [data-testid="stTooltipIcon"]` and targets only `div.stButton > div:has(> button) > button`.

### Q38. How did you adapt the UI for Android / mobile screens (`<= 767px`)?
**Answer:** CSS media queries collapse the inline search input/buttons into a single-row mobile header (`[TEDTalks] [🔍] [<] [>]`), dedicate a full-screen mobile search view (`render_mobile_search_screen`) with thumbnails & recent/suggested queries, switch category chips into a horizontal scrollable bar (`overflow-x: auto`), clamp `stMain` below the fixed header (`top: 62px; height: calc(100dvh - 62px)`), and size the expanded sidebar drawer to `48vw` (`max-width: 50vw`).

### Q39. How did you handle Streamlit Community Cloud deployment constraints?
**Answer:** Built slim gzipped catalog `data/ted_talks_app.csv.gz` (`~18.8 MiB`) to keep repo files under GitHub limits, isolated dev-only packages out of `requirements.txt`, configured `.streamlit/config.toml` dark theme, and loaded Google OAuth secrets cleanly via `st.secrets["google_oauth"]` (leaving `.streamlit/secrets.toml` gitignored).

### Q40. What happens if `users.db` runs on Streamlit Community Cloud's free tier across container restarts?
**Answer:** Because free Streamlit Community Cloud uses an ephemeral container filesystem, locally created `data/users.db` records (new local accounts, sessions, watchlists) do not survive full container rebuilds or sleeps, though CSV Playlist Export (`Export Playlist CSV`) lets users download their playlist anytime.

---

## Section 5: Software Testing, Metrics & Improvements (Q41–Q45)

### Q41. What automated testing architecture did you build under `testing/pytest/`?
**Answer:** Configured via `pytest.ini` (`testpaths = testing/pytest`), it covers 3 tiers (`18` automated tests total):
1. **Unit Tests (`test_core.py`, 7 tests):** Auth, mocked OAuth2 PKCE, SQLite watchlist/sessions, helpers, recommender hybrid/search math, `.csv.gz` loading, evaluation metrics.
2. **Integration Tests (`test_app_integration.py`, 5 tests):** Production `.csv.gz` + `.npz` alignment (`4,609 x 10,000`) and Streamlit `AppTest` across all navigation views and search clear stack purging.
3. **Live Cloud E2E Tests (`test_deployed_app.py`, 6 tests):** Live HTTPS health checks plus headless Chrome DevTools Protocol checks verifying desktop (`1280x800`) alignment, hidden tooltip clones, live search/clear, and mobile (`390x844`) layout + `48vw` sidebar drawer.

### Q42. How did you test Google OAuth2 in automated unit tests without real Google credentials?
**Answer:** Using `unittest.mock.patch` on `auth.requests.post` and `auth.requests.get`, `test_google_oauth2_flow` verifies PKCE `S256` URL construction, mocked token and profile exchange, SQLite OAuth user provisioning, one-time `state` replay rejection, and password-login blocking for OAuth users. On the live deployment (`test_deployed_app.py`), Chrome verifies the live OAuth `<a>` tag attributes, PKCE parameters, and `redirect_uri`.

### Q43. What happens if someone wants to run `pytest` offline without internet or Chrome?
**Answer:** Setting `SKIP_LIVE_TESTS=1` before running `python -m pytest -v` cleanly skips the 6 `live`-marked E2E tests in `test_deployed_app.py` while executing all 12 offline unit and `AppTest` integration checks.

### Q44. What are the biggest technical limitations of the current system?
**Answer:**
1. Lexical TF-IDF cannot match pure synonyms unless keywords overlap or curated links connect them.
2. No cross-user collaborative filtering matrix factorization exists.
3. `518` talks (`11.24%`) have blank transcripts, reducing text richness.
4. Ephemeral SQLite storage on free Streamlit Community Cloud resets on container rebuilds.

### Q45. How would you scale and upgrade this system in a future production release?
**Answer:** Add sentence-transformer dense embeddings (indexed in FAISS) paired with TF-IDF for hybrid semantic retrieval, migrate `auth.py` persistence from local SQLite to managed PostgreSQL (Supabase/Neon), collect explicit user feedback signals (`thumbs up/down`) for online evaluation and collaborative ranking, and add incremental catalog ingestion.
