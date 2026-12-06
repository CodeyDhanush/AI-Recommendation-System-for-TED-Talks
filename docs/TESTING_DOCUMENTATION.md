# Testing and Validation Documentation

**Project:** Personalized TED Talks Recommendation System Using Machine Learning  
**Stage:** Testing & Validation Stage (Infosys Springboard Internship Program)  
**Test Suite Location:** `testing/pytest/` (`pytest.ini`)  
**Live URL Tested:** `https://ai-recommendation-system-for-ted-talks-g4pao9hbrfxpo3r9pryvi2.streamlit.app/`

---

## 1. Testing Objectives
1. Verify data integrity across `TED_Talk.csv` (`4,609 x 52`), `ted_talks_processed.csv` (`4,609 x 54`), and compressed `ted_talks_app.csv.gz` (`4,609 x 16`).
2. Confirm exact row-index alignment between the metadata DataFrame and sparse TF-IDF matrix `models/tfidf_matrix.npz` (`4,609 x 10,000`).
3. Validate mathematical similarity calculations, ranking monotonicity, self-exclusion, optional same-speaker exclusion, watchlist centroid scoring, and hybrid search ranking.
4. Ensure security and persistence in `auth.py` (input validation, PBKDF2 hashing, Google OAuth 2.0 PKCE `S256` & one-time state enforcement, SQLite Watch Later & 7-day sessions).
5. Verify Streamlit UI routing (`AppTest`) and cross-device desktop (`1280x800`) + mobile (`390x844`) layout alignment on the live Streamlit Community Cloud deployment.

---

## 2. Testing Strategy & Coverage Levels

| Testing Layer | Scope | Tooling & Files |
| --- | --- | --- |
| **Offline Data & Feature Verification** | Row counts, column schemas, null handling, matrix shape/density | `notebooks/Module_1` & `Module_2`, `03_feature_engineering.py`, `reports/` |
| **Unit Testing** | `auth.py`, `recommender.py`, and `05_evaluation.py` helper functions | `testing/pytest/test_core.py` (7 pytest cases) |
| **Integration Testing (`AppTest`)** | Real `.csv.gz` + `.npz` alignment; multi-page Streamlit transitions & state resets | `testing/pytest/test_app_integration.py` (5 pytest cases) |
| **Live Deployment E2E Testing** | Deployed HTTP endpoints, OAuth PKCE link, Chrome CDP DOM/CSS geometry on `1280x800` and `390x844` | `testing/pytest/test_deployed_app.py` (6 pytest cases) |
| **Manual Exploratory Testing** | CSV download in browser, interactive Google login consent, external TED link navigation, edge exceptions | Manual verification checklist (`TESTING_CHECKLIST.md`) |

---

## 3. Execution Procedure

```powershell
# 1. Install dependencies and pytest (if not installed)
pip install -r requirements.txt
pip install pytest

# 2. Run the complete automated test suite (18 tests: unit + AppTest + live Chrome E2E)
python -m pytest -v --durations=10

# 3. Run offline tests only (without Chrome / internet)
$env:SKIP_LIVE_TESTS = "1"; python -m pytest -v

# 4. Run offline ranking evaluation metrics
python 05_evaluation.py
```

---

## 4. Detailed Test Cases

*(Consistent with [TEST_CASES.csv](file:///c:/Users/user/Documents/Infosys_Springboard_AI_Intern/ted_talks_recommandation_system/docs/TEST_CASES.csv). Only genuinely executed checks are marked `Pass`; unexecuted edge/manual checks are explicitly labeled `Not Executed` / `Pending Execution`.)*

| Test Case ID | Testing Category | Test Scenario | Preconditions | Test Steps | Test Input | Expected Result | Actual Result | Status | Remarks |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| TC-DATA-001 | Dataset | Production `.csv.gz` loading & TF-IDF shape alignment | `data/ted_talks_app.csv.gz` & `models/tfidf_matrix.npz` exist | Instantiate `TEDTalkRecommender(data_path=APP_DATA_PATH)` | `APP_DATA_PATH` | Loads 4,609 rows aligned with `(4609, 10000)` matrix | Loaded 4,609 rows aligned to `(4609, 10000)` (`test_production_dataset_and_tfidf_alignment`) | Pass | Executed via pytest |
| TC-DATA-002 | Dataset | Gzipped catalog loading with `usecols` subset | Temp `.csv.gz` fixture created | Instantiate `TEDTalkRecommender` with `usecols` & `allow_fallback_fit=True` | 5 selected columns in `.csv.gz` | Reads subset cleanly and generates top-2 recommendations | Passed (`test_compressed_app_dataset_loading`) | Pass | Executed via pytest |
| TC-DATA-003 | Dataset | Module 1 & 2 schema, duplicate ID, & blank title checks | `data/TED_Talk.csv` present | Run `Module_1` & `Module_2` pipeline assertions | `4,609 x 52` raw dataset | 0 blank titles, 0 duplicate `talk__id`, 0 empty `combined_text` | Verified `(4609, 54)` in `preprocessing_report.md` (0 removed) | Pass | Verified in Module 2 report |
| TC-DATA-004 | Dataset | Missing dataset file raises error cleanly | Point `data_path` to nonexistent CSV | Instantiate `TEDTalkRecommender(data_path=missing_path)` | Nonexistent `.csv` path | Raises `FileNotFoundError` with clear instructions | Pending Execution | Not Executed | Manual/unit edge test |
| TC-PRE-001 | Preprocessing | Tag string parsing (`parse_tags`) & keyword filter (`_is_clean_keyword`) | Import from `recommender.py` | Call `parse_tags` on list/CSV/`None`; call `_is_clean_keyword` on `'ai'` & `'d say'` | `"['AI', 'Design', 'Tech']"`, `None`, `'ai'`, `'d say'` | Clean tag lists returned; `'ai'` True, `'d say'` False | Passed (`test_helpers`) | Pass | Executed via pytest |
| TC-PRE-002 | Preprocessing | Vectorizer artifact build (`03_feature_engineering.py`) | `data/ted_talks_processed.csv` exists | Fit `TFIDF_CONFIG`, save `.joblib` & `.npz`, compute density | `4,609` `combined_text` rows | `(4609, 10000)` CSR matrix with feature report | `4,609 x 10,000`, `1,798,377` nnz, `3.9019%` density (`feature_engineering_report.md`) | Pass | Verified in Module 3 report |
| TC-PRE-003 | Preprocessing | Fallback TF-IDF fitting when model artifacts missing | Temp CSV without `.joblib`/`.npz` | Instantiate `TEDTalkRecommender(..., allow_fallback_fit=True)` | Synthetic 4-talk CSV | Fits fallback vectorizer & matrix matching row count | Passed (`TestRecommenderModule`) | Pass | Executed via pytest |
| TC-REC-001 | Recommendation | Hybrid recommendations, self-exclusion, & same-speaker filter | Initialized `TEDTalkRecommender` | Call `recommend_by_index(0, top_n=3, hybrid=True, exclude_same_speaker=True)` | Seed index `0` | Excludes seed index `0` & same-speaker index `2`; ranks curated talk `1` #1 | Passed (`test_recommendations_and_search`) | Pass | Executed via pytest |
| TC-REC-002 | Recommendation | Watchlist centroid recommendations exclude seed talks | Initialized `TEDTalkRecommender` | Call `recommend_for_watchlist([0], top_n=2, hybrid=True)` | `saved_indices=[0]` | Computes centroid and excludes seed `0` | Passed (`test_recommendations_and_search`) | Pass | Executed via pytest |
| TC-REC-003 | Recommendation | Hybrid TF-IDF + lexical search ranking | Initialized `TEDTalkRecommender` | Call `search_talks("ai ethics")` | `"ai ethics"` | Relevant AI talk ranks ahead of false substring match | Passed (`test_recommendations_and_search`) | Pass | Executed via pytest |
| TC-REC-004 | Recommendation | Ranking evaluation metrics math verification | Import `05_evaluation` | Evaluate `ranking_metrics([1,2,3,4,5], {1,2}, k=5)` and empty hits | Ranked list & hit set | Exact Precision `0.4`, Recall/HR/NDCG/MAP `1.0`; zero-hit returns `0.0` | Passed (`test_ranking_metrics_perfect_and_empty`) | Pass | Executed via pytest |
| TC-REC-005 | Recommendation | Invalid out-of-bounds seed index validation | Initialized `TEDTalkRecommender` | Call `recommend_by_index(999999)` | `index=999999` | Raises `IndexError("Invalid talk index.")` | Pending Execution | Not Executed | Needs explicit unit test |
| TC-REC-006 | Recommendation | Empty Watchlist returns empty list safely | Initialized `TEDTalkRecommender` | Call `recommend_for_watchlist([])` | `saved_indices=[]` | Returns `[]` cleanly | Pending Execution | Not Executed | Needs explicit unit test |
| TC-AUTH-001 | Auth & DB | Account registration, duplicate check, & normalized login | Isolated temp SQLite DB | Test empty pw, `register_user`, duplicate username, uppercase email login | `"alice_ted"`, `"ALICE@EXAMPLE.COM"` | Rejects empty/duplicate; authenticates normalized email | Passed (`test_registration_and_email_login`) | Pass | Executed via pytest |
| TC-AUTH-002 | Auth & DB | Google OAuth2 PKCE URL, token exchange mock, & replay block | Temp SQLite DB + mocked `requests` | Build URL, exchange valid code+state, replay same state, test password login | `code="auth-code-1"`, `state` | Creates OAuth user once; rejects state replay & password attempt | Passed (`test_google_oauth2_flow`) | Pass | Executed via pytest |
| TC-AUTH-003 | Auth & DB | Watchlist order, view history, stats, & session TTL expiry | Temp SQLite DB | Save talks, record view, expire session row, test logout | User `bob_ted` | Lifo order `[25, 10]`, stats accurate, expired/revoked tokens return `None` | Passed (`test_saved_talks_history_and_sessions`) | Pass | Executed via pytest |
| TC-UI-001 | Streamlit UI | Unauthenticated Auth screen renders (`AppTest`) | Isolated temp SQLite DB | Execute `AppTest.from_file("06_streamlit_app.py")` | Unauthenticated session | Renders `Sign In` and `Create Account` tabs with `0` exceptions | Passed (`test_unauthenticated_auth_page_renders`) | Pass | Executed via pytest |
| TC-UI-002 | Streamlit UI | Authenticated multi-page routing (`AppTest`) | Signed-in `AppTest` session | Navigate `Trending`, `Watch Later`, `Library`, `Account`, `Home` | Authenticated session token | All pages render with `0` exceptions | Passed (`test_authenticated_views_render_cleanly`) | Pass | Executed via pytest |
| TC-UI-003 | Streamlit UI | Search clear purges `nav_stack` on desktop & mobile (`AppTest`) | Signed-in `AppTest` session | Submit search, click clear `✕` (`top_search_clear_btn` / `mob_search_clear_input_btn`) | `"happiness"`, `"leadership"` | Clears query & purges `"Search"` from `nav_stack` | Passed (`test_desktop_search_clear_purges_nav_history`, `test_mobile_search_screen_and_clear_purges_nav_history`) | Pass | Executed via pytest |
| TC-LIVE-001 | Live Cloud E2E | Deployed HTTP endpoints health check | Live Streamlit Cloud URL accessible | GET `/`, `/_stcore/health`, `/_stcore/host-config` | Deployed HTTPS URL | All 3 endpoints return HTTP `200` | Passed (`test_live_http_endpoints_healthy`) | Pass | Executed via pytest |
| TC-LIVE-002 | Live Cloud E2E | Live Auth tabs, Google PKCE URL, & invalid login alert | Headless Chrome on live URL | Inspect Auth tabs, `a.google-oauth-btn`, submit wrong credentials | Invalid test credentials | PKCE `S256` + live `redirect_uri` valid; clean alert shown with `0` exceptions | Passed (`test_live_auth_screen_and_google_oauth_button`, `test_live_invalid_login_shows_clean_error`) | Pass | Executed via pytest |
| TC-LIVE-003 | Live Cloud E2E | Live Desktop `1280x800` topbar alignment & no duplicate clones | Signed-in live Chrome session | Measure input, `✕`, `🔍`, `<`, `>` rects and `[data-testid="stTooltipIcon"]` clones | `1280x800` viewport | Single aligned row (`<=4px` diff), single visible control each, tooltip clones hidden | Passed (`test_live_authenticated_desktop_topbar_and_no_duplicates`) | Pass | Executed via pytest |
| TC-LIVE-004 | Live Cloud E2E | Live Search -> Clear `✕` -> Forward disabled check | Signed-in live Chrome session | Search `"climate"`, click clear `✕`, inspect `search_query` & `top_fwd_btn` | `"climate"` | Resets input to `""`, returns Home, Forward remains disabled | Passed (`test_live_search_clear_and_back_forward_non_revival`) | Pass | Executed via pytest |
| TC-LIVE-005 | Live Cloud E2E | Live Mobile `390x844` topbar, search screen, & `48vw` sidebar | Signed-in live Chrome session | Emulate `390x844`, verify topbar order, mobile search alignment, & expanded sidebar width | `390x844` viewport | Topbar single row, mobile search aligned, sidebar width `40%–51%` & no overflow | Passed (`test_live_mobile_layout_search_and_sidebar_width`) | Pass | Executed via pytest |
| TC-UI-004 | Manual UI | Browser Watch Later CSV export download (`tedtube_watch_later.csv`) | Signed-in user with saved talks | Open Watch Later -> click **Export Playlist CSV** | Saved talk list | Valid UTF-8 CSV downloaded matching saved talks | Pending Execution | Not Executed | Manual browser test |
| TC-UI-005 | Manual UI | Real Google Sign-In OAuth consent round-trip | Real Google account & configured Secrets | Click **Continue with Google**, approve consent, return to app | Google account | Redirects with `?code=&state=`, creates/logs in user | Pending Execution | Not Executed | Manual OAuth test |
| TC-UI-006 | Manual UI | Mobile `<400px` Up Next card stacking & external TED play link | Watch page open on `<400px` device | Scroll Up Next rail; click **Watch on TED** | Mobile browser | Up Next image stacks above text cleanly; TED talk opens | Pending Execution | Not Executed | Manual UI visual test |

---

## 5. Observed Automated Test Summary (`python -m pytest -v --durations=10`)

- **Command Executed:** `python -m pytest -v --durations=10` (root `configfile: pytest.ini`, `testpaths: testing/pytest`)
- **Automated Pytest Execution Result:** **18 passed in 47.79s** (`0` failed, `0` skipped)
  - `testing/pytest/test_core.py`: `7/7` Passed
  - `testing/pytest/test_app_integration.py`: `5/5` Passed
  - `testing/pytest/test_deployed_app.py`: `6/6` Passed
- **Catalog Matrix Overall Summary (27 total cataloged cases):**
  - **Passed:** `21` (`18` automated pytest cases + `3` documented offline dataset/feature pipeline report validations)
  - **Failed:** `0`
  - **Blocked:** `0`
  - **Not Executed (Pending Manual / Edge Execution):** `6`

---

## 6. Recommendation Quality Evaluation (`05_evaluation.py`)

Measured across `100` randomly sampled eligible talks (`seed=42`) at $K \in \{5, 10\}$:

1. **Exploratory Shared-Tag Proxy Evaluation:**
   - Content ($K=5$): Precision `0.9100`, Hit Rate `1.0000`, NDCG `0.9247`, MAP `0.8914`
   - Hybrid ($K=5$): Precision `0.9360`, Hit Rate `1.0000`, NDCG `0.9385`, MAP `0.9119`
   - Content ($K=10$): Precision `0.8970`, Hit Rate `1.0000`, NDCG `0.9104`, MAP `0.8590`
   - Hybrid ($K=10$): Precision `0.9150`, Hit Rate `1.0000`, NDCG `0.9235`, MAP `0.8820`
2. **Zero-Leakage Curated TED Related-Talk Retrieval (Pure Content):**
   - $K=5$: Precision `0.3080`, Recall `0.2617`, Hit Rate `0.7800`, NDCG `0.3475`, MAP `0.2340`
   - $K=10$: Precision `0.2200`, Recall `0.3750`, Hit Rate `0.8800`, NDCG `0.3758`, MAP `0.2380`

---

## 7. Test Result Log Template & Defect Report Template

### Test Execution Log Template
| Run Date | Build / Commit SHA | Environment | Command | Total Executed | Passed | Failed | Notes |
| --- | --- | --- | --- | ---: | ---: | ---: | --- |
| `YYYY-MM-DD` | `<git-sha>` | `Windows / Cloud` | `python -m pytest -v` | | | | |

### Defect Report Template
| Issue ID | Issue Description | Steps to Reproduce | Expected Result | Actual Result | Severity | Status | Resolution |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `DEF-001` | Example template entry | 1. ... 2. ... | Expected ... | Observed ... | Medium | Open / Resolved | Commit / Fix notes |
