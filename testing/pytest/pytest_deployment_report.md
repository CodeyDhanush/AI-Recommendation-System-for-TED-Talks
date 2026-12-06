# Pytest Execution & Live Deployment Test Report

**Target Deployment:** `https://ai-recommendation-system-for-ted-talks-g4pao9hbrfxpo3r9pryvi2.streamlit.app/`  
**Command:** `python -m pytest -v --durations=10`  
**Environment:** Windows (`win32`), Python `3.12.3`, `pytest 9.2.0`, `pluggy 1.7.0`, `anyio 4.16.0`  
**Summary Result:** **18 passed, 0 failed, 0 skipped in 48.95s**

---

## 1. Test Suite Breakdown

### A. Core Unit Tests (`testing/pytest/test_core.py` — 7/7 Passed)
| Test | Status | Coverage |
| --- | --- | --- |
| `TestAuthModule::test_google_oauth2_flow` | PASSED | PKCE S256 auth URL generation, mocked token/userinfo exchange, replay protection, OAuth-only password guard |
| `TestAuthModule::test_registration_and_email_login` | PASSED | User registration, duplicate username rejection, case-insensitive email login, empty password rejection |
| `TestAuthModule::test_saved_talks_history_and_sessions` | PASSED | SQLite saved talks ordering, watch history, profile stats, session token TTL expiry & logout invalidation |
| `TestRecommenderModule::test_compressed_app_dataset_loading` | PASSED | Gzipped `.csv.gz` loading and recommendation generation |
| `TestRecommenderModule::test_helpers` | PASSED | Tag parsing (`parse_tags`) and keyword hygiene (`_is_clean_keyword`) |
| `TestRecommenderModule::test_recommendations_and_search` | PASSED | Hybrid TF-IDF + curated links, same-speaker exclusion, watchlist centroid recommendations, search ranking |
| `TestEvaluationMetrics::test_ranking_metrics_perfect_and_empty` | PASSED | Precision, Recall, Hit Rate, NDCG, and MAP edge cases (`ranking_metrics`) |

### B. App Integration Tests (`testing/pytest/test_app_integration.py` — 5/5 Passed)
| Test | Status | Measured Time | Coverage |
| --- | --- | --- | --- |
| `test_production_dataset_and_tfidf_alignment` | PASSED | 1.91s | Confirms `data/ted_talks_app.csv.gz` (`4,609` rows) matches `models/tfidf_matrix.npz` (`4609 x 10000`) with valid recommendations and search |
| `test_unauthenticated_auth_page_renders` | PASSED | 3.33s | Verifies `06_streamlit_app.py` renders `Sign In` and `Create Account` tabs cleanly with zero exceptions |
| `test_authenticated_views_render_cleanly` | PASSED | 1.43s | Walks `Home`, `Trending`, `Watch Later`, `Full Catalog`, and `Account` pages via `AppTest` with zero exceptions |
| `test_desktop_search_clear_purges_nav_history` | PASSED | <0.94s | Submits desktop search, clicks clear (`top_search_clear_btn`), verifies `Search` snapshots are removed from `nav_stack` and Forward is disabled |
| `test_mobile_search_screen_and_clear_purges_nav_history` | PASSED | 1.34s | Opens mobile search screen, submits search, re-opens and clears (`mob_search_clear_input_btn`), confirms `nav_stack` contains no `Search` history |

### C. Live Deployment E2E Tests (`testing/pytest/test_deployed_app.py` — 6/6 Passed)
Tested against `https://ai-recommendation-system-for-ted-talks-g4pao9hbrfxpo3r9pryvi2.streamlit.app/` using HTTP requests and headless Chrome DevTools inside the deployed Streamlit iframe:

| Test | Status | Measured Time | Coverage |
| --- | --- | --- | --- |
| `test_live_http_endpoints_healthy` | PASSED | 9.05s | Verifies HTTP `200` on `/`, `/_stcore/health`, and `/_stcore/host-config` |
| `test_live_auth_screen_and_google_oauth_button` | PASSED | 10.23s (browser setup) | Verifies `TEDTalks` title, `Sign In` / `Create Account` tabs, zero exceptions, and `"Continue with Google"` PKCE (`S256`) link with live `redirect_uri` & `target="_blank" rel="noopener noreferrer"` |
| `test_live_invalid_login_shows_clean_error` | PASSED | 0.94s | Verifies bad credentials return a clean alert with zero `[data-testid="stException"]` tracebacks |
| `test_live_authenticated_desktop_topbar_and_no_duplicates` | PASSED | 1.84s | Signs in cleanly, verifies `.yt-card` catalog & category strip render, `search_query` + `✕` + `🔍` + `<` + `>` align on one row (`36–44px` height, `<=4px` vertical diff), and all `[data-testid="stTooltipIcon"]` clones stay hidden |
| `test_live_search_clear_and_back_forward_non_revival` | PASSED | 2.29s | Searches `"climate"` on live site, clicks `✕` clear, confirms query resets to `""`, returns to Home, and Forward cannot revive cleared search |
| `test_live_mobile_layout_search_and_sidebar_width` | PASSED | 11.93s | Emulates `390x844` mobile viewport: verifies mobile `[🔍]` sits left of `<` / `>` in one row, mobile search screen row aligns (`<=4px` diff) with zero duplicate buttons, and expanded sidebar drawer covers `40%–51%` of screen width (`~48vw`) with zero horizontal overflow |

---

## 2. How to Re-Run Locally

- Full suite (unit + integration + live deployment):
  ```powershell
  python -m pytest -v
  ```
- Offline suite only (skipping live network/Chrome checks):
  ```powershell
  $env:SKIP_LIVE_TESTS="1"; python -m pytest -v
  ```
