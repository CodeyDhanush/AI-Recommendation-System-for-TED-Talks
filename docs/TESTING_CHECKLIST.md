# Testing & Demonstration Readiness Checklist (Infosys Springboard)

**Project:** Personalized TED Talks Recommendation System Using Machine Learning  
**Live App:** `https://ai-recommendation-system-for-ted-talks-g4pao9hbrfxpo3r9pryvi2.streamlit.app/`

---

## 1. Dataset Testing Checklist
- [x] Verify `data/ted_talks_app.csv.gz` loads `4,609` rows and all `16` required `APP_DATA_COLUMNS`.
- [x] Verify row count alignment between catalog (`4,609`) and `models/tfidf_matrix.npz` (`4,609 x 10,000`).
- [x] Confirm zero blank titles (`talk__name`), zero duplicate `talk__id`, and zero blank `combined_text` rows (`reports/preprocessing_report.md`).
- [ ] Execute manual edge check for nonexistent CSV path error handling (`TC-DATA-004`).

## 2. Preprocessing & Feature Engineering Checklist
- [x] Confirm `TfidfVectorizer` fits `10,000` unigram/bigram features with English stop words and `sublinear_tf=True`.
- [x] Verify `parse_tags()` handles literal Python lists, comma/semicolon strings, and `None`.
- [x] Verify `_is_clean_keyword()` retains domain acronyms (`ai`) and filters contractions (`d say`).
- [x] Verify fallback fitting works when `.joblib`/`.npz` files are omitted (`allow_fallback_fit=True`).

## 3. Recommendation Engine Checklist
- [x] Verify `recommend_by_index()` excludes the seed talk (`content_scores[idx] = -1.0`) and optional same-speaker talks.
- [x] Verify TED curated `related_talks` optional boost (`+0.12` on watch page, `+0.078` on watchlist centroid) ranks expected talks higher.
- [x] Verify `recommend_for_watchlist()` computes the centroid vector and excludes seed talks.
- [x] Verify `search_talks()` combines TF-IDF cosine similarity with metadata lexical boosts cleanly.
- [x] Verify `05_evaluation.py` `ranking_metrics()` math and offline evaluation reports (`reports/recommendation_evaluation_report.md`).
- [ ] Run dedicated unit assertions for out-of-range index (`TC-REC-005`) and empty watchlist (`TC-REC-006`).

## 4. Authentication & UI Testing Checklist
- [x] Verify unauthenticated `AppTest` renders Sign In & Create Account tabs with zero exceptions.
- [x] Verify PBKDF2 registration, normalized email login, duplicate rejection, OAuth2 PKCE URL + replay guard, and session TTL expiry.
- [x] Verify Home, Trending, Watch Later, Full Catalog (`Library`), and Account views render cleanly via `AppTest`.
- [x] Verify desktop and mobile search clear (`✕`) removes `"Search"` entries from `nav_stack` so Back/Forward cannot restore them.
- [x] Verify live deployment (`https://...streamlit.app/`) HTTP `200` health, desktop topbar alignment (zero duplicate `[data-testid="stTooltipIcon"]` buttons), and `390x844` mobile layout (`<=50%` sidebar width `48vw`).
- [ ] Manually test CSV export download (`tedtube_watch_later.csv`) in browser (`TC-UI-004`).
- [ ] Manually complete end-to-end Google Sign-In OAuth consent in browser (`TC-UI-005`).
- [ ] Manually capture final UI screenshots across Desktop (`1280x800`) and Mobile (`390x844` / `<400px`) for report submission (`TC-UI-006`).

## 5. GitHub & Demonstration Readiness Checklist
- [x] Ensure `data/users.db`, `.streamlit/secrets.toml`, and large 100+ MB CSVs are excluded via `.gitignore`.
- [x] Organize pytest suite and report under `testing/pytest/` (`pytest.ini` configured) and push to `origin/main` (`f168cd2`).
- [x] Confirm `requirements.txt` contains only production dependencies (no `pytest` bloat on cloud build).
- [x] Verify Streamlit Community Cloud live URL boots cleanly without exceptions before demo.
- [ ] Review `docs/VIVA_PREPARATION.md` and capture screenshots listed in `docs/TECHNICAL_DOCUMENTATION.md` Section 9.3.
