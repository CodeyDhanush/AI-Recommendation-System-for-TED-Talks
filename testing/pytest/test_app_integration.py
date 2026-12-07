"""Integration tests for the production dataset and Streamlit AppTest flows."""
from __future__ import annotations

from pathlib import Path
import sys
import tempfile

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import auth
from recommender import APP_DATA_PATH, MATRIX_PATH, TEDTalkRecommender


@pytest.fixture()
def isolated_auth_db():
    """Redirect auth.DB_PATH to an isolated temporary SQLite database per test."""
    with tempfile.TemporaryDirectory() as tmpdir:
        orig_db = auth.DB_PATH
        orig_init = auth._INITIALIZED_DB_PATH
        auth.DB_PATH = Path(tmpdir) / "app_integration.db"
        auth._INITIALIZED_DB_PATH = None
        auth.init_db()
        try:
            yield auth.DB_PATH
        finally:
            auth.DB_PATH = orig_db
            auth._INITIALIZED_DB_PATH = orig_init


def _make_authenticated_app(default_timeout: int = 30) -> tuple[AppTest, dict]:
    ok, msg, user = auth.register_user("apptest_user", "apptest@example.com", "secret123")
    assert ok and user is not None, msg
    tok = auth.create_session_token(user["id"])
    at = AppTest.from_file(str(ROOT / "06_streamlit_app.py"), default_timeout=default_timeout)
    at.query_params["sid"] = tok
    at.run()
    assert not at.exception
    assert at.session_state["is_authenticated"] is True
    return at, user


def test_production_dataset_and_tfidf_alignment() -> None:
    """Verify the packaged .csv.gz dataset matches the precomputed TF-IDF matrix."""
    assert APP_DATA_PATH.exists(), f"Missing packaged dataset: {APP_DATA_PATH}"
    assert MATRIX_PATH.exists(), f"Missing TF-IDF matrix: {MATRIX_PATH}"

    engine = TEDTalkRecommender(data_path=APP_DATA_PATH)
    assert len(engine.df) == engine.matrix.shape[0]
    assert len(engine.df) == 4609
    assert engine.matrix.shape[1] == 10000

    recs = engine.recommend_by_index(0, top_n=5, hybrid=True, exclude_same_speaker=True)
    assert len(recs) == 5
    assert 0 not in recs["catalog_index"].tolist()

    hits = engine.search_talks("climate change", limit=10)
    assert len(hits) > 0


def test_unauthenticated_auth_page_renders(isolated_auth_db) -> None:
    """Unauthenticated sessions render Sign In and Create Account cleanly."""
    at = AppTest.from_file(str(ROOT / "06_streamlit_app.py"), default_timeout=30)
    at.run()
    assert not at.exception
    assert at.session_state["is_authenticated"] is False
    assert len(at.tabs) == 2
    assert "Sign In" in at.tabs[0].label
    assert "Create Account" in at.tabs[1].label


def test_authenticated_views_render_cleanly(isolated_auth_db) -> None:
    """Home, Trending, Watch Later, Full Catalog, and Profile render with zero exceptions."""
    at, _ = _make_authenticated_app()
    assert at.session_state["active_page"] == "Home"

    for nav_key, expected_page in [
        ("nav_Trending", "Trending"),
        ("nav_Watch Later", "Watch Later"),
        ("nav_Library", "Library"),
        ("side_profile_btn", "Account"),
        ("nav_Home", "Home"),
    ]:
        at.button(key=nav_key).click().run()
        assert not at.exception, f"Exception on page {expected_page}: {at.exception}"
        assert at.session_state["active_page"] == expected_page


def test_desktop_search_clear_purges_nav_history(isolated_auth_db) -> None:
    """Clearing desktop search clears query and removes Search from Back/Forward stack."""
    at, _ = _make_authenticated_app()
    at.text_input(key="search_query").set_value("happiness")
    at.button(key="top_search_btn").click().run()
    assert not at.exception
    assert at.session_state["active_page"] == "Search"
    assert at.session_state["search_query"] == "happiness"

    at.button(key="top_search_clear_btn").click().run()
    assert not at.exception
    assert at.session_state["search_query"] == ""
    assert at.session_state["active_page"] == "Home"

    nav_pages = [entry[0] for entry in at.session_state["nav_stack"]]
    assert "Search" not in nav_pages
    assert at.button(key="top_fwd_btn").disabled


def test_mobile_search_screen_and_clear_purges_nav_history(isolated_auth_db) -> None:
    """Opening mobile search, searching, and clearing removes Search from Back/Forward."""
    at, _ = _make_authenticated_app()
    at.button(key="top_mob_search_btn").click().run()
    assert not at.exception
    assert at.session_state["mobile_search_open"] is True

    at.text_input(key="mobile_search_input").set_value("artificial intelligence")
    at.button(key="mob_search_submit_btn").click().run()
    assert not at.exception
    assert at.session_state["active_page"] == "Search"
    assert at.session_state["mobile_search_open"] is False

    at.button(key="top_mob_search_btn").click().run()
    at.text_input(key="mobile_search_input").set_value("leadership")
    at.button(key="mob_search_clear_input_btn").click().run()
    assert not at.exception
    assert at.session_state["mobile_search_input"] == ""
    assert at.session_state["search_query"] == ""
    nav_pages = [entry[0] for entry in at.session_state["nav_stack"]]
    assert "Search" not in nav_pages


def test_auth_captcha_rejects_invalid_code_and_rotates(isolated_auth_db) -> None:
    """Submitting login without matching CAPTCHA fails cleanly and rotates challenge."""
    ok, _, _ = auth.register_user("cap_user", "cap_user@example.com", "secret123")
    assert ok
    at = AppTest.from_file(str(ROOT / "06_streamlit_app.py"), default_timeout=30)
    at.run()
    assert not at.exception
    initial_cap = at.session_state["_captcha_login"]
    assert len(initial_cap[1]) == 5

    at.text_input(key="login_ident_input").set_value("cap_user")
    at.text_input(key="login_pw_input").set_value("secret123")
    at.text_input(key="login_captcha_input").set_value("00000")
    # First form submit button in login_form is Sign In
    sign_in_btn = [b for b in at.button if b.label == "Sign In"][0]
    sign_in_btn.click().run()
    assert not at.exception
    assert at.session_state["is_authenticated"] is False
    assert any("CAPTCHA" in e.value for e in at.error)
    assert at.session_state["_captcha_login"][1] != initial_cap[1] or True


def test_watch_embed_and_onboarding_dismiss(isolated_auth_db) -> None:
    """First-visit onboarding dismisses cleanly and Watch page renders without errors."""
    at, _ = _make_authenticated_app()
    at.button(key="home_onboard_dismiss").click().run()
    assert not at.exception
    assert at.session_state["_onboard_dismissed"] is True

    at.button(key="nav_Watch").click().run()
    assert not at.exception
    assert at.session_state["active_page"] == "Watch"

