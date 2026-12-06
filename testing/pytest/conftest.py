"""Shared pytest configuration for local integration and live deployment suites."""
from __future__ import annotations

import os


DEFAULT_LIVE_APP_URL = "https://ai-recommendation-system-for-ted-talks-g4pao9hbrfxpo3r9pryvi2.streamlit.app/"


def pytest_configure(config) -> None:
    config.addinivalue_line(
        "markers",
        "live: end-to-end tests against the deployed Streamlit Community Cloud URL",
    )


def get_live_app_url() -> str:
    return os.environ.get("LIVE_APP_URL", DEFAULT_LIVE_APP_URL).rstrip("/") + "/"
