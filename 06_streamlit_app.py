"""Module 6: TEDTube — Professional Black, Red & White YouTube-Style TED Talks Platform."""
from __future__ import annotations

from collections import Counter
import html
import os
from pathlib import Path
import random
import re
import secrets
import sys
from urllib.parse import urlencode, urlparse

import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

_ROOT_PATH = Path(__file__).resolve().parent
_ROOT = str(_ROOT_PATH)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from recommender import (
    APP_DATA_COLUMNS,
    HYBRID_RELATED_BOOST,
    MATRIX_PATH,
    TEDTalkRecommender,
    VECTORIZER_PATH,
    parse_tags,
)
import auth

# ---------------------------------------------------------
# Page Config (must be the first Streamlit call)
# ---------------------------------------------------------
st.set_page_config(
    page_title="TEDTalks — Ideas Worth Watching",
    layout="wide",
    initial_sidebar_state="collapsed",
)

CATEGORIES = [
    "All",
    "Technology",
    "Science",
    "Artificial Intelligence",
    "Design",
    "Education",
    "Business",
    "Health",
    "Culture",
    "Society",
]

CATEGORY_PATTERNS = {
    "Artificial Intelligence": r"\b(?:artificial intelligence|machine learning|deep learning|neural networks?|robotics|ai)\b",
}

DURATION_OPTIONS = [
    "Any duration",
    "Short (under 8 min)",
    "Standard (8-15 min)",
    "Deep dive (15+ min)",
]

MIN_VIEWS_MAP = {
    "All talks": 0,
    "500K+ views": 500_000,
    "1M+ views": 1_000_000,
    "5M+ views": 5_000_000,
    "10M+ views": 10_000_000,
}

SORT_OPTIONS = [
    "Most viewed",
    "Newest first",
    "Shortest first",
    "Longest first",
    "Alphabetical (A-Z)",
]

UI_COLUMNS = list(APP_DATA_COLUMNS)


# ---------------------------- Black, Red & White Pro CSS ----------------------------
def inject_pro_theme_css() -> None:
    css = """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@600;700;800&display=swap');

        :root {
            --bg-black: #080808;
            --bg-elevated: #121212;
            --bg-surface: #1A1A1A;
            --bg-surface-hover: #262626;
            --border-hairline: #232323;
            --border-strong: #333333;
            --red-primary: #E50914;
            --red-hover: #FF1E27;
            --red-soft: rgba(229, 9, 20, 0.14);
            --text-white: #FFFFFF;
            --text-silver: #D4D4D4;
            --text-muted: #8E8E8E;
        }

        html, body, [class*="css"] {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
            color: var(--text-white);
        }

        .stApp {
            background-color: var(--bg-black);
            overflow-x: hidden !important;
        }

        section[data-testid="stMain"] {
            overflow-x: hidden !important;
        }

        section[data-testid="stMain"] [data-testid="stMainBlockContainer"],
        .block-container {
            padding-top: 1.25rem !important;
            padding-bottom: 3rem;
            padding-left: 1.9rem;
            padding-right: 1.9rem;
            max-width: 1520px;
            overflow: visible !important;
        }
        div[data-testid="stAppViewContainer"] > div:has(> header[data-testid="stHeader"]) {
            position: relative !important;
            padding-top: 60px !important;
            box-sizing: border-box !important;
            height: 100dvh !important;
            overflow: hidden !important;
        }
        section[data-testid="stMain"] {
            margin-top: 0 !important;
            height: 100% !important;
            min-height: 0 !important;
        }
        section[data-testid="stMain"] [data-testid="stMainBlockContainer"],
        section[data-testid="stMain"] [data-testid="stMainBlockContainer"] > div,
        section[data-testid="stMain"] [data-testid="stMainBlockContainer"] > div > div[data-testid="stVerticalBlock"],
        section[data-testid="stMain"] div[data-testid="stLayoutWrapper"]:has(div.st-key-yt_topbar) {
            position: static !important;
            contain: none !important;
            overflow: visible !important;
        }

        /* ---------------- Left Navigation Sidebar (Docked under 60px Top Bar) ---------------- */
        section[data-testid="stSidebar"] {
            margin-top: 60px !important;
            height: calc(100dvh - 60px) !important;
            z-index: 1000003 !important;
            contain: none !important;
            background-color: #0D0D0D !important;
            border-right: 1px solid #1E1E1E !important;
        }
        div[data-baseweb="popover"],
        div[data-baseweb="tooltip"] {
            z-index: 1000010 !important;
        }
        section[data-testid="stSidebar"] > div:first-child,
        section[data-testid="stSidebar"] div[data-testid="stSidebarContent"] {
            padding-top: 0 !important;
            padding-left: 1rem !important;
            padding-right: 1rem !important;
        }
        section[data-testid="stSidebar"] div[data-testid="stSidebarUserContent"] {
            padding-top: 0.75rem !important;
        }
        div[data-testid="stSidebarHeader"] {
            height: 0 !important;
            min-height: 0 !important;
            padding: 0 !important;
            margin: 0 !important;
            border: 0 !important;
            overflow: visible !important;
        }
        div[data-testid="stLogoSpacer"] {
            display: none !important;
        }
        div[data-testid="stElementContainer"]:has(> iframe[height="0"]) {
            position: fixed !important;
            top: -9999px !important;
            left: -9999px !important;
            width: 0 !important;
            height: 0 !important;
            margin: 0 !important;
            padding: 0 !important;
            overflow: hidden !important;
            pointer-events: none !important;
        }
        div[data-testid="stSidebarCollapseButton"] {
            position: fixed !important;
            top: 13px !important;
            left: 16px !important;
            z-index: 1000003 !important;
            margin: 0 !important;
            visibility: visible !important;
            opacity: 1 !important;
        }
        div[data-testid="stSidebarCollapseButton"] button {
            background-color: #1A1A1A !important;
            border: 1px solid #333333 !important;
            border-radius: 8px !important;
            color: #FFFFFF !important;
            width: 34px !important;
            height: 34px !important;
            min-height: 34px !important;
            display: inline-flex !important;
            align-items: center !important;
            justify-content: center !important;
            padding: 0 !important;
        }
        div[data-testid="stSidebarCollapseButton"] button:hover {
            background-color: #E50914 !important;
            border-color: #FF2E38 !important;
            color: #FFFFFF !important;
        }
        div[data-testid="stSidebarCollapseButton"] svg {
            color: #FFFFFF !important;
            fill: currentColor !important;
        }

        /* Brand Header with Custom TEDTalks Logo */
        .brand-header {
            display: flex;
            align-items: center;
            gap: 10px;
            padding: 4px 6px 14px 6px;
            border-bottom: 1px solid #1E1E1E;
            margin-bottom: 12px;
        }
        .brand-logo-img {
            height: 36px;
            width: auto;
            display: block;
            flex-shrink: 0;
        }
        .brand-wordmark {
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-size: 1.24rem;
            font-weight: 800;
            letter-spacing: -0.03em;
            line-height: 1;
            color: #FFFFFF;
        }
        .brand-wordmark span {
            color: var(--red-primary);
        }
        .brand-tag {
            font-size: 0.62rem;
            font-weight: 700;
            letter-spacing: 0.08em;
            color: var(--text-muted);
            border: 1px solid #2C2C2C;
            padding: 2px 5px;
            border-radius: 4px;
            margin-left: auto;
        }

        .side-section-label {
            font-size: 0.68rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.1em;
            color: #707070;
            padding: 10px 8px 6px 8px;
        }
        .side-divider {
            border: 0;
            border-top: 1px solid #1E1E1E;
            margin: 10px 0;
        }

        /* Sidebar Navigation Buttons */
        section[data-testid="stSidebar"] .stButton > button {
            justify-content: flex-start !important;
            text-align: left !important;
            border-radius: 8px !important;
            padding: 0.46rem 0.85rem !important;
            font-size: 0.87rem !important;
            font-weight: 500 !important;
            border: 1px solid transparent !important;
            min-height: 2.3rem !important;
            transition: background-color 0.14s ease, border-color 0.14s ease, color 0.14s ease !important;
        }
        section[data-testid="stSidebar"] .stButton > button[kind="secondary"] {
            background-color: transparent !important;
            color: var(--text-silver) !important;
        }
        section[data-testid="stSidebar"] .stButton > button[kind="secondary"]:hover {
            background-color: #181818 !important;
            color: #FFFFFF !important;
        }
        section[data-testid="stSidebar"] .stButton > button[kind="primary"] {
            background-color: #1A1A1A !important;
            color: #FFFFFF !important;
            font-weight: 600 !important;
            border-left: 3px solid var(--red-primary) !important;
            border-radius: 4px 8px 8px 4px !important;
        }
        section[data-testid="stSidebar"] .stButton > button[kind="primary"]:hover {
            background-color: #222222 !important;
        }

        /* Sidebar Feed Filters Expander (Red Rectangle with White Text) */
        section[data-testid="stSidebar"] div[data-testid="stExpander"] {
            border: none !important;
            background: transparent !important;
        }
        section[data-testid="stSidebar"] div[data-testid="stExpander"] details {
            border: 1px solid #E50914 !important;
            border-radius: 6px !important;
            background-color: #111111 !important;
            overflow: hidden !important;
        }
        section[data-testid="stSidebar"] div[data-testid="stExpander"] summary {
            background-color: #E50914 !important;
            color: #FFFFFF !important;
            border-radius: 4px !important;
            padding: 0.55rem 0.85rem !important;
            transition: background-color 0.15s ease !important;
        }
        section[data-testid="stSidebar"] div[data-testid="stExpander"] details[open] > summary {
            border-radius: 4px 4px 0 0 !important;
        }
        section[data-testid="stSidebar"] div[data-testid="stExpander"] summary:hover {
            background-color: #FF1E27 !important;
            color: #FFFFFF !important;
        }
        section[data-testid="stSidebar"] div[data-testid="stExpander"] summary p,
        section[data-testid="stSidebar"] div[data-testid="stExpander"] summary span,
        section[data-testid="stSidebar"] div[data-testid="stExpander"] summary svg {
            color: #FFFFFF !important;
            font-weight: 700 !important;
        }
        section[data-testid="stSidebar"] div[data-testid="stExpanderDetails"] {
            background-color: #111111 !important;
            padding: 0.75rem 0.7rem 0.6rem 0.7rem !important;
        }
        div.st-key-ted_sidebar_bridge {
            width: 100% !important;
            height: 0 !important;
            min-height: 0 !important;
            margin: 0 !important;
            padding: 0 !important;
            overflow: hidden !important;
            opacity: 0 !important;
            pointer-events: none !important;
        }
        div.st-key-ted_sidebar_bridge > div,
        div.st-key-ted_sidebar_bridge div[data-testid="stElementContainer"] {
            margin: 0 !important;
            padding: 0 !important;
            min-height: 0 !important;
        }

        /* ---------------- Top Search Bar ---------------- */
        div[data-testid="stToolbarActions"],
        div[data-testid="stDecoration"],
        div[data-testid="stStatusWidget"],
        div[data-testid="stAppDeployButton"],
        div[data-testid="stMainMenu"],
        #MainMenu {
            display: none !important;
        }
        header[data-testid="stHeader"],
        div[data-testid="stToolbar"] {
            background: transparent !important;
            pointer-events: none !important;
            z-index: 1000003 !important;
        }
        header[data-testid="stHeader"] button,
        header[data-testid="stHeader"] [data-testid="stExpandSidebarButton"],
        header[data-testid="stHeader"] [data-testid="collapsedControl"] {
            pointer-events: auto !important;
            color: #FFFFFF !important;
        }
        [data-testid="stExpandSidebarButton"] {
            position: fixed !important;
            top: 13px !important;
            left: 16px !important;
            z-index: 1000003 !important;
            background-color: #1A1A1A !important;
            border: 1px solid #333333 !important;
            border-radius: 8px !important;
            color: #FFFFFF !important;
            width: 34px !important;
            height: 34px !important;
            min-height: 34px !important;
            display: inline-flex !important;
            align-items: center !important;
            justify-content: center !important;
            padding: 0 !important;
        }
        [data-testid="stExpandSidebarButton"]:hover {
            background-color: #E50914 !important;
            border-color: #FF2E38 !important;
        }
        .topbar-brand {
            display: inline-flex;
            align-items: center;
            height: 40px;
            margin: 0;
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-size: 1.24rem;
            font-weight: 800;
            letter-spacing: -0.03em;
            line-height: 1;
            color: #FFFFFF;
            padding-left: 44px;
            white-space: nowrap;
            user-select: none;
        }
        .topbar-brand .topbar-ted {
            color: var(--red-primary);
        }
        div[data-testid="stTextInput"] [data-testid="InputInstructions"],
        div[data-testid="stForm"] [data-testid="InputInstructions"] {
            display: none !important;
        }
        div[data-testid="stForm"] div[data-testid="stTextInput"] div[data-testid="stTextInputRootElement"] {
            background-color: #121212 !important;
            border: 1px solid #2A2A2A !important;
            border-radius: 999px !important;
            box-shadow: none !important;
            outline: none !important;
            overflow: hidden !important;
            padding: 0 0.35rem !important;
            transition: border-color 0.15s ease, box-shadow 0.15s ease !important;
        }
        div[data-testid="stForm"] div[data-testid="stTextInput"] div[data-testid="stTextInputRootElement"]:focus-within {
            border-color: var(--red-primary) !important;
            box-shadow: 0 0 0 1px rgba(229, 9, 20, 0.35) !important;
        }
        div[data-testid="stForm"] div[data-testid="stTextInput"] div[data-baseweb="input"],
        div[data-testid="stForm"] div[data-testid="stTextInput"] div[data-baseweb="base-input"] {
            background-color: transparent !important;
            border: 0 !important;
            border-width: 0 !important;
            border-radius: 0 !important;
            box-shadow: none !important;
            outline: none !important;
        }
        div[data-testid="stForm"] div[data-testid="stTextInput"] input {
            background-color: transparent !important;
            border: 0 !important;
            border-width: 0 !important;
            border-radius: 0 !important;
            box-shadow: none !important;
            outline: none !important;
            padding: 0.56rem 0.9rem !important;
            color: #FFFFFF !important;
            font-size: 0.92rem !important;
        }
        div[data-testid="stForm"] div[data-testid="stTextInput"] input::placeholder {
            color: #7A7A7A !important;
        }
        div[data-testid="stForm"] div[data-testid="stTextInput"] input:focus {
            border: 0 !important;
            box-shadow: none !important;
            outline: none !important;
        }
        div[data-testid="stForm"] div[data-testid="stTextInput"] button {
            background: transparent !important;
            border: 0 !important;
            box-shadow: none !important;
            color: #A3A3A3 !important;
        }
        div[data-testid="stForm"] div[data-testid="stTextInput"] button:hover {
            color: #FFFFFF !important;
            background: transparent !important;
        }

        /* Main Area Buttons */
        section[data-testid="stMain"] .stButton > button,
        section[data-testid="stMain"] .stButton button,
        .main .stButton > button,
        .main .stButton button {
            border-radius: 999px !important;
            font-size: 0.82rem !important;
            font-weight: 500 !important;
            letter-spacing: 0.01em !important;
            white-space: nowrap !important;
            border: 1px solid #2A2A2A !important;
            transition: background-color 0.15s ease, border-color 0.15s ease, color 0.15s ease !important;
        }
        section[data-testid="stMain"] .stButton > button[kind="secondary"],
        .main .stButton > button[kind="secondary"] {
            background-color: #181818 !important;
            color: #E5E5E5 !important;
        }
        section[data-testid="stMain"] .stButton > button[kind="secondary"]:hover,
        .main .stButton > button[kind="secondary"]:hover {
            background-color: #262626 !important;
            border-color: #3D3D3D !important;
            color: #FFFFFF !important;
        }
        section[data-testid="stMain"] .stButton > button[kind="primary"],
        .main .stButton > button[kind="primary"] {
            background-color: #FFFFFF !important;
            color: #080808 !important;
            border-color: #FFFFFF !important;
            font-weight: 700 !important;
        }
        section[data-testid="stMain"] .stButton > button[kind="primary"]:hover,
        .main .stButton > button[kind="primary"]:hover {
            background-color: #E6E6E6 !important;
            border-color: #E6E6E6 !important;
        }

        /* External TED Link CTA (Crimson Red) */
        section[data-testid="stMain"] .stLinkButton > a,
        .main .stLinkButton > a {
            border-radius: 999px !important;
            background-color: var(--red-primary) !important;
            color: #FFFFFF !important;
            border: 1px solid var(--red-primary) !important;
            font-size: 0.82rem !important;
            font-weight: 600 !important;
        }
        section[data-testid="stMain"] .stLinkButton > a:hover,
        .main .stLinkButton > a:hover {
            background-color: var(--red-hover) !important;
            border-color: var(--red-hover) !important;
        }

        /* YouTube-Style Fixed Top Header Bar (stays fixed above both main page and sidebar drawer) */
        div.st-key-yt_topbar {
            position: fixed !important;
            top: 0 !important;
            left: 0 !important;
            right: 0 !important;
            width: 100% !important;
            height: 60px !important;
            min-height: 60px !important;
            z-index: 1000002 !important;
            background-color: #080808 !important;
            border-bottom: 1px solid #1E1E1E !important;
            padding: 0 1.9rem 0 1rem !important;
            display: flex !important;
            align-items: center !important;
            justify-content: center !important;
            box-sizing: border-box !important;
            gap: 0 !important;
        }
        div.st-key-yt_topbar div[data-testid="stHorizontalBlock"] {
            display: flex !important;
            flex-wrap: nowrap !important;
            align-items: center !important;
            gap: 0 !important;
            width: 100% !important;
            padding: 0 !important;
            margin: 0 !important;
        }
        div.st-key-yt_topbar div[data-testid="stHorizontalBlock"] > div[data-testid="column"],
        div.st-key-yt_topbar div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"] {
            display: flex !important;
            align-items: center !important;
            min-width: 0 !important;
            padding: 0 !important;
        }
        div.st-key-yt_topbar div[data-testid="stHorizontalBlock"] > div:nth-child(1) {
            flex: 1 1 0% !important;
            min-width: 155px !important;
        }
        div.st-key-yt_topbar div[data-testid="stHorizontalBlock"] > div:nth-child(2) {
            flex: 0 1 540px !important;
            width: 540px !important;
            max-width: 68vw !important;
        }
        div.st-key-yt_topbar div[data-testid="stHorizontalBlock"] > div:nth-child(3) {
            flex: 0 0 32px !important;
            width: 32px !important;
            min-width: 32px !important;
        }
        div.st-key-yt_topbar div[data-testid="stHorizontalBlock"] > div:nth-child(4) {
            flex: 0 0 64px !important;
            width: 64px !important;
            min-width: 64px !important;
        }
        div.st-key-yt_topbar div[data-testid="stHorizontalBlock"] > div:nth-child(5) {
            flex: 1 1 0% !important;
        }
        div.st-key-yt_topbar div[data-testid="stHorizontalBlock"] > div:nth-child(6) {
            display: none !important;
        }
        div.st-key-yt_topbar div[data-testid="stHorizontalBlock"] > div:nth-child(7) {
            flex: 0 0 38px !important;
            width: 38px !important;
            min-width: 38px !important;
            justify-content: flex-end !important;
        }
        div.st-key-yt_topbar div[data-testid="stHorizontalBlock"] > div:nth-child(8) {
            flex: 0 0 46px !important;
            width: 46px !important;
            min-width: 46px !important;
            padding-left: 8px !important;
            justify-content: flex-end !important;
        }
        div.st-key-yt_topbar div[data-testid="stHorizontalBlock"] div[data-testid="stVerticalBlockBorderWrapper"],
        div.st-key-yt_topbar div[data-testid="stHorizontalBlock"] div[data-testid="stVerticalBlockBorderWrapper"] > div,
        div.st-key-yt_topbar div[data-testid="stHorizontalBlock"] div[data-testid="stVerticalBlock"],
        div.st-key-yt_topbar div[data-testid="stHorizontalBlock"] div[data-testid="stLayoutWrapper"],
        div.st-key-yt_topbar div[data-testid="stHorizontalBlock"] div[data-testid="stMarkdown"],
        div.st-key-yt_topbar div[data-testid="stHorizontalBlock"] div[data-testid="stMarkdownContainer"],
        div.st-key-yt_topbar div[data-testid="stHorizontalBlock"] div.element-container,
        div.st-key-yt_topbar div[data-testid="stHorizontalBlock"] div.stElementContainer,
        div.st-key-yt_topbar div[data-testid="stHorizontalBlock"] div.stButton,
        div.st-key-yt_topbar div[data-testid="stHorizontalBlock"] div.stButton > div:has(> button) {
            margin: 0 !important;
            padding: 0 !important;
            width: 100% !important;
            gap: 0 !important;
        }
        div.st-key-yt_topbar div[data-testid="stHorizontalBlock"] div.stButton [data-testid="stTooltipIcon"],
        div.st-key-yt_topbar div[data-testid="stHorizontalBlock"] div.stButton [data-testid="stTooltipIcon"] button {
            display: none !important;
        }
        div.st-key-yt_topbar div[data-testid="stHorizontalBlock"] div.stButton > div:has(> button) {
            display: flex !important;
            align-items: center !important;
            height: 40px !important;
        }
        div.st-key-yt_topbar div[data-testid="stHorizontalBlock"] div.stButton > div:has(> button) > button {
            display: flex !important;
        }
        div.st-key-yt_topbar div[data-testid="stHorizontalBlock"] div[data-testid="stMarkdownContainer"] {
            display: flex !important;
            align-items: center !important;
        }
        div.st-key-search_query,
        div.st-key-search_query div[data-testid="stTextInput"] {
            width: 100% !important;
        }
        div.st-key-search_query [data-testid="stWidgetLabel"],
        div.st-key-search_query [data-testid="InputInstructions"] {
            display: none !important;
        }
        div.st-key-search_query div[data-testid="stTextInput"] {
            display: block !important;
            width: 100% !important;
            height: 40px !important;
            min-height: 40px !important;
            max-height: 40px !important;
            margin: 0 !important;
            padding: 0 !important;
        }
        div.st-key-search_query div[data-testid="stTextInputRootElement"],
        div.st-key-search_query div[data-baseweb="input"],
        div.st-key-search_query div[data-baseweb="base-input"] {
            background-color: transparent !important;
            border: 0 !important;
            border-width: 0 !important;
            border-style: none !important;
            box-shadow: none !important;
            outline: none !important;
            border-radius: 40px 0 0 40px !important;
            width: 100% !important;
            height: 40px !important;
            min-height: 40px !important;
            max-height: 40px !important;
            padding: 0 !important;
            margin: 0 !important;
        }
        div.st-key-search_query input {
            background-color: #121212 !important;
            border: 1px solid #303030 !important;
            border-right: none !important;
            border-radius: 40px 0 0 40px !important;
            width: 100% !important;
            height: 40px !important;
            min-height: 40px !important;
            padding: 0 8px 0 20px !important;
            font-size: 0.94rem !important;
            color: #FFFFFF !important;
            box-sizing: border-box !important;
        }
        div.st-key-search_query input:focus {
            border-color: var(--red-primary) !important;
            box-shadow: none !important;
        }
        section[data-testid="stMain"] div.st-key-top_search_clear_btn .stButton > button,
        section[data-testid="stMain"] div.st-key-top_search_clear_btn .stButton > button[kind="secondary"],
        div.st-key-top_search_clear_btn button {
            width: 32px !important;
            min-width: 32px !important;
            max-width: 32px !important;
            height: 40px !important;
            min-height: 40px !important;
            padding: 0 !important;
            margin: 0 !important;
            border-radius: 0 !important;
            background-color: #121212 !important;
            border: 1px solid #303030 !important;
            border-left: none !important;
            border-right: none !important;
            font-size: 0 !important;
            color: transparent !important;
            background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%23999999' stroke-width='2.1' stroke-linecap='round' stroke-linejoin='round'%3E%3Cline x1='18' y1='6' x2='6' y2='18'/%3E%3Cline x1='6' y1='6' x2='18' y2='18'/%3E%3C/svg%3E") !important;
            background-repeat: no-repeat !important;
            background-position: center !important;
            background-size: 15px 15px !important;
            box-shadow: none !important;
            box-sizing: border-box !important;
        }
        section[data-testid="stMain"] div.st-key-top_search_clear_btn .stButton > button:hover,
        div.st-key-top_search_clear_btn button:hover {
            background-color: #1A1A1A !important;
            background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%23FFFFFF' stroke-width='2.2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cline x1='18' y1='6' x2='6' y2='18'/%3E%3Cline x1='6' y1='6' x2='18' y2='18'/%3E%3C/svg%3E") !important;
        }
        div.st-key-top_search_clear_btn button * {
            display: none !important;
        }
        div.st-key-top_search_btn,
        div.st-key-top_search_btn div[data-testid="tooltipHoverTarget"] {
            justify-content: flex-start !important;
            width: 100% !important;
        }
        section[data-testid="stMain"] div.st-key-top_search_btn .stButton > button,
        section[data-testid="stMain"] div.st-key-top_search_btn .stButton > button[kind="secondary"],
        div.st-key-top_search_btn button {
            width: 64px !important;
            min-width: 64px !important;
            max-width: 64px !important;
            height: 40px !important;
            min-height: 40px !important;
            padding: 0 !important;
            margin: 0 !important;
            border-radius: 0 40px 40px 0 !important;
            background-color: #222222 !important;
            border: 1px solid #303030 !important;
            border-left: none !important;
            font-size: 0 !important;
            color: transparent !important;
            background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%23FFFFFF' stroke-width='1.8' stroke-linecap='round' stroke-linejoin='round'%3E%3Ccircle cx='11' cy='11' r='7.5'/%3E%3Cpath d='M20.5 20.5l-4.35-4.35'/%3E%3C/svg%3E") !important;
            background-repeat: no-repeat !important;
            background-position: center !important;
            background-size: 20px 20px !important;
            box-shadow: none !important;
            box-sizing: border-box !important;
        }
        section[data-testid="stMain"] div.st-key-top_search_btn .stButton > button:hover,
        div.st-key-top_search_btn button:hover {
            background-color: #2D2D2D !important;
            border-color: #3D3D3D !important;
        }
        div.st-key-top_search_btn button * {
            display: none !important;
        }
        div.st-key-top_back_btn,
        div.st-key-top_back_btn .stButton,
        div.st-key-top_back_btn div[data-testid="tooltipHoverTarget"],
        div.st-key-top_fwd_btn,
        div.st-key-top_fwd_btn .stButton,
        div.st-key-top_fwd_btn div[data-testid="tooltipHoverTarget"],
        div.st-key-top_mob_search_btn,
        div.st-key-top_mob_search_btn .stButton,
        div.st-key-top_mob_search_btn div[data-testid="tooltipHoverTarget"] {
            display: flex !important;
            justify-content: flex-end !important;
        }
        section[data-testid="stMain"] div.st-key-top_mob_search_btn .stButton > button,
        section[data-testid="stMain"] div.st-key-top_mob_search_btn .stButton > button[kind="secondary"],
        div.st-key-top_mob_search_btn button {
            width: 34px !important;
            min-width: 34px !important;
            max-width: 34px !important;
            height: 34px !important;
            min-height: 34px !important;
            padding: 0 !important;
            margin: 0 !important;
            border-radius: 8px !important;
            display: inline-flex !important;
            align-items: center !important;
            justify-content: center !important;
            background-color: #1A1A1A !important;
            border: 1px solid #333333 !important;
            font-size: 0 !important;
            line-height: 0 !important;
            color: transparent !important;
            overflow: hidden !important;
            background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%23FFFFFF' stroke-width='2.1' stroke-linecap='round' stroke-linejoin='round'%3E%3Ccircle cx='11' cy='11' r='7'/%3E%3Cpath d='M20 20l-4.2-4.2'/%3E%3C/svg%3E") !important;
            background-repeat: no-repeat !important;
            background-position: center !important;
            background-size: 17px 17px !important;
            box-shadow: none !important;
        }
        div.st-key-top_mob_search_btn button * {
            display: none !important;
        }
        section[data-testid="stMain"] div.st-key-top_back_btn .stButton > button,
        section[data-testid="stMain"] div.st-key-top_back_btn .stButton > button[kind="secondary"],
        section[data-testid="stMain"] div.st-key-top_fwd_btn .stButton > button,
        section[data-testid="stMain"] div.st-key-top_fwd_btn .stButton > button[kind="secondary"],
        div.st-key-top_back_btn button,
        div.st-key-top_fwd_btn button {
            width: 38px !important;
            min-width: 38px !important;
            max-width: 38px !important;
            height: 38px !important;
            min-height: 38px !important;
            padding: 0 !important;
            margin: 0 !important;
            border-radius: 8px !important;
            display: inline-flex !important;
            align-items: center !important;
            justify-content: center !important;
            background-color: #E50914 !important;
            border: 1px solid #FF2E38 !important;
            font-size: 0 !important;
            line-height: 0 !important;
            color: transparent !important;
            overflow: hidden !important;
            background-repeat: no-repeat !important;
            background-position: center !important;
            background-size: 18px 18px !important;
            box-shadow: none !important;
            transition: background-color 0.14s ease, transform 0.14s ease, opacity 0.14s ease !important;
        }
        section[data-testid="stMain"] div.st-key-top_back_btn .stButton > button,
        div.st-key-top_back_btn button {
            background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%23FFFFFF' stroke-width='2.3' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpolyline points='15 18 9 12 15 6'/%3E%3C/svg%3E") !important;
        }
        section[data-testid="stMain"] div.st-key-top_fwd_btn .stButton > button,
        div.st-key-top_fwd_btn button {
            background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%23FFFFFF' stroke-width='2.3' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpolyline points='9 18 15 12 9 6'/%3E%3C/svg%3E") !important;
        }
        section[data-testid="stMain"] div.st-key-top_back_btn .stButton > button:hover:not(:disabled),
        section[data-testid="stMain"] div.st-key-top_fwd_btn .stButton > button:hover:not(:disabled),
        div.st-key-top_back_btn button:hover:not(:disabled),
        div.st-key-top_fwd_btn button:hover:not(:disabled) {
            background-color: #FF1E27 !important;
            border-color: #FFFFFF !important;
            transform: translateY(-1px);
            box-shadow: 0 0 0 2px rgba(229, 9, 20, 0.35) !important;
        }
        section[data-testid="stMain"] div.st-key-top_back_btn .stButton > button:disabled,
        section[data-testid="stMain"] div.st-key-top_fwd_btn .stButton > button:disabled,
        div.st-key-top_back_btn button:disabled,
        div.st-key-top_fwd_btn button:disabled {
            background-color: rgba(229, 9, 20, 0.48) !important;
            border-color: rgba(229, 9, 20, 0.65) !important;
            opacity: 0.72 !important;
            cursor: not-allowed !important;
        }
        div.st-key-top_back_btn button *,
        div.st-key-top_fwd_btn button * {
            display: none !important;
        }

        /* ---------------- Home Feed Video Cards ---------------- */
        a.yt-card-link, a.yt-upnext-link, a.yt-row-link {
            display: block;
            text-decoration: none !important;
            color: inherit !important;
            cursor: pointer;
        }
        .yt-card {
            margin-bottom: 22px;
        }
        .yt-thumb-box {
            position: relative;
            width: 100%;
            aspect-ratio: 16 / 9;
            border-radius: 10px;
            overflow: hidden;
            background: #141414;
            border: 1px solid #1F1F1F;
            margin-bottom: 10px;
            transition: border-color 0.2s ease;
        }
        .yt-thumb-img {
            width: 100%;
            height: 100%;
            object-fit: cover;
            display: block;
            transition: transform 0.25s ease, filter 0.25s ease;
        }
        a.yt-card-link:hover .yt-thumb-box,
        a.yt-upnext-link:hover .yt-upnext-thumb,
        a.yt-row-link:hover .yt-row-thumb {
            border-color: rgba(229, 9, 20, 0.75);
        }
        a.yt-card-link:hover .yt-thumb-img,
        a.yt-upnext-link:hover .yt-thumb-img,
        a.yt-row-link:hover .yt-thumb-img {
            transform: scale(1.03);
            filter: brightness(1.06);
        }
        a.yt-card-link:hover .yt-video-title,
        a.yt-upnext-link:hover .yt-upnext-title,
        a.yt-row-link:hover .yt-row-title {
            color: #FFFFFF;
        }
        .yt-duration-tag {
            position: absolute;
            right: 8px;
            bottom: 8px;
            background: rgba(8, 8, 8, 0.88);
            border: 1px solid rgba(255, 255, 255, 0.14);
            color: #FFFFFF;
            font-size: 0.72rem;
            font-weight: 600;
            padding: 2px 7px;
            border-radius: 4px;
            letter-spacing: 0.03em;
        }
        .yt-match-tag {
            position: absolute;
            left: 8px;
            top: 8px;
            background: var(--red-primary);
            color: #FFFFFF;
            font-size: 0.69rem;
            font-weight: 700;
            letter-spacing: 0.04em;
            text-transform: uppercase;
            padding: 3px 8px;
            border-radius: 4px;
        }
        .yt-curated-tag {
            position: absolute;
            right: 8px;
            top: 8px;
            background: rgba(8, 8, 8, 0.9);
            border: 1px solid #FFFFFF;
            color: #FFFFFF;
            font-size: 0.65rem;
            font-weight: 700;
            letter-spacing: 0.06em;
            text-transform: uppercase;
            padding: 2px 7px;
            border-radius: 4px;
        }

        .yt-meta-row {
            display: flex;
            gap: 11px;
            align-items: flex-start;
            margin-bottom: 8px;
        }
        .yt-avatar {
            width: 36px;
            height: 36px;
            min-width: 36px;
            border-radius: 50%;
            object-fit: cover;
            background: #1A1A1A;
            border: 1px solid #2D2D2D;
            margin-top: 2px;
        }
        .yt-avatar-fallback {
            width: 36px;
            height: 36px;
            min-width: 36px;
            border-radius: 50%;
            display: inline-flex;
            align-items: center;
            justify-content: center;
            font-size: 0.76rem;
            font-weight: 700;
            letter-spacing: 0.03em;
            color: #FFFFFF;
            background: #1B1B1B;
            border: 1px solid var(--red-primary);
            margin-top: 2px;
        }
        .yt-meta-text {
            flex: 1;
            min-width: 0;
        }
        .yt-video-title {
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-size: 0.95rem;
            font-weight: 700;
            line-height: 1.32;
            color: #FFFFFF;
            display: -webkit-box;
            -webkit-line-clamp: 2;
            -webkit-box-orient: vertical;
            overflow: hidden;
            min-height: 2.64em;
            margin-bottom: 4px;
        }
        .yt-channel-name {
            font-size: 0.81rem;
            font-weight: 500;
            color: var(--text-silver);
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
            margin-bottom: 2px;
        }
        .yt-stats {
            font-size: 0.78rem;
            color: var(--text-muted);
        }

        /* ---------------- Watch Page (Player + Up Next) ---------------- */
        .yt-player-stage {
            position: relative;
            width: 100%;
            aspect-ratio: 16 / 9;
            border-radius: 12px;
            overflow: hidden;
            background: #000000;
            margin-bottom: 16px;
            border: 1px solid #242424;
            display: block;
            text-decoration: none !important;
        }
        .yt-player-stage .yt-thumb-img {
            filter: brightness(0.92);
        }
        .yt-player-stage:hover .yt-thumb-img {
            filter: brightness(1.02);
            transform: scale(1.015);
        }
        div.st-key-yt_video_player {
            position: relative !important;
            width: 100% !important;
            aspect-ratio: 16 / 9 !important;
            height: auto !important;
            min-height: 220px !important;
            margin-bottom: 18px !important;
            border-radius: 12px !important;
            border: 1px solid #262626 !important;
            background: #000000 !important;
            overflow: hidden !important;
        }
        div.st-key-yt_video_player > div,
        div.st-key-yt_video_player div[data-testid="stVerticalBlock"],
        div.st-key-yt_video_player div[data-testid="stLayoutWrapper"],
        div.st-key-yt_video_player div[data-testid="stElementContainer"],
        div.st-key-yt_video_player div[data-testid="stIFrame"] {
            position: static !important;
            width: 100% !important;
            height: 100% !important;
            min-height: 0 !important;
            margin: 0 !important;
            padding: 0 !important;
        }
        div.st-key-yt_video_player iframe {
            position: absolute !important;
            inset: 0 !important;
            width: 100% !important;
            height: 100% !important;
            min-height: 0 !important;
            border-radius: 12px !important;
            border: 0 !important;
            background: #000000 !important;
            display: block !important;
        }
        .yt-welcome-banner {
            background: linear-gradient(135deg, rgba(229, 9, 20, 0.14) 0%, rgba(20, 20, 24, 0.94) 55%, rgba(16, 16, 18, 0.96) 100%);
            border: 1px solid rgba(229, 9, 20, 0.35);
            border-radius: 14px;
            padding: 14px 18px;
            margin: 6px 0 14px 0;
        }
        .yt-welcome-title {
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-size: 1rem;
            font-weight: 700;
            color: #FFFFFF;
            margin-bottom: 4px;
        }
        .yt-welcome-text {
            font-size: 0.85rem;
            color: #D4D4D4;
            line-height: 1.45;
        }
        .yt-watch-title {
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-size: 1.42rem;
            font-weight: 800;
            letter-spacing: -0.02em;
            line-height: 1.26;
            color: #FFFFFF;
            margin-top: 4px;
            margin-bottom: 12px;
        }
        .yt-channel-bar {
            display: flex;
            align-items: center;
            gap: 12px;
            margin-bottom: 10px;
        }
        .yt-channel-bar .yt-avatar,
        .yt-channel-bar .yt-avatar-fallback {
            width: 42px;
            height: 42px;
            min-width: 42px;
            margin-top: 0;
        }
        .yt-channel-title {
            font-size: 0.96rem;
            font-weight: 700;
            color: #FFFFFF;
        }
        .yt-channel-sub {
            font-size: 0.8rem;
            color: var(--text-muted);
        }
        .yt-desc-box {
            background: #141414;
            border: 1px solid #242424;
            border-radius: 12px;
            padding: 16px 18px;
            margin-top: 10px;
            margin-bottom: 14px;
        }
        .yt-desc-stats {
            font-size: 0.86rem;
            font-weight: 700;
            color: #FFFFFF;
            margin-bottom: 6px;
        }
        .yt-desc-hashtags {
            font-size: 0.8rem;
            font-weight: 500;
            color: #FF5A60;
            margin-bottom: 10px;
            letter-spacing: 0.01em;
        }
        .yt-desc-body {
            font-size: 0.9rem;
            line-height: 1.6;
            color: var(--text-silver);
        }

        /* ---------------- Up Next Right Rail ---------------- */
        .yt-upnext-header {
            display: flex;
            align-items: center;
            justify-content: space-between;
            border-bottom: 2px solid var(--red-primary);
            padding-bottom: 6px;
            margin-bottom: 10px;
        }
        .yt-upnext-card {
            display: flex;
            gap: 11px;
            align-items: flex-start;
            margin-bottom: 8px;
        }
        .yt-upnext-thumb {
            position: relative;
            width: 162px;
            min-width: 162px;
            aspect-ratio: 16 / 9;
            border-radius: 8px;
            overflow: hidden;
            background: #141414;
            border: 1px solid #232323;
            transition: border-color 0.2s ease;
        }
        .yt-upnext-info {
            flex: 1;
            min-width: 0;
        }
        .yt-upnext-title {
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-size: 0.86rem;
            font-weight: 700;
            line-height: 1.3;
            color: #FFFFFF;
            display: -webkit-box;
            -webkit-line-clamp: 2;
            -webkit-box-orient: vertical;
            overflow: hidden;
            margin-bottom: 3px;
        }
        .yt-upnext-meta {
            font-size: 0.75rem;
            color: var(--text-muted);
            line-height: 1.35;
        }
        .yt-sim-bar-wrap {
            margin-top: 6px;
            margin-bottom: 5px;
        }
        .yt-sim-label {
            font-size: 0.72rem;
            font-weight: 700;
            color: #FFFFFF;
            display: flex;
            justify-content: space-between;
            margin-bottom: 4px;
        }
        .yt-sim-track {
            width: 100%;
            height: 3px;
            background: #282828;
            border-radius: 999px;
            overflow: hidden;
        }
        .yt-sim-fill {
            height: 100%;
            background: var(--red-primary);
            border-radius: 999px;
        }
        .yt-chip-row {
            display: flex;
            flex-wrap: wrap;
            gap: 4px;
            margin-top: 5px;
        }
        .yt-theme-pill {
            font-size: 0.68rem;
            font-weight: 500;
            color: var(--text-silver);
            background: #1B1B1B;
            border: 1px solid #2A2A2A;
            padding: 2px 7px;
            border-radius: 4px;
        }
        .yt-curated-pill {
            font-size: 0.65rem;
            font-weight: 700;
            letter-spacing: 0.04em;
            text-transform: uppercase;
            color: #FFFFFF;
            background: var(--red-soft);
            border: 1px solid var(--red-primary);
            padding: 2px 7px;
            border-radius: 4px;
        }

        /* ---------------- Page Headers & Playlist Panel ---------------- */
        .page-heading {
            border-left: 4px solid var(--red-primary);
            padding-left: 14px;
            margin: 10px 0 18px 0;
        }
        .page-heading-title {
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-size: 1.48rem;
            font-weight: 800;
            letter-spacing: -0.02em;
            color: #FFFFFF;
            line-height: 1.15;
        }
        .page-heading-sub {
            font-size: 0.84rem;
            color: var(--text-muted);
            margin-top: 3px;
        }
        .yt-playlist-hero {
            background: linear-gradient(180deg, rgba(229, 9, 20, 0.16) 0%, #121212 65%);
            border-radius: 14px;
            padding: 18px;
            border: 1px solid #262626;
            margin-bottom: 12px;
        }
        .yt-feed-status {
            font-size: 0.8rem;
            color: var(--text-muted);
            margin: 8px 0 16px 2px;
            letter-spacing: 0.01em;
        }

        /* ---------------- User Profile & Auth Styling ---------------- */
        .user-sidebar-card {
            background-color: #141414;
            border: 1px solid #222222;
            border-radius: 10px;
            padding: 10px 12px;
            margin: 0 0 10px 0;
            display: flex;
            align-items: center;
            gap: 10px;
        }
        .user-sidebar-avatar {
            width: 34px;
            height: 34px;
            border-radius: 50%;
            background: linear-gradient(135deg, #E50914, #800000);
            color: #FFFFFF;
            display: flex;
            align-items: center;
            justify-content: center;
            font-weight: 700;
            font-size: 0.95rem;
            flex-shrink: 0;
        }
        .user-sidebar-details {
            flex: 1;
            min-width: 0;
        }
        .user-sidebar-name {
            font-weight: 700;
            font-size: 0.88rem;
            color: #FFFFFF;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }
        .user-sidebar-sub {
            font-size: 0.70rem;
            color: #8E8E8E;
        }
        .guest-sidebar-card {
            background: linear-gradient(180deg, #161616 0%, #101010 100%);
            border: 1px dashed #333333;
            border-radius: 10px;
            padding: 10px 12px;
            margin: 0 0 10px 0;
        }
        .guest-sidebar-title {
            font-weight: 700;
            font-size: 0.84rem;
            color: #FFFFFF;
        }
        .guest-sidebar-text {
            font-size: 0.72rem;
            color: #8E8E8E;
            margin-top: 2px;
            line-height: 1.35;
        }
        .account-stat-box {
            background-color: #121212;
            border: 1px solid #222222;
            border-radius: 12px;
            padding: 18px 20px;
            text-align: center;
        }
        .account-stat-val {
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-size: 2rem;
            font-weight: 800;
            color: #FFFFFF;
        }
        .account-stat-lbl {
            font-size: 0.78rem;
            color: #8E8E8E;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            margin-top: 4px;
        }
        div[data-testid="stTabs"] button[role="tab"] {
            font-family: 'Plus Jakarta Sans', sans-serif !important;
            font-weight: 600 !important;
            font-size: 0.95rem !important;
            color: #A3A3A3 !important;
        }
        div[data-testid="stTabs"] button[aria-selected="true"] {
            color: #FFFFFF !important;
            border-bottom: 2px solid #E50914 !important;
        }
        a.google-oauth-btn {
            display: flex;
            align-items: center;
            justify-content: center;
            gap: 10px;
            width: 100%;
            height: 44px;
            background-color: #FFFFFF;
            color: #111111 !important;
            border: 1px solid #E5E5E5;
            border-radius: 999px;
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
            font-size: 0.92rem;
            font-weight: 600;
            text-decoration: none !important;
            transition: background-color 0.15s ease, transform 0.12s ease;
            box-sizing: border-box;
        }
        a.google-oauth-btn:hover {
            background-color: #F0F0F0;
            transform: translateY(-1px);
        }
        .auth-or-divider {
            display: flex;
            align-items: center;
            gap: 12px;
            margin: 18px 0 14px 0;
            color: #7A7A7A;
            font-size: 0.78rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
        }
        .yt-row-card {
            display: flex;
            gap: 16px;
            align-items: flex-start;
            margin-bottom: 10px;
        }
        .yt-row-thumb {
            position: relative;
            width: 246px;
            min-width: 246px;
            aspect-ratio: 16 / 9;
            border-radius: 10px;
            overflow: hidden;
            background: #141414;
            border: 1px solid #232323;
            transition: border-color 0.2s ease;
        }
        .auth-or-divider::before,
        .auth-or-divider::after {
            content: "";
            flex: 1;
            height: 1px;
            background: #262626;
        }
        @media (min-width: 768px) {
            div.st-key-yt_mobile_search_screen {
                display: none !important;
            }
        }
        div[data-testid="stAppViewContainer"]:has(div.st-key-yt_mobile_search_screen) header[data-testid="stHeader"],
        div[data-testid="stAppViewContainer"]:has(div.st-key-yt_mobile_search_screen) section[data-testid="stSidebar"] {
            display: none !important;
        }
        div[data-testid="stAppViewContainer"]:has(div.st-key-yt_mobile_search_screen) > div:has(> header[data-testid="stHeader"]) {
            padding-top: 0 !important;
        }
        div[data-testid="stAppViewContainer"]:has(div.st-key-yt_mobile_search_screen) section[data-testid="stMain"] {
            top: 0 !important;
            height: 100dvh !important;
        }
        div.st-key-yt_mob_search_row div[data-testid="stHorizontalBlock"] {
            display: flex !important;
            flex-wrap: nowrap !important;
            gap: 0 !important;
            align-items: center !important;
            padding: 0 0 10px 0 !important;
            border-bottom: 1px solid #1E1E1E !important;
            margin: 0 0 6px 0 !important;
        }
        div.st-key-yt_mob_search_row div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"],
        div.st-key-yt_mob_search_row div[data-testid="stHorizontalBlock"] > div[data-testid="column"] {
            display: flex !important;
            align-items: center !important;
            height: 38px !important;
            min-height: 38px !important;
            max-height: 38px !important;
            padding: 0 !important;
            margin: 0 !important;
        }
        div.st-key-yt_mob_search_row div[data-testid="stHorizontalBlock"] div[data-testid="stVerticalBlockBorderWrapper"],
        div.st-key-yt_mob_search_row div[data-testid="stHorizontalBlock"] div[data-testid="stVerticalBlockBorderWrapper"] > div,
        div.st-key-yt_mob_search_row div[data-testid="stHorizontalBlock"] div[data-testid="stVerticalBlock"],
        div.st-key-yt_mob_search_row div[data-testid="stHorizontalBlock"] div[data-testid="stLayoutWrapper"],
        div.st-key-yt_mob_search_row div[data-testid="stHorizontalBlock"] div.element-container,
        div.st-key-yt_mob_search_row div[data-testid="stHorizontalBlock"] div.stElementContainer,
        div.st-key-yt_mob_search_row div[data-testid="stHorizontalBlock"] div[data-testid="stButton"],
        div.st-key-yt_mob_search_row div[data-testid="stHorizontalBlock"] div.stButton,
        div.st-key-yt_mob_search_row div[data-testid="stHorizontalBlock"] div.stButton > div:has(> button),
        div.st-key-yt_mob_search_row div[data-testid="stHorizontalBlock"] div[data-testid="stTooltipHoverTarget"],
        div.st-key-yt_mob_search_row div[data-testid="stHorizontalBlock"] div[data-testid="tooltipHoverTarget"] {
            margin: 0 !important;
            padding: 0 !important;
            gap: 0 !important;
            width: 100% !important;
            height: 38px !important;
            min-height: 38px !important;
            max-height: 38px !important;
            display: flex !important;
            flex-direction: row !important;
            align-items: center !important;
        }
        div.st-key-yt_mob_search_row div[data-testid="stHorizontalBlock"] div.stButton [data-testid="stTooltipIcon"],
        div.st-key-yt_mob_search_row div[data-testid="stHorizontalBlock"] div.stButton [data-testid="stTooltipIcon"] button {
            display: none !important;
        }
        div.st-key-yt_mob_search_row div[data-testid="stHorizontalBlock"] div.stButton > div:has(> button) > button {
            display: flex !important;
        }
        div.st-key-yt_mob_search_row div[data-testid="stHorizontalBlock"] div[data-testid="stTextInput"] {
            margin: 0 !important;
            padding: 0 !important;
            gap: 0 !important;
            width: 100% !important;
            height: 38px !important;
            min-height: 38px !important;
            max-height: 38px !important;
            display: block !important;
        }
        div.st-key-yt_mob_search_row div[data-testid="stHorizontalBlock"] > div:nth-child(1) {
            flex: 0 0 38px !important;
            width: 38px !important;
            min-width: 38px !important;
            margin-right: 8px !important;
        }
        div.st-key-yt_mob_search_row div[data-testid="stHorizontalBlock"] > div:nth-child(2) {
            flex: 1 1 auto !important;
            width: auto !important;
            min-width: 0 !important;
        }
        div.st-key-yt_mob_search_row div[data-testid="stHorizontalBlock"] > div:nth-child(3) {
            flex: 0 0 34px !important;
            width: 34px !important;
            min-width: 34px !important;
        }
        div.st-key-yt_mob_search_row div[data-testid="stHorizontalBlock"] > div:nth-child(4) {
            flex: 0 0 40px !important;
            width: 40px !important;
            min-width: 40px !important;
            margin-left: 8px !important;
        }
        section[data-testid="stMain"] div.st-key-mob_search_back_btn .stButton > button,
        div.st-key-mob_search_back_btn button {
            width: 38px !important;
            min-width: 38px !important;
            max-width: 38px !important;
            height: 38px !important;
            min-height: 38px !important;
            padding: 0 !important;
            border-radius: 50% !important;
            background-color: transparent !important;
            border: none !important;
            font-size: 0 !important;
            color: transparent !important;
            background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%23FFFFFF' stroke-width='2.2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cline x1='19' y1='12' x2='5' y2='12'/%3E%3Cpolyline points='12 19 5 12 12 5'/%3E%3C/svg%3E") !important;
            background-repeat: no-repeat !important;
            background-position: center !important;
            background-size: 20px 20px !important;
        }
        div.st-key-mob_search_back_btn button *,
        div.st-key-mob_search_clear_input_btn button *,
        div.st-key-mob_search_submit_btn button * {
            display: none !important;
        }
        section[data-testid="stMain"] div.st-key-mob_search_clear_input_btn .stButton > button,
        div.st-key-mob_search_clear_input_btn button {
            width: 34px !important;
            min-width: 34px !important;
            max-width: 34px !important;
            height: 38px !important;
            min-height: 38px !important;
            padding: 0 !important;
            margin: 0 !important;
            border-radius: 0 999px 999px 0 !important;
            background-color: #222222 !important;
            border: 1px solid #303030 !important;
            border-left: none !important;
            font-size: 0 !important;
            color: transparent !important;
            background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%23AAAAAA' stroke-width='2.1' stroke-linecap='round' stroke-linejoin='round'%3E%3Cline x1='18' y1='6' x2='6' y2='18'/%3E%3Cline x1='6' y1='6' x2='18' y2='18'/%3E%3C/svg%3E") !important;
            background-repeat: no-repeat !important;
            background-position: center !important;
            background-size: 16px 16px !important;
            box-shadow: none !important;
        }
        section[data-testid="stMain"] div.st-key-mob_search_clear_input_btn .stButton > button:hover,
        div.st-key-mob_search_clear_input_btn button:hover {
            background-color: #2A2A2A !important;
            background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%23FFFFFF' stroke-width='2.2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cline x1='18' y1='6' x2='6' y2='18'/%3E%3Cline x1='6' y1='6' x2='18' y2='18'/%3E%3C/svg%3E") !important;
        }
        section[data-testid="stMain"] div.st-key-mob_search_submit_btn .stButton > button,
        div.st-key-mob_search_submit_btn button {
            width: 40px !important;
            min-width: 40px !important;
            max-width: 40px !important;
            height: 38px !important;
            min-height: 38px !important;
            padding: 0 !important;
            border-radius: 50% !important;
            background-color: #222222 !important;
            border: 1px solid #333333 !important;
            font-size: 0 !important;
            color: transparent !important;
            background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%23FFFFFF' stroke-width='2.1' stroke-linecap='round' stroke-linejoin='round'%3E%3Ccircle cx='11' cy='11' r='7'/%3E%3Cpath d='M20 20l-4.2-4.2'/%3E%3C/svg%3E") !important;
            background-repeat: no-repeat !important;
            background-position: center !important;
            background-size: 18px 18px !important;
        }
        div.st-key-mobile_search_input [data-testid="stWidgetLabel"],
        div.st-key-mobile_search_input [data-testid="InputInstructions"] {
            display: none !important;
        }
        div.st-key-mobile_search_input div[data-testid="stTextInputRootElement"],
        div.st-key-mobile_search_input div[data-baseweb="input"],
        div.st-key-mobile_search_input div[data-baseweb="base-input"] {
            background-color: transparent !important;
            border: 0 !important;
            border-width: 0 !important;
            border-style: none !important;
            box-shadow: none !important;
            outline: none !important;
            padding: 0 !important;
            margin: 0 !important;
            width: 100% !important;
            height: 38px !important;
            min-height: 38px !important;
            max-height: 38px !important;
        }
        div.st-key-mobile_search_input input {
            background-color: #222222 !important;
            border: 1px solid #303030 !important;
            border-right: none !important;
            border-radius: 999px 0 0 999px !important;
            height: 38px !important;
            min-height: 38px !important;
            max-height: 38px !important;
            padding: 0 8px 0 16px !important;
            margin: 0 !important;
            font-size: 0.94rem !important;
            color: #FFFFFF !important;
            box-sizing: border-box !important;
        }
        div.st-key-mobile_search_input input:focus {
            border-color: #303030 !important;
            box-shadow: none !important;
            outline: none !important;
        }
        div[class*="st-key-yt_mob_hist_row_"] div[data-testid="stHorizontalBlock"] {
            display: flex !important;
            flex-wrap: nowrap !important;
            align-items: center !important;
            gap: 8px !important;
            margin: 0 !important;
        }
        div[class*="st-key-yt_mob_hist_row_"] div[data-testid="stHorizontalBlock"] > div:nth-child(1) {
            flex: 1 1 auto !important;
            width: auto !important;
            min-width: 0 !important;
        }
        div[class*="st-key-yt_mob_hist_row_"] div[data-testid="stHorizontalBlock"] > div:nth-child(2) {
            flex: 0 0 84px !important;
            width: 84px !important;
            min-width: 84px !important;
            display: flex !important;
            justify-content: flex-end !important;
            align-items: center !important;
        }
        div[class*="st-key-yt_mob_hist_row_"] .stButton > button {
            justify-content: flex-start !important;
            text-align: left !important;
            background-color: transparent !important;
            border: none !important;
            border-radius: 8px !important;
            padding: 0.55rem 0.4rem !important;
            font-size: 0.95rem !important;
            font-weight: 500 !important;
            color: #F1F1F1 !important;
            min-height: 44px !important;
        }
        div[class*="st-key-yt_mob_hist_row_"] .stButton > button > div,
        div[class*="st-key-yt_mob_hist_row_"] .stButton > button p {
            width: 100% !important;
            text-align: left !important;
            justify-content: flex-start !important;
            margin: 0 !important;
        }
        div[class*="st-key-yt_mob_hist_row_"] .stButton > button:hover {
            background-color: #161616 !important;
        }
        .yt-mob-hist-right {
            display: flex;
            align-items: center;
            justify-content: flex-end;
            gap: 10px;
            width: 100%;
        }
        .yt-mob-hist-thumb {
            width: 50px;
            height: 29px;
            border-radius: 4px;
            object-fit: cover;
            background: #181818;
            flex-shrink: 0;
        }

        /* ---------------- Mobile / Android Responsive Layout (<= 767px) ---------------- */
        @media (max-width: 767px) {
            section[data-testid="stMain"] [data-testid="stMainBlockContainer"],
            .block-container {
                padding: 2.25rem 0.9rem 2.5rem 0.9rem !important;
                max-width: 100% !important;
            }
            div[data-testid="stAppViewContainer"]:has(div.st-key-yt_topbar) > div:has(> header[data-testid="stHeader"]) {
                position: relative !important;
                flex: 1 1 100% !important;
                width: 100% !important;
                max-width: 100vw !important;
                min-width: 0 !important;
                padding-top: 0 !important;
                height: 100dvh !important;
            }
            div[data-testid="stAppViewContainer"]:has(div.st-key-yt_topbar) section[data-testid="stMain"] {
                position: absolute !important;
                top: 62px !important;
                left: 0 !important;
                right: 0 !important;
                bottom: 0 !important;
                height: calc(100dvh - 62px) !important;
            }
            div[data-testid="stAppViewContainer"]:has(div.st-key-yt_mobile_search_screen) section[data-testid="stMain"] [data-testid="stMainBlockContainer"],
            div[data-testid="stAppViewContainer"]:has(div.st-key-yt_mobile_search_screen) .block-container {
                padding: 1rem 0.8rem 2rem 0.8rem !important;
            }
            section[data-testid="stSidebar"][data-collapsed="true"] {
                display: none !important;
            }
            section[data-testid="stSidebar"][data-collapsed="false"] {
                position: fixed !important;
                top: 60px !important;
                left: 0 !important;
                margin-top: 0 !important;
                height: calc(100dvh - 60px) !important;
                width: 48vw !important;
                min-width: 0 !important;
                max-width: 50vw !important;
                flex: 0 0 48vw !important;
                z-index: 1000004 !important;
                box-shadow: 8px 0 32px rgba(0, 0, 0, 0.85) !important;
            }
            section[data-testid="stSidebar"][data-collapsed="false"] > div:first-child,
            section[data-testid="stSidebar"][data-collapsed="false"] div[data-testid="stSidebarContent"] {
                width: 100% !important;
                min-width: 0 !important;
                max-width: 100% !important;
                padding-left: 0.55rem !important;
                padding-right: 0.55rem !important;
            }
            section[data-testid="stSidebar"][data-collapsed="false"] .stButton > button {
                padding: 0.4rem 0.55rem !important;
                font-size: 0.8rem !important;
            }
            section[data-testid="stSidebar"][data-collapsed="false"] div[data-testid="stExpander"] summary {
                padding: 0.45rem 0.6rem !important;
                font-size: 0.82rem !important;
            }
            section[data-testid="stSidebar"][data-collapsed="false"] div[data-testid="stExpanderDetails"] {
                padding: 0.55rem 0.45rem 0.5rem 0.45rem !important;
            }
            section[data-testid="stMain"] {
                width: 100% !important;
                max-width: 100vw !important;
                min-width: 0 !important;
            }
            [data-testid="stExpandSidebarButton"],
            div[data-testid="stSidebarCollapseButton"] {
                top: 13px !important;
                left: 12px !important;
            }
            div.st-key-yt_topbar {
                height: 60px !important;
                min-height: 60px !important;
                max-height: 60px !important;
                overflow: hidden !important;
                padding: 0 12px !important;
            }
            div.st-key-yt_topbar div[data-testid="stHorizontalBlock"] {
                flex-wrap: nowrap !important;
                align-items: center !important;
            }
            div.st-key-yt_topbar div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"]:nth-child(1),
            div.st-key-yt_topbar div[data-testid="stHorizontalBlock"] > div[data-testid="column"]:nth-child(1) {
                flex: 1 1 auto !important;
                width: auto !important;
                min-width: 0 !important;
            }
            div.st-key-yt_topbar div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"]:nth-child(2),
            div.st-key-yt_topbar div[data-testid="stHorizontalBlock"] > div[data-testid="column"]:nth-child(2),
            div.st-key-yt_topbar div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"]:nth-child(3),
            div.st-key-yt_topbar div[data-testid="stHorizontalBlock"] > div[data-testid="column"]:nth-child(3),
            div.st-key-yt_topbar div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"]:nth-child(4),
            div.st-key-yt_topbar div[data-testid="stHorizontalBlock"] > div[data-testid="column"]:nth-child(4),
            div.st-key-yt_topbar div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"]:nth-child(5),
            div.st-key-yt_topbar div[data-testid="stHorizontalBlock"] > div[data-testid="column"]:nth-child(5) {
                display: none !important;
            }
            div.st-key-yt_topbar div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"]:nth-child(6),
            div.st-key-yt_topbar div[data-testid="stHorizontalBlock"] > div[data-testid="column"]:nth-child(6) {
                display: flex !important;
                flex: 0 0 36px !important;
                width: 36px !important;
                min-width: 36px !important;
                justify-content: flex-end !important;
            }
            div.st-key-yt_topbar div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"]:nth-child(7),
            div.st-key-yt_topbar div[data-testid="stHorizontalBlock"] > div[data-testid="column"]:nth-child(7) {
                flex: 0 0 40px !important;
                width: 40px !important;
                min-width: 40px !important;
                padding-left: 6px !important;
                justify-content: flex-end !important;
            }
            div.st-key-yt_topbar div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"]:nth-child(8),
            div.st-key-yt_topbar div[data-testid="stHorizontalBlock"] > div[data-testid="column"]:nth-child(8) {
                flex: 0 0 40px !important;
                width: 40px !important;
                min-width: 40px !important;
                padding-left: 6px !important;
                justify-content: flex-end !important;
            }
            .topbar-brand {
                height: 36px !important;
                padding-left: 42px !important;
                font-size: 1.15rem !important;
            }
            section[data-testid="stMain"] div.st-key-top_back_btn .stButton > button,
            section[data-testid="stMain"] div.st-key-top_fwd_btn .stButton > button,
            div.st-key-top_back_btn button,
            div.st-key-top_fwd_btn button {
                width: 34px !important;
                min-width: 34px !important;
                max-width: 34px !important;
                height: 34px !important;
                min-height: 34px !important;
            }
            div.st-key-yt_category_bar div[data-testid="stHorizontalBlock"] {
                display: flex !important;
                flex-direction: row !important;
                flex-wrap: nowrap !important;
                overflow-x: auto !important;
                overflow-y: hidden !important;
                gap: 8px !important;
                padding: 2px 0 8px 0 !important;
                -webkit-overflow-scrolling: touch !important;
                scrollbar-width: none !important;
            }
            div.st-key-yt_category_bar div[data-testid="stHorizontalBlock"]::-webkit-scrollbar {
                display: none !important;
            }
            div.st-key-yt_category_bar div[data-testid="stHorizontalBlock"] > div {
                flex: 0 0 auto !important;
                width: auto !important;
                min-width: fit-content !important;
            }
            div.st-key-yt_category_bar .stButton > button {
                width: auto !important;
                padding: 0.34rem 0.88rem !important;
                min-height: 34px !important;
                border-radius: 10px !important;
                font-size: 0.84rem !important;
                white-space: nowrap !important;
            }
            div[class*="st-key-yt_grid_"] .yt-card {
                margin-bottom: 18px !important;
            }
            div[class*="st-key-yt_grid_"] .yt-thumb-box,
            .yt-player-stage {
                width: calc(100% + 1.8rem) !important;
                margin-left: -0.9rem !important;
                margin-right: -0.9rem !important;
                border-radius: 0 !important;
                border-left: none !important;
                border-right: none !important;
            }
            div[class*="st-key-yt_grid_"] .yt-video-title {
                min-height: 0 !important;
                font-size: 0.97rem !important;
                line-height: 1.32 !important;
            }
            div[class*="st-key-yt_grid_"] div.stButton {
                display: none !important;
            }
            div.st-key-yt_watch_actions div[data-testid="stHorizontalBlock"] {
                display: flex !important;
                flex-wrap: wrap !important;
                gap: 8px !important;
            }
            div.st-key-yt_watch_actions div[data-testid="stHorizontalBlock"] > div:nth-child(1) {
                flex: 1 1 100% !important;
                width: 100% !important;
                min-width: 100% !important;
            }
            div.st-key-yt_watch_actions div[data-testid="stHorizontalBlock"] > div:nth-child(n+2) {
                flex: 1 1 0% !important;
                width: auto !important;
                min-width: 0 !important;
            }
            div.st-key-yt_home_pagination div[data-testid="stHorizontalBlock"] {
                display: flex !important;
                flex-wrap: wrap !important;
                gap: 6px !important;
                align-items: center !important;
            }
            div.st-key-yt_home_pagination div[data-testid="stHorizontalBlock"] > div {
                flex: 1 1 30% !important;
                width: auto !important;
                min-width: 72px !important;
            }
            .yt-row-card {
                flex-direction: column !important;
                gap: 10px !important;
            }
            .yt-row-thumb {
                width: calc(100% + 1.8rem) !important;
                min-width: 0 !important;
                margin-left: -0.9rem !important;
                margin-right: -0.9rem !important;
                border-radius: 0 !important;
                border-left: none !important;
                border-right: none !important;
            }
            .yt-upnext-thumb {
                width: 124px !important;
                min-width: 124px !important;
            }
            .yt-watch-title {
                font-size: 1.15rem !important;
            }
            .yt-channel-bar {
                flex-wrap: wrap !important;
            }
            .page-heading-title {
                font-size: 1.22rem !important;
            }
            .account-stat-box {
                padding: 12px 10px !important;
            }
            .account-stat-val {
                font-size: 1.5rem !important;
            }
            section[data-testid="stMain"] .stButton > button,
            .main .stButton > button {
                white-space: normal !important;
            }
        }
        @media (max-width: 400px) {
            .yt-upnext-card {
                flex-direction: column !important;
            }
            .yt-upnext-thumb {
                width: 100% !important;
                min-width: 0 !important;
            }
        }
        </style>
        """
    compact_css = "\n".join(line.strip() for line in css.splitlines() if line.strip())
    st.markdown(compact_css, unsafe_allow_html=True)


# ---------------------------- Cached Engine ----------------------------
@st.cache_resource(show_spinner="Loading TEDTalks catalog...")
def load_engine() -> TEDTalkRecommender:
    auth.init_db()
    cols = list(UI_COLUMNS)
    if not (VECTORIZER_PATH.exists() and MATRIX_PATH.exists()):
        cols.append("combined_text")

    engine = TEDTalkRecommender(usecols=cols, allow_fallback_fit=True)
    df = engine.df

    text_cols = [
        "talk__name",
        "speaker__name",
        "speaker__who_he_is",
        "talk__description",
        "talks__tags",
        "event",
        "url__webpage",
        "url__photo__talk",
        "url__photo__speaker",
        "transcript",
    ]
    for col in text_cols:
        if col not in df.columns:
            df[col] = ""
        df[col] = df[col].fillna("").astype(str).str.strip()

    df["view_count_num"] = pd.to_numeric(df.get("view_count", 0), errors="coerce").fillna(0).astype(int)
    df["duration_num"] = pd.to_numeric(df.get("duration", 0), errors="coerce").fillna(0).astype(int)

    rec_years = (
        pd.to_datetime(df["recording_date"], errors="coerce").dt.year
        if "recording_date" in df.columns
        else pd.Series(np.nan, index=df.index)
    )
    pub_years = (
        pd.to_datetime(df["published_timestamp"], errors="coerce").dt.year
        if "published_timestamp" in df.columns
        else pd.Series(np.nan, index=df.index)
    )
    df["year_num"] = rec_years.fillna(pub_years).fillna(0).astype(int)

    parsed_tags_list = [parse_tags(raw) for raw in df["talks__tags"]]
    df["parsed_tags"] = parsed_tags_list
    df["tags_display"] = [", ".join(t[:5]) for t in parsed_tags_list]

    df["category_blob"] = (
        df["talks__tags"] + " " + df["talk__name"] + " " + df["talk__description"]
    ).str.lower()

    return engine


@st.cache_data(show_spinner=False, max_entries=128)
def cached_search_talks(_engine: TEDTalkRecommender, query: str) -> list[tuple[int, float]]:
    """Cache hybrid TF-IDF + lexical search results across UI reruns."""
    return _engine.search_talks(query, limit=len(_engine.df))


# ---------------------------- HTML & Formatting Helpers ----------------------------
def render_html(markup: str) -> None:
    """Render raw HTML safely without CommonMark indented-code-block leakage."""
    compact = "".join(line.strip() for line in markup.splitlines() if line.strip())
    st.markdown(compact, unsafe_allow_html=True)


def build_ted_embed_url(webpage_url: str) -> str:
    """Convert a TED talk webpage URL into its embeddable iframe player URL."""
    raw = str(webpage_url or "").strip()
    if not raw.startswith("http"):
        return ""
    parsed = urlparse(raw)
    path = parsed.path.strip("/")
    if not path.startswith("talks/"):
        return ""
    return f"https://embed.ted.com/{path}"


def safe_text(value, fallback: str = "Not available") -> str:
    text = str(value or "").strip()
    return text if text else fallback


def truncate_text(text: str, max_chars: int = 120) -> str:
    cleaned = re.sub(r"\s+", " ", str(text or "")).strip()
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[: max_chars - 1].rstrip() + "..."


def format_timestamp(seconds_val) -> str:
    try:
        seconds = int(float(seconds_val))
        if seconds <= 0:
            return "TED"
        mins, secs = divmod(seconds, 60)
        if mins >= 60:
            hrs, rem_mins = divmod(mins, 60)
            return f"{hrs}:{rem_mins:02d}:{secs:02d}"
        return f"{mins}:{secs:02d}"
    except (ValueError, TypeError):
        return "TED"


def format_views(views_val) -> str:
    try:
        views = int(float(views_val))
    except (ValueError, TypeError):
        views = 0
    if views >= 1_000_000:
        return f"{views / 1_000_000:.1f}M views"
    if views >= 1_000:
        return f"{views / 1_000:.0f}K views"
    return f"{views:,} views"


def speaker_avatar_html(speaker: str, photo_url: str, show_thumbnails: bool = True) -> str:
    if show_thumbnails and photo_url.startswith("http"):
        return (
            f'<img class="yt-avatar" src="{html.escape(photo_url)}" alt="{html.escape(speaker)}" loading="lazy" '
            f'referrerpolicy="no-referrer" onerror="this.onerror=null; this.style.display=\'none\';" />'
        )
    parts = [p for p in re.split(r"\s+", speaker.strip()) if p]
    initials = "".join(p[0].upper() for p in parts[:2]) if parts else "TD"
    return f'<span class="yt-avatar-fallback">{html.escape(initials)}</span>'


# ---------------------------- Session State & URL Routing ----------------------------
def _parse_int_list(raw: str | None, max_len: int, catalog_size: int) -> list[int]:
    if not raw:
        return []
    out: list[int] = []
    for part in str(raw).split(","):
        part = part.strip()
        if part.isdigit():
            val = int(part)
            if 0 <= val < catalog_size and val not in out:
                out.append(val)
                if len(out) >= max_len:
                    break
    return out


def _active_filter_params(min_year: int | None = None, max_year: int | None = None) -> dict[str, str]:
    """Collect non-default feed filter parameters for URL synchronization."""
    out: dict[str, str] = {}
    dur = st.session_state.get("duration_filter", "Any duration")
    if dur != "Any duration":
        out["dur"] = dur
    mv = st.session_state.get("min_views_label", "All talks")
    if mv != "All talks":
        out["mv"] = mv
    yr = st.session_state.get("year_range")
    if yr and len(yr) == 2:
        lo, hi = int(yr[0]), int(yr[1])
        if min_year is None or max_year is None or lo > min_year or hi < max_year:
            out["yr"] = f"{lo}-{hi}"
    sort_val = st.session_state.get("sort_by", "Most viewed")
    if sort_val != "Most viewed":
        out["sort"] = sort_val
    if not bool(st.session_state.get("show_thumbnails", True)):
        out["thumbs"] = "0"
    return out


def get_active_filter_labels(min_year: int, max_year: int) -> list[str]:
    """Return human-readable labels for currently active sidebar feed filters."""
    labels: list[str] = []
    dur = st.session_state.get("duration_filter", "Any duration")
    if dur != "Any duration":
        labels.append(dur)
    mv = st.session_state.get("min_views_label", "All talks")
    if mv != "All talks":
        labels.append(mv)
    yr = st.session_state.get("year_range", (min_year, max_year))
    if yr and (int(yr[0]) > min_year or int(yr[1]) < max_year):
        labels.append(f"{int(yr[0])}-{int(yr[1])}")
    sort_val = st.session_state.get("sort_by", "Most viewed")
    if sort_val != "Most viewed":
        labels.append(f"Sort: {sort_val}")
    if not bool(st.session_state.get("show_thumbnails", True)):
        labels.append("Thumbnails off")
    return labels


def get_google_oauth_config() -> tuple[str, str, str]:
    """Load Google OAuth2 client_id, client_secret, and redirect_uri from st.secrets or env."""
    client_id = ""
    client_secret = ""
    redirect_uri = ""
    try:
        cfg = st.secrets.get("google_oauth", {})
        if cfg:
            cid = str(cfg.get("client_id", "") or "").strip()
            csec = str(cfg.get("client_secret", "") or "").strip()
            ruri = str(cfg.get("redirect_uri", "") or "").strip()
            if cid and "YOUR_GOOGLE_" not in cid:
                client_id = cid
            if csec and "YOUR_GOOGLE_" not in csec:
                client_secret = csec
            if ruri:
                redirect_uri = ruri
    except Exception:
        pass
    client_id = client_id or os.environ.get("GOOGLE_CLIENT_ID", "").strip()
    client_secret = client_secret or os.environ.get("GOOGLE_CLIENT_SECRET", "").strip()
    redirect_uri = redirect_uri or os.environ.get("GOOGLE_REDIRECT_URI", "http://localhost:8501").strip()
    if "YOUR_GOOGLE_" in client_id or "YOUR_GOOGLE_" in client_secret:
        return "", "", redirect_uri
    return client_id, client_secret, redirect_uri


def build_watch_href(index: int) -> str:
    """Build a direct URL to open a talk on the Watch page while preserving session lists."""
    params: dict[str, str] = {"watch": str(int(index))}
    tok = st.session_state.get("session_token")
    if tok:
        params["sid"] = str(tok)
    from_page = st.session_state.get("active_page", "Home")
    if from_page in {"Home", "Trending", "Watch", "Watch Later", "Library", "Search", "Account"}:
        params["from"] = from_page
    if from_page == "Search":
        q_raw = st.session_state.get("search_query", "").strip()
        if q_raw:
            params["q"] = q_raw
    saved = st.session_state.get("saved_talks", [])
    if saved:
        params["wl"] = ",".join(str(i) for i in saved[:30])
    hist = st.session_state.get("history", [])
    if hist:
        params["h"] = ",".join(str(i) for i in hist[:12])
    cat = st.session_state.get("category_choice", "All")
    if cat and cat != "All":
        params["cat"] = cat
    params.update(
        _active_filter_params(
            st.session_state.get("_min_year"),
            st.session_state.get("_max_year"),
        )
    )
    return "?" + urlencode(params)


def sync_query_params() -> None:
    """Keep browser URL query parameters synchronized with session navigation state."""
    page = st.session_state.get("active_page", "Home")
    sel = st.session_state.get("selected_talk")

    tok = st.session_state.get("session_token")
    if tok:
        st.query_params["sid"] = str(tok)
    elif "sid" in st.query_params:
        del st.query_params["sid"]

    if page == "Watch" and sel is not None:
        st.query_params["watch"] = str(int(sel))
        if "page" in st.query_params:
            del st.query_params["page"]
    else:
        if "watch" in st.query_params:
            del st.query_params["watch"]
        if page != "Home":
            st.query_params["page"] = page
        elif "page" in st.query_params:
            del st.query_params["page"]

    q_raw = st.session_state.get("search_query", "").strip()
    if page == "Search" and q_raw:
        st.query_params["q"] = q_raw
    elif "q" in st.query_params:
        del st.query_params["q"]

    saved = st.session_state.get("saved_talks", [])
    if saved:
        st.query_params["wl"] = ",".join(str(i) for i in saved[:30])
    elif "wl" in st.query_params:
        del st.query_params["wl"]

    hist = st.session_state.get("history", [])
    if hist:
        st.query_params["h"] = ",".join(str(i) for i in hist[:12])
    elif "h" in st.query_params:
        del st.query_params["h"]

    cat = st.session_state.get("category_choice", "All")
    if cat and cat != "All":
        st.query_params["cat"] = cat
    elif "cat" in st.query_params:
        del st.query_params["cat"]

    flt_params = _active_filter_params(
        st.session_state.get("_min_year"),
        st.session_state.get("_max_year"),
    )
    for k in ("dur", "mv", "yr", "sort", "thumbs"):
        if k in flt_params:
            st.query_params[k] = flt_params[k]
        elif k in st.query_params:
            del st.query_params[k]


def _sync_user_lists(user_id: int) -> None:
    """Load persisted SQLite Watch Later and watch history for the signed-in user."""
    db_saved = auth.get_user_saved_talks(user_id)
    db_hist = auth.get_user_history(user_id)

    current_saved = st.session_state.get("saved_talks", [])
    for idx in reversed(current_saved):
        if idx not in db_saved:
            auth.add_user_saved_talk(user_id, idx)

    current_hist = st.session_state.get("history", [])
    for idx in reversed(current_hist):
        if idx not in db_hist:
            auth.record_user_view(user_id, idx)

    st.session_state["saved_talks"] = list(dict.fromkeys(current_saved + db_saved))
    st.session_state["history"] = list(dict.fromkeys(current_hist + db_hist))[:20]


def _restore_user_from_token(token: str) -> bool:
    """Restore an authenticated user session from a URL session token."""
    user_obj = auth.get_user_by_session(token)
    if not user_obj or user_obj.get("id", 0) <= 0:
        return False
    st.session_state["auth_user"] = user_obj
    st.session_state["is_authenticated"] = True
    st.session_state["session_token"] = token
    _sync_user_lists(user_obj["id"])
    return True


def init_state(min_year: int, max_year: int, catalog_size: int) -> None:
    defaults = {
        "active_page": "Auth",  # Auth | Home | Trending | Watch | Watch Later | Library | Search | Account
        "auth_user": None,
        "is_authenticated": False,
        "session_token": None,
        "selected_talk": None,
        "saved_talks": [],
        "history": [],
        "home_page": 1,
        "search_page": 1,
        "home_page_size_label": "24 per page",
        "home_pg_jump": 1,
        "last_filter_sig": None,
        "search_query": "",
        "search_history": [],
        "mobile_search_open": False,
        "mobile_search_input": "",
        "category_choice": "All",
        "duration_filter": "Any duration",
        "min_views_label": "All talks",
        "sort_by": "Most viewed",
        "year_range": (min_year, max_year),
        "show_thumbnails": True,
        "nav_stack": [],
        "nav_idx": -1,
        "_nav_jumping": False,
        "_min_year": min_year,
        "_max_year": max_year,
        "_qp_bootstrapped": False,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val

    # Handle Google OAuth2 callback query params if present
    qp = st.query_params
    oauth_err = qp.get("error")
    oauth_code = qp.get("code")
    oauth_state = qp.get("state")
    if oauth_err:
        for k in ("error", "state", "code", "scope", "authuser", "prompt"):
            if k in st.query_params:
                del st.query_params[k]
        st.session_state.pop("_google_auth_url", None)
        st.session_state["oauth_error"] = f"Google sign-in was cancelled or denied ({oauth_err})."
        st.session_state["active_page"] = "Auth"
    elif oauth_code and oauth_state:
        for k in ("code", "state", "scope", "authuser", "prompt"):
            if k in st.query_params:
                del st.query_params[k]
        st.session_state.pop("_google_auth_url", None)
        cid, csec, ruri = get_google_oauth_config()
        if not (cid and csec):
            st.session_state["oauth_error"] = (
                "Google OAuth2 credentials are missing. Add `client_id` and `client_secret` under `[google_oauth]` in `.streamlit/secrets.toml`."
            )
            st.session_state["active_page"] = "Auth"
        else:
            ok, msg, user_obj = auth.exchange_google_code(str(oauth_code), str(oauth_state), cid, csec, ruri)
            if ok and user_obj:
                login_user(user_obj)
                st.session_state["oauth_toast"] = msg
            else:
                st.session_state["oauth_error"] = msg
                st.session_state["active_page"] = "Auth"

    if not st.session_state["_qp_bootstrapped"]:
        qp = st.query_params
        wl_parsed = _parse_int_list(qp.get("wl"), 30, catalog_size)
        if wl_parsed and st.session_state.get("is_authenticated"):
            st.session_state["saved_talks"] = wl_parsed
        h_parsed = _parse_int_list(qp.get("h"), 12, catalog_size)
        if h_parsed and st.session_state.get("is_authenticated"):
            st.session_state["history"] = h_parsed
        cat_qp = qp.get("cat")
        if cat_qp in CATEGORIES:
            st.session_state["category_choice"] = cat_qp
        dur_qp = qp.get("dur")
        if dur_qp in DURATION_OPTIONS:
            st.session_state["duration_filter"] = dur_qp
        mv_qp = qp.get("mv")
        if mv_qp in MIN_VIEWS_MAP:
            st.session_state["min_views_label"] = mv_qp
        yr_qp = qp.get("yr")
        if yr_qp and "-" in str(yr_qp):
            parts = str(yr_qp).split("-", 1)
            if parts[0].strip().isdigit() and parts[1].strip().isdigit():
                lo = max(min_year, min(max_year, int(parts[0].strip())))
                hi = max(lo, min(max_year, int(parts[1].strip())))
                st.session_state["year_range"] = (lo, hi)
        sort_qp = qp.get("sort")
        if sort_qp in SORT_OPTIONS:
            st.session_state["sort_by"] = sort_qp
        if qp.get("thumbs") == "0":
            st.session_state["show_thumbnails"] = False
        q_qp = qp.get("q")
        if q_qp and not st.session_state.get("search_query"):
            st.session_state["search_query"] = str(q_qp)

        sid_qp = qp.get("sid")
        if sid_qp and not st.session_state.get("is_authenticated"):
            _restore_user_from_token(str(sid_qp).strip())

        if st.session_state.get("is_authenticated"):
            watch_qp = qp.get("watch")
            if watch_qp is not None and str(watch_qp).strip().isdigit():
                w_idx = int(str(watch_qp).strip())
                if 0 <= w_idx < catalog_size:
                    st.session_state["selected_talk"] = w_idx
                    st.session_state["active_page"] = "Watch"
                    hist = [i for i in st.session_state["history"] if i != w_idx]
                    st.session_state["history"] = [w_idx] + hist[:11]
                    cur_user = st.session_state.get("auth_user")
                    if cur_user and cur_user.get("id", 0) > 0:
                        auth.record_user_view(cur_user["id"], w_idx)
                    from_qp = qp.get("from")
                    if from_qp in {"Home", "Trending", "Watch", "Watch Later", "Library", "Search", "Account"}:
                        cat_cur = st.session_state.get("category_choice", "All")
                        q_cur = st.session_state.get("search_query", "")
                        st.session_state["nav_stack"] = [
                            (from_qp, None, cat_cur, q_cur, 1),
                            ("Watch", w_idx, cat_cur, q_cur, 1),
                        ]
                        st.session_state["nav_idx"] = 1
                        st.session_state["_nav_jumping"] = True
            else:
                page_qp = qp.get("page")
                if page_qp in {"Home", "Trending", "Watch", "Watch Later", "Library", "Search", "Account"}:
                    st.session_state["active_page"] = page_qp
                elif st.session_state.get("active_page") == "Auth":
                    st.session_state["active_page"] = "Home"
        else:
            st.session_state["active_page"] = "Auth"

        st.session_state["_qp_bootstrapped"] = True


def _current_nav_snap() -> tuple:
    return (
        st.session_state.get("active_page", "Home"),
        st.session_state.get("selected_talk"),
        st.session_state.get("category_choice", "All"),
        st.session_state.get("search_query", ""),
        int(st.session_state.get("home_page", 1)),
    )


def _apply_nav_snap(snap: tuple) -> None:
    page, sel, cat, q, pg = snap
    st.session_state["active_page"] = page
    st.session_state["selected_talk"] = sel
    st.session_state["category_choice"] = cat
    st.session_state["search_query"] = q
    st.session_state["home_page"] = pg
    st.session_state["home_pg_jump"] = pg


def _purge_search_from_nav_stack() -> None:
    """Remove Search snapshots and cleared search text so Back/Forward cannot restore them."""
    stack = list(st.session_state.get("nav_stack", []))
    cleaned: list[tuple] = []
    for page, sel, cat, _q, pg in stack:
        if page == "Search":
            continue
        item = (page, sel, cat, "", pg)
        if not cleaned or cleaned[-1] != item:
            cleaned.append(item)
    st.session_state["nav_stack"] = cleaned
    st.session_state["nav_idx"] = len(cleaned) - 1 if cleaned else -1


def record_nav_step() -> None:
    if st.session_state.pop("_nav_jumping", False):
        return
    snap = _current_nav_snap()
    stack = list(st.session_state.get("nav_stack", []))
    idx = int(st.session_state.get("nav_idx", -1))
    if not stack or idx < 0 or idx >= len(stack):
        st.session_state["nav_stack"] = [snap]
        st.session_state["nav_idx"] = 0
    elif stack[idx] != snap:
        stack = stack[: idx + 1] + [snap]
        if len(stack) > 50:
            stack = stack[-50:]
        st.session_state["nav_stack"] = stack
        st.session_state["nav_idx"] = len(stack) - 1


def nav_go_back() -> None:
    stack = st.session_state.get("nav_stack", [])
    idx = int(st.session_state.get("nav_idx", 0))
    if idx > 0:
        idx -= 1
        st.session_state["nav_idx"] = idx
        _apply_nav_snap(stack[idx])
        st.session_state["_nav_jumping"] = True
        sync_query_params()


def nav_go_forward() -> None:
    stack = st.session_state.get("nav_stack", [])
    idx = int(st.session_state.get("nav_idx", 0))
    if 0 <= idx < len(stack) - 1:
        idx += 1
        st.session_state["nav_idx"] = idx
        _apply_nav_snap(stack[idx])
        st.session_state["_nav_jumping"] = True
        sync_query_params()


def _schedule_sidebar_close(delay_ms: int = 50) -> None:
    """Schedule a one-time automatic collapse of the sidebar on the next render."""
    st.session_state["_auto_close_sidebar_task"] = (secrets.token_hex(6), max(0, int(delay_ms)))


def login_user(user_dict: dict) -> None:
    st.session_state["auth_user"] = user_dict
    st.session_state["is_authenticated"] = True
    st.session_state["session_token"] = auth.create_session_token(int(user_dict["id"]))
    st.session_state.pop("_google_auth_url", None)

    _sync_user_lists(user_dict["id"])

    st.session_state["active_page"] = "Home"
    st.session_state["nav_stack"] = []
    st.session_state["nav_idx"] = -1
    st.session_state["_nav_jumping"] = False
    _schedule_sidebar_close(2000)
    sync_query_params()


def logout_user() -> None:
    auth.delete_session_token(st.session_state.get("session_token"))
    st.session_state["session_token"] = None
    st.session_state["auth_user"] = None
    st.session_state["is_authenticated"] = False
    st.session_state.pop("_google_auth_url", None)
    st.session_state["saved_talks"] = []
    st.session_state["history"] = []
    st.session_state["nav_stack"] = []
    st.session_state["nav_idx"] = -1
    st.session_state["_nav_jumping"] = False
    st.session_state["active_page"] = "Auth"
    st.query_params.clear()
    st.toast("Signed out successfully.")


def go_to_page(page: str, close_sidebar: bool = False) -> None:
    st.session_state["active_page"] = page
    if close_sidebar:
        _schedule_sidebar_close(50)
    sync_query_params()


def _record_search_history(query: str) -> None:
    q = (query or "").strip()
    if not q:
        return
    hist = list(st.session_state.get("search_history", []))
    q_low = q.lower()
    hist = [item for item in hist if str(item).strip().lower() != q_low]
    st.session_state["search_history"] = [q] + hist[:9]


def trigger_search() -> None:
    q = st.session_state.get("search_query", "").strip()
    if q:
        _record_search_history(q)
        st.session_state["active_page"] = "Search"
        st.session_state["home_page"] = 1
        st.session_state["search_page"] = 1
    elif st.session_state.get("active_page") == "Search":
        st.session_state["active_page"] = "Home"
    sync_query_params()


def toggle_mobile_search() -> None:
    is_open = bool(st.session_state.get("mobile_search_open", False))
    if not is_open:
        st.session_state["mobile_search_input"] = st.session_state.get("search_query", "")
    st.session_state["mobile_search_open"] = not is_open


def trigger_mobile_search() -> None:
    q = st.session_state.get("mobile_search_input", "").strip()
    st.session_state["search_query"] = q
    st.session_state["mobile_search_open"] = False
    trigger_search()


def run_history_search(query_text: str) -> None:
    q = (query_text or "").strip()
    st.session_state["search_query"] = q
    st.session_state["mobile_search_input"] = q
    st.session_state["mobile_search_open"] = False
    trigger_search()


def clear_mobile_search_input() -> None:
    st.session_state["mobile_search_input"] = ""
    st.session_state["search_query"] = ""
    st.session_state["search_page"] = 1
    if st.session_state.get("active_page") == "Search":
        st.session_state["active_page"] = "Home"
    _purge_search_from_nav_stack()
    sync_query_params()


def clear_search_history() -> None:
    st.session_state["search_history"] = []


def clear_search() -> None:
    st.session_state["search_query"] = ""
    st.session_state["mobile_search_input"] = ""
    st.session_state["search_page"] = 1
    if st.session_state.get("active_page") == "Search":
        st.session_state["active_page"] = "Home"
    _purge_search_from_nav_stack()
    sync_query_params()


def open_watch_page(index: int, toast_msg: str | None = None, close_sidebar: bool = False) -> None:
    idx = int(index)
    st.session_state["selected_talk"] = idx
    st.session_state["active_page"] = "Watch"
    history = [i for i in st.session_state["history"] if i != idx]
    st.session_state["history"] = [idx] + history[:11]
    user = st.session_state.get("auth_user")
    if user and user.get("id", 0) > 0:
        auth.record_user_view(user["id"], idx)
    if close_sidebar:
        _schedule_sidebar_close(50)
    sync_query_params()
    if toast_msg:
        st.toast(toast_msg)


def handle_shuffle(catalog_size: int) -> None:
    if catalog_size > 0:
        open_watch_page(random.randint(0, catalog_size - 1), "Loaded a random TED talk.")


def toggle_watch_later(index: int, title: str) -> None:
    idx = int(index)
    saved = list(st.session_state["saved_talks"])
    user = st.session_state.get("auth_user")
    if idx in saved:
        saved.remove(idx)
        st.session_state["saved_talks"] = saved
        if user and user.get("id", 0) > 0:
            auth.remove_user_saved_talk(user["id"], idx)
        st.toast(f"Removed '{truncate_text(title, 40)}' from Watch Later.")
    else:
        saved.insert(0, idx)
        st.session_state["saved_talks"] = saved
        if user and user.get("id", 0) > 0:
            auth.add_user_saved_talk(user["id"], idx)
        st.toast(f"Saved '{truncate_text(title, 40)}' to Watch Later.")
    sync_query_params()


def set_category(category: str, navigate_home: bool = False) -> None:
    st.session_state["category_choice"] = category
    st.session_state["home_page"] = 1
    if navigate_home or st.session_state.get("active_page") in {"Auth", "Account"}:
        st.session_state["active_page"] = "Home"
    sync_query_params()


def reset_filters(min_year: int, max_year: int) -> None:
    st.session_state["search_query"] = ""
    st.session_state["category_choice"] = "All"
    st.session_state["duration_filter"] = "Any duration"
    st.session_state["min_views_label"] = "All talks"
    st.session_state["sort_by"] = "Most viewed"
    st.session_state["year_range"] = (min_year, max_year)
    st.session_state["show_thumbnails"] = True
    st.session_state["home_page"] = 1
    sync_query_params()


def set_home_page(page_num: int, total_pages: int) -> None:
    clamped = max(1, min(int(page_num), max(1, int(total_pages))))
    st.session_state["home_page"] = clamped
    st.session_state["home_pg_jump"] = clamped


def on_jump_page_change(total_pages: int) -> None:
    set_home_page(st.session_state.get("home_pg_jump", 1), total_pages)


def on_page_size_change() -> None:
    st.session_state["home_page"] = 1
    st.session_state["home_pg_jump"] = 1


def clear_watch_later() -> None:
    st.session_state["saved_talks"] = []
    user = st.session_state.get("auth_user")
    if user and user.get("id", 0) > 0:
        auth.clear_user_saved_talks(user["id"])
    sync_query_params()


# ---------------------------- Auth & Account Views ----------------------------
def _build_auth_thumbnail_marquee_html(talks_df: pd.DataFrame | None) -> str:
    """Build 3 inline horizontal scrolling TED thumbnail marquee rows for the auth backdrop."""
    if talks_df is None or talks_df.empty or "url__photo__talk" not in talks_df.columns:
        return ""
    valid = talks_df.loc[talks_df["url__photo__talk"].astype(str).str.startswith("http")].copy()
    if valid.empty:
        return ""
    if "talk__name" in valid.columns:
        safe_mask = ~valid["talk__name"].astype(str).str.contains(
            r"\b(?:sex|orgasm|porn|nudity|erotic)\b", case=False, regex=True, na=False
        )
        valid = valid.loc[safe_mask]
    if "view_count_num" in valid.columns:
        valid = valid.sort_values("view_count_num", ascending=False)
    urls: list[str] = []
    seen: set[str] = set()
    for raw_url in valid["url__photo__talk"].head(60):
        u = str(raw_url or "").strip()
        if u.startswith("http") and u not in seen:
            seen.add(u)
            urls.append(u)
            if len(urls) >= 24:
                break
    if not urls:
        return ""

    while len(urls) < 24:
        urls = (urls + urls)[:24]

    row_specs = [
        ("row-a", urls[0:8]),
        ("row-b", urls[8:16]),
        ("row-c", urls[16:24]),
    ]
    row_html_parts: list[str] = []
    for row_cls, row_urls in row_specs:
        items = "".join(
            f'<div class="auth-bg-thumb"><img src="{html.escape(u)}" alt="" loading="eager" referrerpolicy="no-referrer" '
            f'onerror="this.parentElement.style.display=\'none\';" /></div>'
            for u in (row_urls + row_urls)
        )
        row_html_parts.append(f'<div class="auth-marquee-row {row_cls}">{items}</div>')
    return f'<div class="auth-marquee-wrap">{"".join(row_html_parts)}</div>'


def _ensure_captcha_state(scope: str) -> tuple[str, str]:
    """Return (image_data_uri, expected_code) stored strictly in server session_state."""
    key = f"_captcha_{scope}"
    pair = st.session_state.get(key)
    if not pair or not isinstance(pair, tuple) or len(pair) != 2:
        pair = auth.generate_captcha_challenge()
        st.session_state[key] = pair
    return pair


def _rotate_captcha_state(scope: str) -> None:
    """Issue a fresh CAPTCHA challenge and clear old input text."""
    st.session_state[f"_captcha_{scope}"] = auth.generate_captcha_challenge()


def render_auth_page(talks_df: pd.DataFrame | None = None) -> None:
    marquee_html = _build_auth_thumbnail_marquee_html(talks_df)
    render_html(
        f"""
        <div class="auth-bg-scene" aria-hidden="true">
            {marquee_html}
            <div class="auth-vignette"></div>
            <div class="auth-orb auth-orb-1"></div>
            <div class="auth-orb auth-orb-2"></div>
            <div class="auth-orb auth-orb-3"></div>
            <div class="auth-beam"></div>
            <span class="auth-spark sp-1"></span>
            <span class="auth-spark sp-2"></span>
            <span class="auth-spark sp-3"></span>
            <span class="auth-spark sp-4"></span>
            <span class="auth-spark sp-5"></span>
            <span class="auth-spark sp-6"></span>
        </div>
        <div class="auth-hero-wrap">
            <div class="auth-hero-title">
                <span style="color: #E50914;">TED</span>Talks <span class="auth-ai-badge">AI</span>
            </div>
            <div class="auth-hero-sub">
                Your AI-powered TED Talks cinema &amp; discovery hub — search, watch inside the app, and get smart recommendations.
            </div>
            <div class="auth-info-strip">
                <span class="auth-info-pill"><span class="auth-live-dot"></span>4,609 Talks</span>
                <span class="auth-info-pill">10K TF-IDF Features</span>
                <span class="auth-info-pill">In-App Video Player</span>
            </div>
        </div>
        """
    )

    oauth_err = st.session_state.pop("oauth_error", None)
    if oauth_err:
        st.error(oauth_err)

    tab_login, tab_signup = st.tabs(["🔑 Sign In", "✨ Create Account"])

    with tab_login:
        st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)
        login_cap_img, login_cap_expected = _ensure_captcha_state("login")
        with st.form("login_form", clear_on_submit=False):
            st.markdown(
                "<div style='font-family: Plus Jakarta Sans, sans-serif; font-size: 1.15rem; font-weight: 700; color: #FFFFFF; margin-bottom: 12px;'>Welcome Back</div>",
                unsafe_allow_html=True,
            )
            login_ident = st.text_input("Email or Username", key="login_ident_input", placeholder="e.g. user@example.com")
            login_pw = st.text_input("Password", type="password", key="login_pw_input", placeholder="Enter your password")
            render_html(
                f"""
                <div class="auth-captcha-wrap">
                    <div class="auth-captcha-label">Security Check (Human Verification)</div>
                    <img class="auth-captcha-img" src="{login_cap_img}" alt="Login security CAPTCHA" />
                </div>
                """
            )
            login_cap_ans = st.text_input(
                "CAPTCHA Code",
                key="login_captcha_input",
                placeholder="Type the 5 characters shown above",
                label_visibility="collapsed",
            )
            b_sub, b_ref = st.columns([2.2, 1.0], gap="small")
            with b_sub:
                submitted = st.form_submit_button("Sign In", type="primary", width="stretch")
            with b_ref:
                refresh_login_cap = st.form_submit_button("New CAPTCHA", type="secondary", width="stretch")
            if refresh_login_cap:
                _rotate_captcha_state("login")
                st.rerun()
            elif submitted:
                if not auth.verify_captcha_answer(login_cap_ans, login_cap_expected):
                    _rotate_captcha_state("login")
                    st.error("Incorrect or missing CAPTCHA code. Please enter the new verification code.")
                else:
                    _rotate_captcha_state("login")
                    success, msg, user_obj = auth.authenticate_user(login_ident, login_pw)
                    if success and user_obj:
                        login_user(user_obj)
                        st.toast(f"Welcome back, @{user_obj['username']}!")
                        st.rerun()
                    else:
                        st.error(msg)

    with tab_signup:
        st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)
        signup_cap_img, signup_cap_expected = _ensure_captcha_state("signup")
        with st.form("signup_form", clear_on_submit=False):
            st.markdown(
                "<div style='font-family: Plus Jakarta Sans, sans-serif; font-size: 1.15rem; font-weight: 700; color: #FFFFFF; margin-bottom: 12px;'>Create an Account</div>",
                unsafe_allow_html=True,
            )
            new_user = st.text_input("Username", key="reg_user_input", placeholder="e.g. alex_ted (letters, numbers, underscores)")
            new_email = st.text_input("Email Address", key="reg_email_input", placeholder="e.g. alex@example.com")
            new_pw = st.text_input("Password", type="password", key="reg_pw_input", placeholder="Minimum 6 characters")
            new_pw_conf = st.text_input("Confirm Password", type="password", key="reg_pwc_input", placeholder="Repeat password")
            render_html(
                f"""
                <div class="auth-captcha-wrap">
                    <div class="auth-captcha-label">Security Check (Human Verification)</div>
                    <img class="auth-captcha-img" src="{signup_cap_img}" alt="Signup security CAPTCHA" />
                </div>
                """
            )
            reg_cap_ans = st.text_input(
                "CAPTCHA Code",
                key="reg_captcha_input",
                placeholder="Type the 5 characters shown above",
                label_visibility="collapsed",
            )
            c_sub, c_ref = st.columns([2.2, 1.0], gap="small")
            with c_sub:
                created = st.form_submit_button("Create Account", type="primary", width="stretch")
            with c_ref:
                refresh_signup_cap = st.form_submit_button("New CAPTCHA", type="secondary", width="stretch")
            if refresh_signup_cap:
                _rotate_captcha_state("signup")
                st.rerun()
            elif created:
                if not auth.verify_captcha_answer(reg_cap_ans, signup_cap_expected):
                    _rotate_captcha_state("signup")
                    st.error("Incorrect or missing CAPTCHA code. Please enter the new verification code.")
                elif new_pw != new_pw_conf:
                    _rotate_captcha_state("signup")
                    st.error("Passwords do not match.")
                else:
                    _rotate_captcha_state("signup")
                    success, msg, user_obj = auth.register_user(new_user, new_email, new_pw)
                    if success and user_obj:
                        login_user(user_obj)
                        st.toast(f"Account created! Welcome, @{user_obj['username']}!")
                        st.rerun()
                    else:
                        st.error(msg)

    render_html('<div class="auth-or-divider"><span>or</span></div>')

    client_id, client_secret, redirect_uri = get_google_oauth_config()
    if client_id and client_secret:
        if "_google_auth_url" not in st.session_state:
            st.session_state["_google_auth_url"] = auth.build_google_auth_url(client_id, redirect_uri)
        google_url = st.session_state["_google_auth_url"]
        google_svg = (
            '<svg width="18" height="18" viewBox="0 0 24 24" xmlns="http://www.w3.org/2000/svg">'
            '<path d="M22.56 12.25c0-.78-.07-1.53-.2-2.25H12v4.26h5.92c-.26 1.37-1.04 2.53-2.21 3.31v2.77h3.57c2.08-1.92 3.28-4.74 3.28-8.09z" fill="#4285F4"/>'
            '<path d="M12 23c2.97 0 5.46-.98 7.28-2.66l-3.57-2.77c-.98.66-2.23 1.06-3.71 1.06-2.86 0-5.29-1.93-6.16-4.53H2.18v2.84C3.99 20.53 7.7 23 12 23z" fill="#34A853"/>'
            '<path d="M5.84 14.09c-.22-.66-.35-1.36-.35-2.09s.13-1.43.35-2.09V7.07H2.18C1.43 8.55 1 10.22 1 12s.43 3.45 1.18 4.93l2.85-2.22.81-.62z" fill="#FBBC05"/>'
            '<path d="M12 5.38c1.62 0 3.06.56 4.21 1.64l3.15-3.15C17.45 2.09 14.97 1 12 1 7.7 1 3.99 3.47 2.18 7.07l3.66 2.84c.87-2.6 3.3-4.53 6.16-4.53z" fill="#EA4335"/>'
            "</svg>"
        )
        render_html(
            f'<a class="google-oauth-btn" href="{html.escape(google_url)}" target="_blank" rel="noopener noreferrer">{google_svg}<span>Continue with Google</span></a>'
        )
    else:
        st.button("Continue with Google (Configure in .streamlit/secrets.toml)", key="google_unconfigured_btn", disabled=True, width="stretch")


def render_account_page(talks_df: pd.DataFrame) -> None:
    user = st.session_state.get("auth_user") or {}
    if not user or user.get("id", 0) <= 0:
        logout_user()
        st.rerun()
        return

    stats = auth.get_user_stats(user["id"])
    saved_ids = st.session_state.get("saved_talks", [])
    hist_ids = st.session_state.get("history", [])

    render_html(
        """
        <div class="page-heading">
            <div class="page-heading-title">My Profile & Account</div>
            <div class="page-heading-sub">Manage your personalized TEDTalks AI profile and preferences</div>
        </div>
        """
    )

    initial = user["username"][0].upper() if user.get("username") else "U"
    render_html(
        f"""
        <div style="background: #141414; border: 1px solid #242424; border-radius: 14px; padding: 22px 26px; display: flex; align-items: center; gap: 20px; margin-bottom: 24px;">
            <div style="width: 60px; height: 60px; border-radius: 50%; background: linear-gradient(135deg, #E50914 0%, #800000 100%); display: flex; align-items: center; justify-content: center; font-size: 1.6rem; font-weight: 800; color: #FFFFFF; flex-shrink: 0;">
                {html.escape(initial)}
            </div>
            <div style="flex: 1;">
                <div style="font-family: 'Plus Jakarta Sans', sans-serif; font-size: 1.35rem; font-weight: 800; color: #FFFFFF;">
                    @{html.escape(user['username'])}
                </div>
                <div style="color: #A3A3A3; font-size: 0.86rem; margin-top: 3px;">
                    {html.escape(user['email'])} &nbsp;•&nbsp; <span style="color: #E50914; font-weight: 600;">Active Member</span>
                </div>
            </div>
        </div>
        """
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        render_html(
            f"""
            <div class="account-stat-box">
                <div class="account-stat-val">{len(saved_ids)}</div>
                <div class="account-stat-lbl">Saved to Watchlist</div>
            </div>
            """
        )
    with c2:
        render_html(
            f"""
            <div class="account-stat-box">
                <div class="account-stat-val">{stats.get('view_count', len(hist_ids))}</div>
                <div class="account-stat-lbl">Talks Watched</div>
            </div>
            """
        )
    with c3:
        member_since = stats.get("created_at", "")[:10] or "Active"
        render_html(
            f"""
            <div class="account-stat-box">
                <div class="account-stat-val" style="font-size: 1.35rem; padding-top: 8px;">{html.escape(member_since)}</div>
                <div class="account-stat-lbl">Member Since</div>
            </div>
            """
        )

    st.markdown("<div style='height: 24px;'></div>", unsafe_allow_html=True)
    act_col1, act_col2, act_col3 = st.columns([1.2, 1.2, 1.0])
    with act_col1:
        if st.button("Open My Watch Later Playlist", type="primary", width="stretch"):
            go_to_page("Watch Later")
            st.rerun()
    with act_col2:
        if st.button("Explore Recommended Feed", width="stretch"):
            go_to_page("Home")
            st.rerun()
    with act_col3:
        if st.button("Sign Out of Account", width="stretch"):
            logout_user()
            st.rerun()


# ---------------------------- Feed Card Components ----------------------------
def render_youtube_grid_card(
    df: pd.DataFrame,
    index: int,
    key_prefix: str,
    show_thumbnails: bool = True,
    score: float | None = None,
    shared_keywords: list[str] | None = None,
    is_curated: bool = False,
) -> None:
    row = df.iloc[index]
    title = safe_text(row["talk__name"], "Untitled TED Talk")
    speaker = safe_text(row["speaker__name"], "Unknown Speaker")
    duration_ts = format_timestamp(row["duration_num"])
    views = format_views(row["view_count_num"])
    year = int(row["year_num"])
    stats_line = f"{views}  |  {year}" if year > 0 else views
    photo = safe_text(row["url__photo__talk"], "")
    spk_photo = safe_text(row["url__photo__speaker"], "")
    watch_href = build_watch_href(index)

    thumb_html = ""
    if show_thumbnails and photo.startswith("http"):
        match_badge = (
            f'<span class="yt-match-tag">{min(max(float(score), 0.0), 1.0) * 100:.0f}% Match</span>'
            if score is not None
            else ""
        )
        curated_badge = '<span class="yt-curated-tag">TED Curated</span>' if is_curated else ""
        thumb_html = (
            f'<div class="yt-thumb-box">'
            f'<img class="yt-thumb-img" src="{html.escape(photo)}" alt="{html.escape(title)}" loading="lazy" referrerpolicy="no-referrer" '
            f'onerror="this.onerror=null; this.style.display=\'none\'; if(this.nextElementSibling) this.nextElementSibling.style.display=\'flex\';" '
            f'style="width:100%; height:100%; object-fit:cover; display:block;" />'
            f'<div class="yt-thumb-fallback" style="display:none; width:100%; height:100%; align-items:center; justify-content:center; background:linear-gradient(135deg, #1f1f1f, #0d0d0d); font-family:\'Plus Jakarta Sans\',sans-serif; font-weight:800; font-size:1.2rem; color:#E50914;">TED</div>'
            f"{match_badge}{curated_badge}"
            f'<span class="yt-duration-tag">{html.escape(duration_ts)}</span>'
            f"</div>"
        )

    avatar_html = speaker_avatar_html(speaker, spk_photo, show_thumbnails=show_thumbnails)
    kw_html = ""
    if shared_keywords:
        pills = "".join(f'<span class="yt-theme-pill">{html.escape(k)}</span>' for k in shared_keywords[:3])
        kw_html = f'<div class="yt-chip-row">{pills}</div>'

    render_html(
        f"""
        <a class="yt-card-link" href="{html.escape(watch_href)}" target="_self">
            <div class="yt-card">
                {thumb_html}
                <div class="yt-meta-row">
                    {avatar_html}
                    <div class="yt-meta-text">
                        <div class="yt-video-title" title="{html.escape(title)}">{html.escape(title)}</div>
                        <div class="yt-channel-name">{html.escape(speaker)}</div>
                        <div class="yt-stats">{html.escape(stats_line)}</div>
                        {kw_html}
                    </div>
                </div>
            </div>
        </a>
        """
    )
    st.button(
        "▶ Watch Talk",
        key=f"card_w_{key_prefix}_{index}",
        width="stretch",
        on_click=open_watch_page,
        args=(index,),
    )


def render_youtube_grid(
    df: pd.DataFrame,
    indices: list[int],
    key_prefix: str,
    show_thumbnails: bool = True,
    columns_count: int = 3,
    scores: dict[int, float] | None = None,
    keywords_map: dict[int, list[str]] | None = None,
    curated_map: dict[int, bool] | None = None,
) -> None:
    with st.container(key=f"yt_grid_{key_prefix}"):
        for start in range(0, len(indices), columns_count):
            row_indices = indices[start : start + columns_count]
            cols = st.columns(columns_count, gap="medium")
            for offset, idx in enumerate(row_indices):
                with cols[offset]:
                    render_youtube_grid_card(
                        df=df,
                        index=idx,
                        key_prefix=f"{key_prefix}_{start}_{offset}",
                        show_thumbnails=show_thumbnails,
                        score=scores.get(idx) if scores else None,
                        shared_keywords=keywords_map.get(idx) if keywords_map else None,
                        is_curated=curated_map.get(idx, False) if curated_map else False,
                    )


def render_upnext_item(
    df: pd.DataFrame,
    index: int,
    rank: int,
    score: float,
    content_score: float,
    keywords: list[str],
    is_curated: bool,
    show_thumbnails: bool = True,
) -> None:
    row = df.iloc[index]
    title = safe_text(row["talk__name"], "Untitled TED Talk")
    speaker = safe_text(row["speaker__name"], "Unknown Speaker")
    duration_ts = format_timestamp(row["duration_num"])
    views = format_views(row["view_count_num"])
    year = int(row["year_num"])
    photo = safe_text(row["url__photo__talk"], "")
    watch_href = build_watch_href(index)
    pct = min(max(float(score), 0.0), 1.0) * 100.0
    sub_lbl = (
        f"Text {min(max(float(content_score), 0.0), 1.0) * 100:.0f}% + TED link"
        if is_curated
        else "TF-IDF similarity"
    )

    thumb_part = ""
    if show_thumbnails and photo.startswith("http"):
        thumb_part = (
            f'<div class="yt-upnext-thumb">'
            f'<img class="yt-thumb-img" src="{html.escape(photo)}" alt="{html.escape(title)}" loading="lazy" referrerpolicy="no-referrer" '
            f'onerror="this.onerror=null; this.style.display=\'none\'; if(this.nextElementSibling) this.nextElementSibling.style.display=\'flex\';" '
            f'style="width:100%; height:100%; object-fit:cover; display:block;" />'
            f'<div class="yt-thumb-fallback" style="display:none; width:100%; height:100%; align-items:center; justify-content:center; background:linear-gradient(135deg, #1f1f1f, #0d0d0d); font-family:\'Plus Jakarta Sans\',sans-serif; font-weight:800; font-size:1.0rem; color:#E50914;">TED</div>'
            f'<span class="yt-duration-tag">{html.escape(duration_ts)}</span>'
            f"</div>"
        )

    curated_pill = '<span class="yt-curated-pill">TED Link</span>' if is_curated else ""
    kw_pills = "".join(f'<span class="yt-theme-pill">{html.escape(k)}</span>' for k in keywords[:3])
    meta_str = f"{views}  |  {year}" if year > 0 else views

    render_html(
        f"""
        <a class="yt-upnext-link" href="{html.escape(watch_href)}" target="_self">
            <div class="yt-upnext-card">
                {thumb_part}
                <div class="yt-upnext-info">
                    <div class="yt-upnext-title" title="{html.escape(title)}">{rank:02d}. {html.escape(title)}</div>
                    <div class="yt-upnext-meta">{html.escape(speaker)}</div>
                    <div class="yt-upnext-meta">{html.escape(meta_str)}</div>
                    <div class="yt-sim-bar-wrap">
                        <div class="yt-sim-label">
                            <span>{pct:.1f}% Match</span>
                            <span style="color:#8E8E8E; font-weight:400;">{html.escape(sub_lbl)}</span>
                        </div>
                        <div class="yt-sim-track">
                            <div class="yt-sim-fill" style="width:{pct:.1f}%;"></div>
                        </div>
                    </div>
                    <div class="yt-chip-row">{curated_pill}{kw_pills}</div>
                </div>
            </div>
        </a>
        """
    )
    st.button(
        f"▶ Play Talk #{rank}",
        key=f"upnext_w_{rank}_{index}",
        width="stretch",
        on_click=open_watch_page,
        args=(index,),
    )
    render_html('<hr class="side-divider" style="margin:8px 0 12px 0;"/>')


def render_horizontal_video_row(
    df: pd.DataFrame,
    index: int,
    key_prefix: str,
    rank: int | None = None,
    badge_text: str | None = None,
    show_thumbnails: bool = True,
    show_remove: bool = False,
) -> None:
    """Clickable horizontal video row for Search Results, Trending, and Watch Later."""
    row = df.iloc[index]
    title = safe_text(row["talk__name"], "Untitled TED Talk")
    speaker = safe_text(row["speaker__name"], "Unknown Speaker")
    duration_ts = format_timestamp(row["duration_num"])
    views = format_views(row["view_count_num"])
    year = int(row["year_num"])
    event = safe_text(row["event"], "TED")
    desc = truncate_text(safe_text(row["talk__description"], ""), 180)
    photo = safe_text(row["url__photo__talk"], "")
    watch_href = build_watch_href(index)

    thumb_part = ""
    if show_thumbnails and photo.startswith("http"):
        if badge_text:
            top_badge = f'<span class="yt-match-tag">{html.escape(badge_text)}</span>'
        elif rank is not None:
            top_badge = f'<span class="yt-match-tag">#{rank} Trending</span>'
        else:
            top_badge = ""
        thumb_part = (
            f'<div class="yt-row-thumb">'
            f'<img class="yt-thumb-img" src="{html.escape(photo)}" alt="{html.escape(title)}" loading="lazy" referrerpolicy="no-referrer" '
            f'onerror="this.onerror=null; this.style.display=\'none\'; if(this.nextElementSibling) this.nextElementSibling.style.display=\'flex\';" '
            f'style="width:100%; height:100%; object-fit:cover; display:block;" />'
            f'<div class="yt-thumb-fallback" style="display:none; width:100%; height:100%; align-items:center; justify-content:center; background:linear-gradient(135deg, #1f1f1f, #0d0d0d); font-family:\'Plus Jakarta Sans\',sans-serif; font-weight:800; font-size:1.1rem; color:#E50914;">TED</div>'
            f"{top_badge}"
            f'<span class="yt-duration-tag">{html.escape(duration_ts)}</span>'
            f"</div>"
        )

    meta = f"{speaker}  |  {views}  |  {event}" + (f" ({year})" if year > 0 else "")
    render_html(
        f"""
        <a class="yt-row-link" href="{html.escape(watch_href)}" target="_self">
            <div class="yt-row-card">
                {thumb_part}
                <div style="flex:1; min-width:0;">
                    <div class="yt-row-title" style="font-family:'Plus Jakarta Sans',sans-serif; font-size:1.05rem; font-weight:700; color:#FFFFFF; line-height:1.3; margin-bottom:4px;">
                        {html.escape(title)}
                    </div>
                    <div style="font-size:0.8rem; color:#8E8E8E; margin-bottom:7px;">
                        {html.escape(meta)}
                    </div>
                    <div style="font-size:0.85rem; color:#D4D4D4; line-height:1.5;">
                        {html.escape(desc)}
                    </div>
                </div>
            </div>
        </a>
        """
    )

    if show_remove:
        w_col, r_col = st.columns([1.2, 1.0], gap="small")
        with w_col:
            st.button(
                "▶ Watch Talk",
                key=f"{key_prefix}_w_{index}",
                width="stretch",
                on_click=open_watch_page,
                args=(index,),
            )
        with r_col:
            st.button(
                "Remove",
                key=f"{key_prefix}_remove_{index}",
                width="stretch",
                on_click=toggle_watch_later,
                args=(index, title),
            )
    else:
        st.button(
            "▶ Watch Talk",
            key=f"{key_prefix}_w_{index}",
            on_click=open_watch_page,
            args=(index,),
        )

    render_html("<hr class='side-divider' style='margin:10px 0 14px 0;'/>")


# ---------------------------- Main App Bootstrap ----------------------------
inject_pro_theme_css()

try:
    engine = load_engine()
    talks_df = engine.df
except Exception as exc:
    st.error(str(exc))
    st.stop()

valid_years = talks_df.loc[talks_df["year_num"] > 0, "year_num"]
MIN_YEAR = int(valid_years.min()) if not valid_years.empty else 1972
MAX_YEAR = int(valid_years.max()) if not valid_years.empty else 2020

init_state(MIN_YEAR, MAX_YEAR, len(talks_df))
is_auth = bool(st.session_state.get("is_authenticated"))

# ------------------------------------------------------------------------------
# STEP 1: AUTHENTICATION GATEWAY
# If unauthenticated, render standalone login/register page with no sidebar/clutter
# ------------------------------------------------------------------------------
if not is_auth:
    st.markdown(
        """
        <style>
        [data-testid="stSidebar"], section[data-testid="stSidebar"], div[data-testid="collapsedControl"] {
            display: none !important;
        }
        .stApp {
            background: #070709 !important;
        }
        section[data-testid="stMain"] {
            background: transparent !important;
            overflow-y: auto !important;
        }
        div[data-testid="stAppViewContainer"] > div:has(> header[data-testid="stHeader"]) {
            padding-top: 0 !important;
        }
        section[data-testid="stMain"] [data-testid="stMainBlockContainer"],
        .block-container {
            position: relative !important;
            z-index: 2 !important;
            max-width: 520px !important;
            padding-top: 2.4rem !important;
            padding-bottom: 4rem !important;
            margin: 0 auto !important;
        }
        .auth-bg-scene {
            position: fixed;
            inset: 0;
            z-index: 0;
            pointer-events: none;
            overflow: hidden;
            background: radial-gradient(circle at 50% 18%, rgba(229, 9, 20, 0.14) 0%, rgba(12, 12, 16, 0.96) 58%, #060608 100%);
        }
        .auth-grid-overlay {
            position: absolute;
            inset: 0;
            background-image:
                linear-gradient(to right, rgba(255, 255, 255, 0.03) 1px, transparent 1px),
                linear-gradient(to bottom, rgba(255, 255, 255, 0.03) 1px, transparent 1px);
            background-size: 48px 48px;
            mask-image: radial-gradient(circle at 50% 42%, rgba(0, 0, 0, 0.85) 15%, transparent 78%);
            -webkit-mask-image: radial-gradient(circle at 50% 42%, rgba(0, 0, 0, 0.85) 15%, transparent 78%);
        }
        .auth-beam {
            position: absolute;
            top: -35%;
            left: 50%;
            width: 140vw;
            height: 90vh;
            transform: translateX(-50%);
            background: conic-gradient(from 160deg at 50% 0%, transparent 0deg, rgba(229, 9, 20, 0.12) 22deg, rgba(255, 255, 255, 0.03) 34deg, transparent 58deg);
            filter: blur(24px);
            animation: authBeamSweep 14s ease-in-out infinite alternate;
        }
        .auth-orb {
            position: absolute;
            border-radius: 999px;
            filter: blur(75px);
            will-change: transform, opacity;
        }
        .auth-orb-1 {
            width: 440px;
            height: 440px;
            top: -110px;
            left: -80px;
            background: radial-gradient(circle, rgba(229, 9, 20, 0.34), rgba(229, 9, 20, 0) 70%);
            animation: authOrbFloatA 16s ease-in-out infinite alternate;
        }
        .auth-orb-2 {
            width: 480px;
            height: 480px;
            bottom: -140px;
            right: -100px;
            background: radial-gradient(circle, rgba(185, 28, 28, 0.28), rgba(185, 28, 28, 0) 72%);
            animation: authOrbFloatB 20s ease-in-out infinite alternate;
        }
        .auth-orb-3 {
            width: 320px;
            height: 320px;
            top: 42%;
            left: 62%;
            background: radial-gradient(circle, rgba(255, 68, 68, 0.14), rgba(255, 68, 68, 0) 70%);
            animation: authOrbFloatA 18s ease-in-out infinite alternate-reverse;
        }
        .auth-vignette {
            position: absolute;
            inset: 0;
            background: radial-gradient(circle at 50% 45%, rgba(7, 7, 10, 0.36) 0%, rgba(7, 7, 10, 0.64) 62%, rgba(5, 5, 7, 0.86) 100%);
            z-index: 1;
        }
        .auth-marquee-wrap {
            position: absolute;
            inset: 0;
            z-index: 0;
            display: flex;
            flex-direction: column;
            justify-content: space-evenly;
            padding: 2vh 0;
            opacity: 0.58;
            overflow: hidden;
        }
        .auth-marquee-row {
            display: flex;
            flex-direction: row;
            align-items: center;
            gap: 14px;
            width: max-content;
            will-change: transform;
        }
        .auth-bg-thumb {
            width: 210px;
            height: 118px;
            border-radius: 10px;
            overflow: hidden;
            flex-shrink: 0;
            background: #141418;
            border: 1px solid rgba(255, 255, 255, 0.10);
            box-shadow: 0 8px 24px rgba(0, 0, 0, 0.55);
        }
        .auth-bg-thumb img {
            width: 100%;
            height: 100%;
            object-fit: cover;
            display: block;
            filter: saturate(0.95) contrast(1.06);
        }
        .auth-marquee-row.row-a { animation: authMarqueeLeft 52s linear infinite; }
        .auth-marquee-row.row-b { animation: authMarqueeRight 60s linear infinite; }
        .auth-marquee-row.row-c { animation: authMarqueeLeft 56s linear infinite; }
        .auth-spark {
            position: absolute;
            width: 4px;
            height: 4px;
            border-radius: 50%;
            background: rgba(255, 85, 85, 0.65);
            box-shadow: 0 0 12px rgba(229, 9, 20, 0.85);
            animation: authSparkRise 11s linear infinite;
        }
        .sp-1 { left: 14%; bottom: -20px; animation-duration: 9s; animation-delay: 0s; }
        .sp-2 { left: 28%; bottom: -20px; animation-duration: 13s; animation-delay: 2.5s; }
        .sp-3 { left: 46%; bottom: -20px; animation-duration: 10s; animation-delay: 4s; }
        .sp-4 { left: 66%; bottom: -20px; animation-duration: 14s; animation-delay: 1s; }
        .sp-5 { left: 82%; bottom: -20px; animation-duration: 11s; animation-delay: 3.5s; }
        .sp-6 { left: 91%; bottom: -20px; animation-duration: 12s; animation-delay: 5.5s; }
        .auth-hero-wrap {
            position: relative;
            z-index: 2;
            text-align: center;
            padding: 0.8rem 0 1.15rem 0;
        }
        .auth-hero-title {
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-size: 2.8rem;
            font-weight: 800;
            letter-spacing: -0.04em;
            color: #FFFFFF;
            line-height: 1.1;
        }
        .auth-ai-badge {
            font-size: 1.05rem;
            background: linear-gradient(135deg, #E50914 0%, #B91C1C 100%);
            color: #FFFFFF;
            padding: 3px 9px;
            border-radius: 6px;
            vertical-align: middle;
            font-weight: 700;
            box-shadow: 0 0 18px rgba(229, 9, 20, 0.45);
        }
        .auth-hero-sub {
            color: #B8B8C0;
            font-size: 0.94rem;
            margin-top: 9px;
            font-weight: 400;
            line-height: 1.4;
        }
        .auth-info-strip {
            display: flex;
            flex-wrap: wrap;
            justify-content: center;
            gap: 8px;
            margin-top: 14px;
        }
        .auth-info-pill {
            display: inline-flex;
            align-items: center;
            gap: 6px;
            padding: 4px 11px;
            border-radius: 999px;
            background: rgba(255, 255, 255, 0.05);
            border: 1px solid rgba(255, 255, 255, 0.12);
            color: #E5E5E5;
            font-size: 0.74rem;
            font-weight: 600;
            letter-spacing: 0.02em;
            backdrop-filter: blur(8px);
        }
        .auth-live-dot {
            width: 7px;
            height: 7px;
            border-radius: 50%;
            background: #E50914;
            box-shadow: 0 0 8px #E50914;
            animation: authPulseDot 2.2s ease-in-out infinite;
        }
        div[data-testid="stForm"] {
            position: relative !important;
            z-index: 2 !important;
            background: rgba(15, 15, 18, 0.82) !important;
            backdrop-filter: blur(18px) !important;
            -webkit-backdrop-filter: blur(18px) !important;
            border: 1px solid rgba(255, 255, 255, 0.12) !important;
            border-radius: 18px !important;
            box-shadow: 0 24px 60px rgba(0, 0, 0, 0.75), 0 0 36px rgba(229, 9, 20, 0.08) !important;
        }
        div[data-testid="stForm"] button[kind="secondaryFormSubmit"] {
            background-color: #1D1D22 !important;
            color: #E5E5E5 !important;
            border: 1px solid #35353D !important;
            border-radius: 999px !important;
            font-size: 0.82rem !important;
            font-weight: 600 !important;
        }
        div[data-testid="stForm"] button[kind="secondaryFormSubmit"]:hover {
            background-color: #2A2A32 !important;
            border-color: #E50914 !important;
            color: #FFFFFF !important;
        }
        .auth-captcha-wrap {
            margin: 6px 0 6px 0;
        }
        .auth-captcha-label {
            font-size: 0.82rem;
            font-weight: 600;
            color: #E5E5E5;
            margin-bottom: 6px;
        }
        .auth-captcha-img {
            display: block;
            width: 210px;
            max-width: 100%;
            height: 60px;
            object-fit: contain;
            border-radius: 10px;
            border: 1px solid #33333A;
            background: #140E12;
        }
        @keyframes authOrbFloatA {
            0% { transform: translate3d(0, 0, 0) scale(1); }
            100% { transform: translate3d(70px, 55px, 0) scale(1.14); }
        }
        @keyframes authOrbFloatB {
            0% { transform: translate3d(0, 0, 0) scale(1); }
            100% { transform: translate3d(-80px, -60px, 0) scale(1.12); }
        }
        @keyframes authBeamSweep {
            0% { transform: translateX(-54%) rotate(-4deg); opacity: 0.65; }
            100% { transform: translateX(-46%) rotate(4deg); opacity: 1; }
        }
        @keyframes authMarqueeLeft {
            0% { transform: translateX(0); }
            100% { transform: translateX(-50%); }
        }
        @keyframes authMarqueeRight {
            0% { transform: translateX(-50%); }
            100% { transform: translateX(0); }
        }
        @keyframes authSparkRise {
            0% { transform: translateY(0) scale(0.8); opacity: 0; }
            15% { opacity: 0.85; }
            85% { opacity: 0.5; }
            100% { transform: translateY(-95vh) scale(1.3); opacity: 0; }
        }
        @keyframes authPulseDot {
            0%, 100% { opacity: 1; transform: scale(1); }
            50% { opacity: 0.45; transform: scale(1.35); }
        }
        @media (max-width: 767px) {
            section[data-testid="stMain"] [data-testid="stMainBlockContainer"],
            .block-container {
                padding: 1.1rem 0.95rem 3rem 0.95rem !important;
            }
            .auth-hero-title {
                font-size: 2.3rem;
            }
            .auth-marquee-wrap {
                opacity: 0.50;
            }
            .auth-bg-thumb {
                width: 148px;
                height: 84px;
                border-radius: 8px;
            }
        }
        @media (prefers-reduced-motion: reduce) {
            .auth-orb, .auth-beam, .auth-marquee-row, .auth-spark, .auth-live-dot {
                animation: none !important;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
    render_auth_page(talks_df)
    st.stop()

# ------------------------------------------------------------------------------
# STEP 2: INSIDE TEDTALKS PLATFORM (Only reachable after signing in)
# ------------------------------------------------------------------------------
oauth_toast = st.session_state.pop("oauth_toast", None)
if oauth_toast:
    st.toast(oauth_toast)

auto_close_task = st.session_state.pop("_auto_close_sidebar_task", None)
has_auto_close = bool(auto_close_task and isinstance(auto_close_task, tuple) and len(auto_close_task) == 2)
task_nonce = str(auto_close_task[0]) if has_auto_close else ""
task_delay_ms = int(auto_close_task[1]) if has_auto_close else -1
with st.container(key="ted_sidebar_bridge"):
    components.html(
        f"""
        <script>
        (function() {{
            const w = window.parent;
            const d = w.document;
            const collapseSidebar = () => {{
                const sb = d.querySelector('section[data-testid="stSidebar"]');
                if (!sb || sb.getAttribute('data-collapsed') !== 'false') return;
                const rawBtn = d.querySelector(
                    '[data-testid="stSidebarCollapseButton"] button, button[data-testid="stSidebarCollapseButton"], [data-testid="stSidebarCollapseButton"]'
                );
                const btn = (rawBtn && rawBtn.tagName !== 'BUTTON' && rawBtn.querySelector('button'))
                    ? rawBtn.querySelector('button')
                    : rawBtn;
                if (btn) btn.click();
            }};
            w.__tedCollapseSidebar = collapseSidebar;

            if (!w.__tedFeedFilterCloseBound) {{
                w.__tedFeedFilterCloseBound = true;
                let lastSummaryTapTs = 0;

                const isFeedFilterSummary = (el) => {{
                    const sum = el && el.closest
                        ? el.closest('section[data-testid="stSidebar"] div[data-testid="stExpander"] summary')
                        : null;
                    if (!sum) return null;
                    return (sum.innerText || '').includes('Feed Filters') ? sum : null;
                }};

                d.addEventListener('pointerdown', (ev) => {{
                    const sum = isFeedFilterSummary(ev.target);
                    if (!sum) return;
                    const det = sum.closest('details');
                    sum.__tedWasOpen = det ? Boolean(det.open) : false;
                    lastSummaryTapTs = Date.now();
                }}, true);

                d.addEventListener('click', (ev) => {{
                    const sum = isFeedFilterSummary(ev.target);
                    if (!sum) return;
                    const det = sum.closest('details');
                    lastSummaryTapTs = Date.now();
                    const wasOpen = sum.__tedWasOpen !== undefined
                        ? Boolean(sum.__tedWasOpen)
                        : Boolean(det && det.open);
                    sum.__tedWasOpen = undefined;
                    if (w.__tedPendingFFCheck) {{
                        w.clearTimeout(w.__tedPendingFFCheck);
                        w.__tedPendingFFCheck = null;
                    }}
                    w.__tedPendingFFCheck = w.setTimeout(() => {{
                        w.__tedPendingFFCheck = null;
                        const isStillOpen = det ? Boolean(det.open) : false;
                        if (wasOpen && !isStillOpen) {{
                            collapseSidebar();
                        }}
                    }}, 110);
                }}, true);

                d.addEventListener('toggle', (ev) => {{
                    const det = ev.target;
                    if (!det || det.tagName !== 'DETAILS') return;
                    if (!det.closest || !det.closest('section[data-testid="stSidebar"] div[data-testid="stExpander"]')) return;
                    const sum = det.querySelector('summary');
                    if (!sum || !(sum.innerText || '').includes('Feed Filters')) return;
                    if (!det.open && (Date.now() - lastSummaryTapTs) < 800) {{
                        if (w.__tedPendingFFCheck) {{
                            w.clearTimeout(w.__tedPendingFFCheck);
                            w.__tedPendingFFCheck = null;
                        }}
                        w.setTimeout(collapseSidebar, 50);
                    }}
                }}, true);
            }}

            const nonce = "{task_nonce}";
            const delayMs = {task_delay_ms};
            if (!nonce || delayMs < 0) return;
            if (w.__tedSidebarAutoCloseNonce === nonce) return;
            w.__tedSidebarAutoCloseNonce = nonce;
            if (w.__tedSidebarAutoCloseTimer) {{
                w.clearTimeout(w.__tedSidebarAutoCloseTimer);
                w.__tedSidebarAutoCloseTimer = null;
            }}
            let userInteracted = false;
            const cancelAutoClose = () => {{
                userInteracted = true;
                if (w.__tedSidebarAutoCloseTimer) {{
                    w.clearTimeout(w.__tedSidebarAutoCloseTimer);
                    w.__tedSidebarAutoCloseTimer = null;
                }}
            }};
            if (delayMs > 100) {{
                d.addEventListener('pointerdown', (ev) => {{
                    const t = ev.target;
                    if (t && t.closest && (
                        t.closest('[data-testid="stExpandSidebarButton"]') ||
                        t.closest('[data-testid="stSidebarCollapseButton"]')
                    )) {{
                        cancelAutoClose();
                    }}
                }}, true);
            }}
            w.__tedSidebarAutoCloseTimer = w.setTimeout(() => {{
                w.__tedSidebarAutoCloseTimer = null;
                if (userInteracted) return;
                collapseSidebar();
            }}, delayMs);
        }})();
        </script>
        """,
        height=0,
        width=0,
    )

active_page = st.session_state["active_page"]
if active_page == "Auth":
    active_page = "Home"
    st.session_state["active_page"] = "Home"
saved_count = len(st.session_state["saved_talks"])
user = st.session_state.get("auth_user") or {"username": "user", "email": ""}

# ---------------------------- Left Navigation Sidebar ----------------------------
with st.sidebar:
    initial = user["username"][0].upper() if user.get("username") else "U"
    render_html(
        f"""
        <div class="user-sidebar-card">
            <div class="user-sidebar-avatar">{html.escape(initial)}</div>
            <div class="user-sidebar-details">
                <div class="user-sidebar-name">@{html.escape(user['username'])}</div>
                <div class="user-sidebar-sub">Member • Synced</div>
            </div>
        </div>
        """
    )
    u_col1, u_col2 = st.columns([1.1, 1.0], gap="small")
    with u_col1:
        st.button("Profile", key="side_profile_btn", width="stretch", on_click=go_to_page, args=("Account", True))
    with u_col2:
        st.button("Log Out", key="side_logout_btn", width="stretch", on_click=logout_user)

    st.markdown("<hr class='side-divider'/>", unsafe_allow_html=True)

    st.markdown("<div class='side-section-label'>Browse</div>", unsafe_allow_html=True)
    nav_items = [
        ("Home", "Home"),
        ("Trending", "Trending"),
        ("Watch", "Watch & Up Next"),
        ("Watch Later", f"Watch Later ({saved_count})"),
        ("Library", "Full Catalog"),
    ]
    for page_key, label in nav_items:
        st.button(
            label,
            key=f"nav_{page_key}",
            type="primary" if active_page == page_key else "secondary",
            width="stretch",
            on_click=go_to_page,
            args=(page_key, True),
        )

    st.markdown("<hr class='side-divider'/>", unsafe_allow_html=True)

    active_flt_labels = get_active_filter_labels(MIN_YEAR, MAX_YEAR)
    filter_expander_title = f"Feed Filters ({len(active_flt_labels)} active)" if active_flt_labels else "Feed Filters"
    with st.expander(filter_expander_title, expanded=bool(active_flt_labels)):
        st.radio(
            "Duration",
            DURATION_OPTIONS,
            key="duration_filter",
            on_change=sync_query_params,
        )
        st.selectbox(
            "Minimum views",
            list(MIN_VIEWS_MAP.keys()),
            key="min_views_label",
            on_change=sync_query_params,
        )
        st.slider(
            "Recording year",
            min_value=MIN_YEAR,
            max_value=MAX_YEAR,
            key="year_range",
            on_change=sync_query_params,
        )
        st.selectbox(
            "Sort by",
            SORT_OPTIONS,
            key="sort_by",
            on_change=sync_query_params,
        )
        st.toggle(
            "Show thumbnails",
            key="show_thumbnails",
            on_change=sync_query_params,
        )
        st.button(
            "Reset Filters",
            key="side_reset_filters_btn",
            width="stretch",
            on_click=reset_filters,
            args=(MIN_YEAR, MAX_YEAR),
        )

    if st.session_state["history"]:
        st.markdown("<hr class='side-divider'/>", unsafe_allow_html=True)
        st.markdown("<div class='side-section-label'>Recently Viewed</div>", unsafe_allow_html=True)
        for hist_idx in st.session_state["history"][:5]:
            if 0 <= hist_idx < len(talks_df):
                hist_title = truncate_text(talks_df.iloc[hist_idx]["talk__name"], 30)
                st.button(
                    hist_title,
                    key=f"side_hist_{hist_idx}",
                    type="secondary",
                    width="stretch",
                    on_click=open_watch_page,
                    args=(hist_idx, None, True),
                )


# ---------------------------- Top Search Engine Bar & Filtering ----------------------------

search_query_raw = st.session_state["search_query"].strip()
search_query = search_query_raw.lower()
category_choice = st.session_state["category_choice"]
duration_filter = st.session_state["duration_filter"]
min_views_val = MIN_VIEWS_MAP[st.session_state["min_views_label"]]
year_lo, year_hi = st.session_state["year_range"]
sort_by = st.session_state["sort_by"]
show_thumbnails = bool(st.session_state.get("show_thumbnails", True))
active_filter_labels = get_active_filter_labels(MIN_YEAR, MAX_YEAR)

filter_sig = (search_query, category_choice, duration_filter, min_views_val, year_lo, year_hi, sort_by)
if st.session_state["last_filter_sig"] != filter_sig:
    st.session_state["home_page"] = 1
    st.session_state["search_page"] = 1
    st.session_state["last_filter_sig"] = filter_sig

if active_page == "Search" and not search_query_raw:
    st.session_state["active_page"] = "Home"
    active_page = "Home"

if active_page == "Watch":
    current_sel = st.session_state["selected_talk"]
    if current_sel is None or not (0 <= int(current_sel) < len(talks_df)):
        st.session_state["selected_talk"] = int(talks_df["view_count_num"].idxmax())

record_nav_step()
nav_idx_cur = int(st.session_state.get("nav_idx", 0))
nav_stack_cur = st.session_state.get("nav_stack", [])
can_back = nav_idx_cur > 0
can_forward = 0 <= nav_idx_cur < len(nav_stack_cur) - 1

def render_mobile_search_screen(
    engine: TEDTalkRecommender,
    talks_df: pd.DataFrame,
    show_thumbnails: bool = True,
) -> None:
    """Render a full-screen YouTube-style mobile search page with search history."""
    with st.container(key="yt_mobile_search_screen"):
        with st.container(key="yt_mob_search_row"):
            ms_back, ms_inp, ms_clr, ms_go = st.columns([0.5, 3.6, 0.45, 0.55], gap="small")
            with ms_back:
                st.button(
                    "Back",
                    key="mob_search_back_btn",
                    type="secondary",
                    help="Back",
                    on_click=toggle_mobile_search,
                )
            with ms_inp:
                st.text_input(
                    "Search TEDTalks",
                    key="mobile_search_input",
                    placeholder="Search TEDTalks",
                    label_visibility="collapsed",
                    on_change=trigger_mobile_search,
                )
            with ms_clr:
                st.button(
                    "Clear",
                    key="mob_search_clear_input_btn",
                    type="secondary",
                    help="Clear text",
                    on_click=clear_mobile_search_input,
                )
            with ms_go:
                st.button(
                    "Search",
                    key="mob_search_submit_btn",
                    type="secondary",
                    help="Search",
                    on_click=trigger_mobile_search,
                )

        mob_hist = list(st.session_state.get("search_history", []))
        has_user_hist = bool(mob_hist)
        display_queries = mob_hist if has_user_hist else [
            "Artificial Intelligence",
            "Climate Change",
            "Leadership",
            "Psychology",
            "Creativity",
            "Space Exploration",
        ]

        header_lbl = "Recent searches" if has_user_hist else "Suggested searches"
        render_html(
            f'<div style="font-size:0.78rem; font-weight:700; color:#8E8E8E; letter-spacing:0.04em; padding:6px 4px 4px 4px;">{html.escape(header_lbl)}</div>'
        )

        arrow_svg = (
            '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#8E8E8E" '
            'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
            '<line x1="17" y1="17" x2="7" y2="7"/><polyline points="7 17 7 7 17 7"/></svg>'
        )
        prefix_icon = "↺" if has_user_hist else "🔍"
        for h_i, h_q in enumerate(display_queries[:12]):
            thumb_html = ""
            if show_thumbnails:
                try:
                    top_hits = cached_search_talks(engine, h_q)[:1]
                    if top_hits:
                        photo_url = safe_text(talks_df.iloc[top_hits[0][0]]["url__photo__talk"], "")
                        if photo_url.startswith("http"):
                            thumb_html = f'<img class="yt-mob-hist-thumb" src="{html.escape(photo_url)}" alt="" loading="lazy" referrerpolicy="no-referrer" />'
                except Exception:
                    thumb_html = ""

            with st.container(key=f"yt_mob_hist_row_{h_i}"):
                col_txt, col_meta = st.columns([4.0, 1.0], gap="small")
                with col_txt:
                    st.button(
                        f"{prefix_icon}   {h_q}",
                        key=f"mob_hist_item_{h_i}",
                        type="secondary",
                        width="stretch",
                        on_click=run_history_search,
                        args=(h_q,),
                    )
                with col_meta:
                    render_html(f'<div class="yt-mob-hist-right">{thumb_html}{arrow_svg}</div>')

        if has_user_hist:
            render_html('<div style="height:8px;"></div>')
            st.button(
                "Clear search history",
                key="mob_search_clear_hist",
                type="secondary",
                width="stretch",
                on_click=clear_search_history,
            )


if st.session_state.get("mobile_search_open"):
    render_mobile_search_screen(engine, talks_df, show_thumbnails=show_thumbnails)
    st.stop()


with st.container(key="yt_topbar"):
    _top_sp_l, top_search_col, top_clear_col, top_go_col, _top_sp_r, top_mob_search_col, top_back_col, top_fwd_col = st.columns(
        [1.1, 3.35, 0.25, 0.45, 0.75, 0.25, 0.25, 0.25],
        gap="small",
    )
    with _top_sp_l:
        render_html('<div class="topbar-brand"><span class="topbar-ted">TED</span>Talks</div>')
    with top_search_col:
        st.text_input(
            "Search TEDTube",
            key="search_query",
            placeholder="Search",
            label_visibility="collapsed",
            on_change=trigger_search,
        )
    with top_clear_col:
        st.button(
            "Clear",
            key="top_search_clear_btn",
            type="secondary",
            help="Clear search text",
            on_click=clear_search,
        )
    with top_go_col:
        st.button(
            "Search",
            key="top_search_btn",
            type="secondary",
            help="Search TED talks",
            width="stretch",
            on_click=trigger_search,
        )
    with top_mob_search_col:
        st.button(
            "Search",
            key="top_mob_search_btn",
            type="secondary",
            help="Search TED talks",
            on_click=toggle_mobile_search,
        )
    with top_back_col:
        st.button(
            "Back",
            key="top_back_btn",
            type="secondary",
            help="Go back",
            disabled=not can_back,
            on_click=nav_go_back,
        )
    with top_fwd_col:
        st.button(
            "Forward",
            key="top_fwd_btn",
            type="secondary",
            help="Go forward",
            disabled=not can_forward,
            on_click=nav_go_forward,
        )

mask = np.ones(len(talks_df), dtype=bool)
filtered_view = talks_df
filtered_indices: list[int] = []

if active_page in {"Home", "Trending", "Library", "Search"}:
    if duration_filter == "Short (under 8 min)":
        mask &= (talks_df["duration_num"] > 0).to_numpy() & (talks_df["duration_num"] < 480).to_numpy()
    elif duration_filter == "Standard (8-15 min)":
        mask &= (talks_df["duration_num"] >= 480).to_numpy() & (talks_df["duration_num"] <= 900).to_numpy()
    elif duration_filter == "Deep dive (15+ min)":
        mask &= (talks_df["duration_num"] > 900).to_numpy()
    if min_views_val > 0:
        mask &= (talks_df["view_count_num"] >= min_views_val).to_numpy()
    if year_lo > MIN_YEAR or year_hi < MAX_YEAR:
        years_arr = talks_df["year_num"].to_numpy()
        mask &= (years_arr >= year_lo) & (years_arr <= year_hi)
    if category_choice != "All":
        cat_pat = CATEGORY_PATTERNS.get(category_choice)
        if cat_pat:
            mask &= talks_df["category_blob"].str.contains(cat_pat, regex=True, na=False).to_numpy()
        else:
            mask &= talks_df["category_blob"].str.contains(category_choice.lower(), regex=False, na=False).to_numpy()

    if active_page in {"Home", "Trending", "Library"}:
        filtered_view = talks_df.loc[mask]
        if sort_by == "Most viewed":
            filtered_view = filtered_view.sort_values("view_count_num", ascending=False)
        elif sort_by == "Newest first":
            filtered_view = filtered_view.sort_values(["year_num", "view_count_num"], ascending=[False, False])
        elif sort_by == "Shortest first":
            filtered_view = filtered_view.sort_values("duration_num", ascending=True)
        elif sort_by == "Longest first":
            filtered_view = filtered_view.sort_values("duration_num", ascending=False)
        else:
            filtered_view = filtered_view.sort_values("talk__name", ascending=True)
        filtered_indices = filtered_view.index.tolist()


# ==============================================================================
# PAGE ROUTING (Inside TEDTalks Platform)
# ==============================================================================
if active_page == "Account":
    render_account_page(talks_df)

elif active_page == "Search":
    raw_hits = cached_search_talks(engine, search_query_raw)
    allowed_set = set(np.flatnonzero(mask).tolist())
    hits = [(idx, sc) for idx, sc in raw_hits if idx in allowed_set]
    if sort_by == "Newest first":
        hits.sort(key=lambda pair: (int(talks_df.iloc[pair[0]]["year_num"]), int(talks_df.iloc[pair[0]]["view_count_num"])), reverse=True)
    elif sort_by == "Shortest first":
        hits.sort(key=lambda pair: int(talks_df.iloc[pair[0]]["duration_num"]))
    elif sort_by == "Longest first":
        hits.sort(key=lambda pair: int(talks_df.iloc[pair[0]]["duration_num"]), reverse=True)
    elif sort_by == "Alphabetical (A-Z)":
        hits.sort(key=lambda pair: str(talks_df.iloc[pair[0]]["talk__name"]).lower())

    search_sub = f"{len(hits):,} relevant talks ranked by TF-IDF content & metadata relevance"
    if active_filter_labels:
        search_sub += "  |  Filters: " + ", ".join(active_filter_labels)

    sh_left, sh_right = st.columns([4.2, 1.0], gap="small")
    with sh_left:
        render_html(
            f"""
            <div class="page-heading">
                <div class="page-heading-title">Search Results for "{html.escape(search_query_raw)}"</div>
                <div class="page-heading-sub">{html.escape(search_sub)}</div>
            </div>
            """
        )
    with sh_right:
        st.write("")
        st.button(
            "Clear Search",
            key="search_clear_btn",
            width="stretch",
            on_click=clear_search,
        )

    if not hits:
        st.warning(f'No TED talks matched "{search_query_raw}". Try broader keywords or reset Feed Filters.')
        c_s1, c_s2 = st.columns([1.0, 1.0])
        with c_s1:
            st.button("Back to Home", key="search_empty_home", on_click=clear_search, width="stretch")
        with c_s2:
            st.button("Reset Filters", key="search_empty_reset", on_click=reset_filters, args=(MIN_YEAR, MAX_YEAR), width="stretch")
    else:
        search_page_size = 20
        total_hits = len(hits)
        total_search_pages = max(1, (total_hits + search_page_size - 1) // search_page_size)
        cur_search_page = max(1, min(int(st.session_state.get("search_page", 1)), total_search_pages))
        st.session_state["search_page"] = cur_search_page
        s_start = (cur_search_page - 1) * search_page_size
        s_end = min(s_start + search_page_size, total_hits)

        top_score = max((sc for _, sc in hits), default=1.0)
        top_score = max(top_score, 1e-6)
        for pos, (hit_idx, hit_score) in enumerate(hits[s_start:s_end], start=s_start + 1):
            rel_pct = min(int(round((hit_score / top_score) * 100)), 100)
            badge = f"{rel_pct}% Relevance" if pos <= 12 else None
            render_horizontal_video_row(
                talks_df,
                hit_idx,
                key_prefix=f"search_{pos}",
                badge_text=badge,
                show_thumbnails=show_thumbnails,
            )

        if total_search_pages > 1:
            sp_prev, sp_info, sp_next = st.columns([1.0, 2.0, 1.0], gap="small")
            with sp_prev:
                if st.button("Previous", key="search_pg_prev", disabled=cur_search_page <= 1, width="stretch"):
                    st.session_state["search_page"] = cur_search_page - 1
                    st.rerun()
            with sp_info:
                render_html(
                    f'<div style="text-align:center; font-size:0.82rem; color:#8E8E8E; padding-top:8px;">'
                    f'Showing {s_start + 1:,} - {s_end:,} of {total_hits:,} results (Page {cur_search_page} of {total_search_pages})'
                    f'</div>'
                )
            with sp_next:
                if st.button("Next", key="search_pg_next", disabled=cur_search_page >= total_search_pages, width="stretch"):
                    st.session_state["search_page"] = cur_search_page + 1
                    st.rerun()


# ==============================================================================
# PAGE 1: HOME FEED
# ==============================================================================
elif active_page == "Home":
    chip_weights_map = {
        "All": 0.65,
        "Technology": 1.25,
        "Science": 0.95,
        "Artificial Intelligence": 0.65,
        "Design": 0.85,
        "Education": 1.15,
        "Business": 1.0,
        "Health": 0.85,
        "Culture": 0.9,
        "Society": 0.9,
    }
    with st.container(key="yt_category_bar"):
        chip_cols = st.columns([chip_weights_map.get(c, 1.0) for c in CATEGORIES], gap="small")
        for idx_cat, cat_name in enumerate(CATEGORIES):
            with chip_cols[idx_cat]:
                short_lbl = "AI" if cat_name == "Artificial Intelligence" else cat_name
                st.button(
                    short_lbl,
                    key=f"home_chip_{idx_cat}",
                    type="primary" if category_choice == cat_name else "secondary",
                    width="stretch",
                    on_click=set_category,
                    args=(cat_name, False),
                )

    # First-visit quick orientation banner on Home
    profile_seeds = list(dict.fromkeys(st.session_state["history"][:5] + st.session_state["saved_talks"][:5]))
    if not profile_seeds and not st.session_state.get("_onboard_dismissed", False):
        wb_left, wb_right = st.columns([5.2, 0.9], gap="small")
        with wb_left:
            render_html(
                """
                <div class="yt-welcome-banner">
                    <div class="yt-welcome-title">Welcome to TEDTalks AI — Explore &amp; Watch Directly Here</div>
                    <div class="yt-welcome-text">
                        Click any talk below to play the video right inside this app alongside AI &ldquo;Up Next&rdquo; recommendations,
                        filter topics above, or open the top-left menu (&raquo;) for Trending, Watch Later &amp; Feed Filters.
                    </div>
                </div>
                """
            )
        with wb_right:
            st.write("")
            if st.button("Got it", key="home_onboard_dismiss", width="stretch"):
                st.session_state["_onboard_dismissed"] = True
                st.rerun()

    # Automatic personalized row on Home once user has viewed or saved talks
    if category_choice == "All" and profile_seeds:
        allowed_home_set = set(np.flatnonzero(mask).tolist())
        raw_auto_recs = engine.recommend_for_watchlist(profile_seeds, top_n=18, hybrid=True, include_keywords=True)
        auto_recs = [r for r in raw_auto_recs if r["index"] in allowed_home_set][:3]
        if auto_recs:
            render_html(
                """
                <div class="page-heading" style="margin:12px 0 14px 0;">
                    <div class="page-heading-title" style="font-size:1.15rem;">Recommended for You</div>
                    <div class="page-heading-sub">Automatically tailored from your recently watched and saved talks</div>
                </div>
                """
            )
            r_indices = [r["index"] for r in auto_recs]
            r_scores = {r["index"]: r["score"] for r in auto_recs}
            r_keywords = {r["index"]: r["keywords"] for r in auto_recs}
            r_curated = {r["index"]: r["is_curated_related"] for r in auto_recs}
            render_youtube_grid(
                talks_df,
                r_indices,
                key_prefix="home_auto_rec",
                show_thumbnails=show_thumbnails,
                columns_count=3,
                scores=r_scores,
                keywords_map=r_keywords,
                curated_map=r_curated,
            )
            render_html("<hr class='side-divider' style='margin:2px 0 12px 0;'/>")

    if not filtered_indices:
        st.warning("No talks match your active filters.")
        st.button("Reset Filters", key="empty_reset", on_click=reset_filters, args=(MIN_YEAR, MAX_YEAR))
    else:
        page_size_map = {"12 per page": 12, "24 per page": 24, "48 per page": 48, "96 per page": 96}
        total_items = len(filtered_indices)
        page_size = page_size_map.get(st.session_state["home_page_size_label"], 24)
        total_pages = max(1, (total_items + page_size - 1) // page_size)
        current_page = max(1, min(int(st.session_state["home_page"]), total_pages))
        st.session_state["home_page"] = current_page
        st.session_state["home_pg_jump"] = current_page

        start_idx = (current_page - 1) * page_size
        end_idx = min(start_idx + page_size, total_items)

        bar_left, bar_right = st.columns([4.2, 1.0], gap="small")
        with bar_left:
            status_parts = [
                f"Showing {start_idx + 1:,} - {end_idx:,} of {total_items:,} talks",
                f"Page {current_page:,} of {total_pages:,}",
            ]
            if category_choice != "All":
                status_parts.append(f"Topic: {category_choice}")
            if duration_filter != "Any duration":
                status_parts.append(duration_filter)
            if st.session_state["min_views_label"] != "All talks":
                status_parts.append(st.session_state["min_views_label"])
            if year_lo > MIN_YEAR or year_hi < MAX_YEAR:
                status_parts.append(f"{year_lo}-{year_hi}")
            status_parts.append(f"Sorted by {sort_by}")
            render_html(f'<div class="yt-feed-status" style="margin-top:10px;">{html.escape("  |  ".join(status_parts))}</div>')
        with bar_right:
            st.selectbox(
                "Talks per page",
                options=list(page_size_map.keys()),
                key="home_page_size_label",
                label_visibility="collapsed",
                on_change=on_page_size_change,
            )

        visible_indices = filtered_indices[start_idx:end_idx]
        render_youtube_grid(
            talks_df,
            visible_indices,
            key_prefix=f"home_p{current_page}",
            show_thumbnails=show_thumbnails,
            columns_count=3,
        )

        if total_pages > 1:
            render_html("<hr class='side-divider' style='margin:6px 0 14px 0;'/>")
            with st.container(key="yt_home_pagination"):
                p1, p2, p3, p4, p5 = st.columns([0.85, 1.0, 1.5, 1.0, 0.85], gap="small")
                with p1:
                    st.button(
                        "First",
                        key="home_pg_first",
                        width="stretch",
                        disabled=current_page <= 1,
                        on_click=set_home_page,
                        args=(1, total_pages),
                    )
                with p2:
                    st.button(
                        "Previous",
                        key="home_pg_prev",
                        width="stretch",
                        disabled=current_page <= 1,
                        on_click=set_home_page,
                        args=(current_page - 1, total_pages),
                    )
                with p3:
                    st.number_input(
                        "Jump to page",
                        min_value=1,
                        max_value=total_pages,
                        step=1,
                        label_visibility="collapsed",
                        key="home_pg_jump",
                        on_change=on_jump_page_change,
                        args=(total_pages,),
                    )
                with p4:
                    st.button(
                        "Next",
                        key="home_pg_next",
                        width="stretch",
                        disabled=current_page >= total_pages,
                        on_click=set_home_page,
                        args=(current_page + 1, total_pages),
                    )
                with p5:
                    st.button(
                        "Last",
                        key="home_pg_last",
                        width="stretch",
                        disabled=current_page >= total_pages,
                        on_click=set_home_page,
                        args=(total_pages, total_pages),
                    )
            render_html(
                f'<div style="text-align:center; font-size:0.78rem; color:#8E8E8E; margin-top:6px;">'
                f'Page {current_page:,} of {total_pages:,}  |  All {total_items:,} non-duplicate talks accessible'
                f'</div>'
            )


# ==============================================================================
# PAGE 2: TRENDING
# ==============================================================================
elif active_page == "Trending":
    trending_sub = f"Top {min(len(filtered_view), 20)} talks of {len(filtered_view):,} matching your filters"
    if active_filter_labels:
        trending_sub += "  |  " + ", ".join(active_filter_labels)
    render_html(
        f"""
        <div class="page-heading">
            <div class="page-heading-title">Trending Talks</div>
            <div class="page-heading-sub">{html.escape(trending_sub)}</div>
        </div>
        """
    )
    trending_indices = filtered_view.head(20).index.tolist()
    if not trending_indices:
        st.warning("No talks match your active filters.")
        st.button("Reset Filters", key="trending_empty_reset", on_click=reset_filters, args=(MIN_YEAR, MAX_YEAR))
    else:
        for rank_num, t_idx in enumerate(trending_indices, start=1):
            render_horizontal_video_row(
                talks_df,
                t_idx,
                key_prefix="trending",
                rank=rank_num,
                show_thumbnails=show_thumbnails,
            )


# ==============================================================================
# PAGE 3: WATCH & AUTOMATIC UP NEXT RECOMMENDATIONS
# ==============================================================================
elif active_page == "Watch":
    current_sel = st.session_state["selected_talk"]
    if current_sel is None or not (0 <= int(current_sel) < len(talks_df)):
        current_sel = int(talks_df["view_count_num"].idxmax())
        st.session_state["selected_talk"] = current_sel

    selected_idx = int(current_sel)
    sel_row = talks_df.iloc[selected_idx]
    sel_title = safe_text(sel_row["talk__name"], "Untitled TED Talk")
    sel_speaker = safe_text(sel_row["speaker__name"], "Unknown Speaker")
    sel_role = safe_text(sel_row["speaker__who_he_is"], "TED Speaker")
    sel_event = safe_text(sel_row["event"], "TED")
    sel_year = int(sel_row["year_num"])
    sel_duration = format_timestamp(sel_row["duration_num"])
    sel_views_exact = f"{int(sel_row['view_count_num']):,} views"
    sel_desc = safe_text(sel_row["talk__description"], "No description available.")
    sel_tags = sel_row["parsed_tags"][:8] if isinstance(sel_row["parsed_tags"], list) else []
    sel_url = safe_text(sel_row["url__webpage"], "")
    sel_photo = safe_text(sel_row["url__photo__talk"], "")
    sel_spk_photo = safe_text(sel_row["url__photo__speaker"], "")
    sel_transcript = safe_text(sel_row["transcript"], "")
    is_saved = selected_idx in st.session_state["saved_talks"]
    curated_count = len(engine.related.get(selected_idx, set()))

    watch_col, upnext_col = st.columns([1.85, 1.05], gap="large")

    # -------- Left: Main Stage & Video Info --------
    with watch_col:
        embed_url = build_ted_embed_url(sel_url)
        if embed_url:
            with st.container(key="yt_video_player"):
                components.iframe(embed_url, height=450)
        elif show_thumbnails and sel_photo.startswith("http"):
            play_href = html.escape(sel_url) if sel_url.startswith("http") else "#"
            play_target = 'target="_blank" rel="noopener"' if sel_url.startswith("http") else ""
            render_html(
                f"""
                <a class="yt-player-stage" href="{play_href}" {play_target} aria-label="Watch on TED">
                    <img class="yt-thumb-img" src="{html.escape(sel_photo)}" alt="{html.escape(sel_title)}" loading="lazy" referrerpolicy="no-referrer" style="width:100%; height:100%; object-fit:cover; display:block;" />
                    <span class="yt-duration-tag" style="font-size:0.8rem; padding:3px 9px;">{html.escape(sel_duration)}</span>
                </a>
                """
            )

        render_html(f'<div class="yt-watch-title">{html.escape(sel_title)}</div>')

        with st.container(key="yt_watch_actions"):
            ch_col, ac1, ac2, ac3 = st.columns([2.1, 1.15, 1.05, 0.75], gap="small")
            with ch_col:
                av_html = speaker_avatar_html(sel_speaker, sel_spk_photo, show_thumbnails=show_thumbnails)
                render_html(
                    f"""
                    <div class="yt-channel-bar">
                        {av_html}
                        <div>
                            <div class="yt-channel-title">{html.escape(sel_speaker)}</div>
                            <div class="yt-channel-sub">{html.escape(truncate_text(sel_role, 50))}</div>
                        </div>
                    </div>
                    """
                )
            with ac1:
                if sel_url.startswith("http"):
                    st.link_button("Watch on TED", sel_url, width="stretch")
            with ac2:
                st.button(
                    "Saved" if is_saved else "Watch Later",
                    key=f"watch_save_{selected_idx}",
                    width="stretch",
                    on_click=toggle_watch_later,
                    args=(selected_idx, sel_title),
                )
            with ac3:
                st.button(
                    "Next",
                    key=f"watch_next_rand_{selected_idx}",
                    width="stretch",
                    on_click=handle_shuffle,
                    args=(len(talks_df),),
                )

        hashtags_str = "  ".join(f"#{t.replace(' ', '')}" for t in sel_tags)
        stats_hdr = (
            f"{sel_views_exact}  |  {sel_event}"
            + (f" ({sel_year})" if sel_year > 0 else "")
            + f"  |  {curated_count} TED curated links"
        )
        render_html(
            f"""
            <div class="yt-desc-box">
                <div class="yt-desc-stats">{html.escape(stats_hdr)}</div>
                <div class="yt-desc-hashtags">{html.escape(hashtags_str)}</div>
                <div class="yt-desc-body">{html.escape(sel_desc)}</div>
            </div>
            """
        )

        if sel_transcript:
            word_cnt = len(sel_transcript.split())
            with st.expander(f"Transcript Excerpt ({word_cnt:,} words)"):
                st.write(truncate_text(sel_transcript, 3200))

    # -------- Right: Automatic Up Next Recommendations Rail --------
    with upnext_col:
        render_html(
            """
            <div class="yt-upnext-header">
                <span style="font-family:'Plus Jakarta Sans',sans-serif; font-size:1.05rem; font-weight:800; color:#FFFFFF; letter-spacing:-0.01em;">
                    Up Next
                </span>
                <span style="font-size:0.7rem; color:#8E8E8E; text-transform:uppercase; letter-spacing:0.06em;">
                    Auto Recommended
                </span>
            </div>
            """
        )

        recs_df = engine.recommend_by_index(
            selected_idx,
            top_n=8,
            hybrid=True,
            hybrid_boost=HYBRID_RELATED_BOOST,
            exclude_same_speaker=False,
            include_keywords=True,
        )

        if recs_df.empty:
            st.info("No related talks available for this video.")
        else:
            for row_rec in recs_df.itertuples(index=False):
                render_upnext_item(
                    df=talks_df,
                    index=int(row_rec.catalog_index),
                    rank=int(row_rec.rank),
                    score=float(row_rec.similarity_score),
                    content_score=float(row_rec.content_score),
                    keywords=list(row_rec.shared_keywords),
                    is_curated=bool(row_rec.is_curated_related),
                    show_thumbnails=show_thumbnails,
                )


# ==============================================================================
# PAGE 4: WATCH LATER PLAYLIST
# ==============================================================================
elif active_page == "Watch Later":
    saved_ids = [i for i in st.session_state["saved_talks"] if 0 <= i < len(talks_df)]
    if not saved_ids:
        render_html(
            """
            <div class="page-heading">
                <div class="page-heading-title">Watch Later</div>
                <div class="page-heading-sub">Save talks while watching to build your personal playlist</div>
            </div>
            """
        )
        st.info("Your Watch Later playlist is currently empty.")
        st.button("Browse Home Feed", key="wl_go_home", on_click=go_to_page, args=("Home",))
    else:
        saved_subset = talks_df.iloc[saved_ids]
        total_watch_mins = int(saved_subset["duration_num"].sum() // 60)
        tag_counter: Counter[str] = Counter()
        for tlist in saved_subset["parsed_tags"]:
            if isinstance(tlist, list):
                tag_counter.update(t.lower() for t in tlist)
        top_profile_tags = [t for t, _ in tag_counter.most_common(6)]

        pl_left, pl_right = st.columns([1.0, 2.0], gap="large")
        with pl_left:
            first_photo = safe_text(talks_df.iloc[saved_ids[0]]["url__photo__talk"], "")
            cover_html = (
                f'<div class="yt-thumb-box" style="margin-bottom:14px;">'
                f'<img class="yt-thumb-img" src="{html.escape(first_photo)}" alt="Watch Later cover" loading="lazy" referrerpolicy="no-referrer" style="width:100%; height:100%; object-fit:cover; display:block;" /></div>'
                if (show_thumbnails and first_photo.startswith("http"))
                else ""
            )
            tag_pills = "".join(f'<span class="yt-theme-pill">{html.escape(t)}</span>' for t in top_profile_tags)
            sync_label = f"Synced to @{user['username']}"
            render_html(
                f"""
                <div class="yt-playlist-hero">
                    {cover_html}
                    <div style="font-family:'Plus Jakarta Sans',sans-serif; font-size:1.45rem; font-weight:800; color:#FFFFFF; margin-bottom:6px;">
                        Watch Later
                    </div>
                    <div style="font-size:0.84rem; color:#D4D4D4; margin-bottom:10px;">
                        {len(saved_ids)} talks  |  {total_watch_mins} min total  |  {html.escape(sync_label)}
                    </div>
                    <div class="yt-chip-row">{tag_pills}</div>
                </div>
                """
            )

            st.button(
                "Play First Talk",
                key="wl_play_first",
                type="primary",
                width="stretch",
                on_click=open_watch_page,
                args=(saved_ids[0],),
            )

            export_df = saved_subset[
                ["talk__name", "speaker__name", "event", "year_num", "duration_num", "view_count_num", "tags_display", "url__webpage"]
            ].rename(
                columns={
                    "talk__name": "Title",
                    "speaker__name": "Speaker",
                    "event": "Event",
                    "year_num": "Year",
                    "duration_num": "Duration (sec)",
                    "view_count_num": "Views",
                    "tags_display": "Tags",
                    "url__webpage": "TED URL",
                }
            )
            st.download_button(
                "Export Playlist CSV",
                data=export_df.to_csv(index=False).encode("utf-8"),
                file_name="tedtube_watch_later.csv",
                mime="text/csv",
                width="stretch",
            )
            st.button(
                "Clear Watch Later",
                key="wl_clear_all",
                width="stretch",
                on_click=clear_watch_later,
            )

        with pl_right:
            for q_pos, s_idx in enumerate(saved_ids, start=1):
                render_horizontal_video_row(
                    talks_df,
                    s_idx,
                    key_prefix=f"wl_item_{q_pos}",
                    show_thumbnails=show_thumbnails,
                    show_remove=True,
                )

        render_html("<hr class='side-divider'/>")
        render_html(
            """
            <div class="page-heading">
                <div class="page-heading-title">Recommended for Your Watch Later</div>
                <div class="page-heading-sub">Automatically computed from the combined TF-IDF profile of your saved talks</div>
            </div>
            """
        )
        centroid_recs = engine.recommend_for_watchlist(saved_ids, top_n=6, hybrid=True, include_keywords=True)
        if centroid_recs:
            c_indices = [r["index"] for r in centroid_recs]
            c_scores = {r["index"]: r["score"] for r in centroid_recs}
            c_keywords = {r["index"]: r["keywords"] for r in centroid_recs}
            c_curated = {r["index"]: r["is_curated_related"] for r in centroid_recs}
            render_youtube_grid(
                talks_df,
                c_indices,
                key_prefix="wl_centroid",
                show_thumbnails=show_thumbnails,
                columns_count=3,
                scores=c_scores,
                keywords_map=c_keywords,
                curated_map=c_curated,
            )


# ==============================================================================
# PAGE 5: FULL CATALOG TABLE
# ==============================================================================
elif active_page == "Library":
    lib_sub = f"{len(filtered_view):,} talks matching your filters. Click column headers to sort."
    if category_choice != "All" or active_filter_labels:
        parts = ([f"Topic: {category_choice}"] if category_choice != "All" else []) + active_filter_labels
        lib_sub = f"{len(filtered_view):,} talks matching your filters ({', '.join(parts)})."
    render_html(
        f"""
        <div class="page-heading">
            <div class="page-heading-title">Full Catalog</div>
            <div class="page-heading-sub">{html.escape(lib_sub)}</div>
        </div>
        """
    )

    table_cols = [
        "url__photo__talk",
        "talk__name",
        "speaker__name",
        "event",
        "year_num",
        "duration_num",
        "view_count_num",
        "tags_display",
        "url__webpage",
    ]
    table_df = filtered_view[table_cols].copy()
    table_df["duration_min"] = (table_df["duration_num"] / 60.0).round(1)
    table_df = table_df[
        [
            "url__photo__talk",
            "talk__name",
            "speaker__name",
            "event",
            "year_num",
            "duration_min",
            "view_count_num",
            "tags_display",
            "url__webpage",
        ]
    ]

    col_config = {
        "talk__name": st.column_config.TextColumn("Talk Title", width="large"),
        "speaker__name": st.column_config.TextColumn("Speaker", width="medium"),
        "event": st.column_config.TextColumn("Event", width="small"),
        "year_num": st.column_config.NumberColumn("Year", format="%d"),
        "duration_min": st.column_config.NumberColumn("Duration (min)", format="%.1f"),
        "view_count_num": st.column_config.NumberColumn("Views", format="%d"),
        "tags_display": st.column_config.TextColumn("Tags", width="medium"),
        "url__webpage": st.column_config.LinkColumn("TED", display_text="Open"),
    }
    if show_thumbnails:
        col_config["url__photo__talk"] = st.column_config.ImageColumn("Preview", width="small")
    else:
        table_df = table_df.drop(columns=["url__photo__talk"])

    st.dataframe(
        table_df,
        width="stretch",
        hide_index=True,
        column_config=col_config,
    )
