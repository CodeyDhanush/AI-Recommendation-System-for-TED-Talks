"""Module 6: TEDFLIX — Content-Based & Curated Hybrid TED Talks Discovery Studio."""
from __future__ import annotations

from collections import Counter
import html
from pathlib import Path
import random
import re
import sys

import numpy as np
import pandas as pd
import streamlit as st

_ROOT = str(Path(__file__).resolve().parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from recommender import (
    HYBRID_RELATED_BOOST,
    MATRIX_PATH,
    TEDTalkRecommender,
    VECTORIZER_PATH,
    parse_tags,
)

# ---------------------------------------------------------
# Page Config (must be the first Streamlit call)
# ---------------------------------------------------------
st.set_page_config(
    page_title="TEDFLIX | Ideas Worth Discovering",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

CATEGORIES = [
    "All topics",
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

UI_COLUMNS = [
    "talk__id",
    "talk__name",
    "speaker__name",
    "speaker__who_he_is",
    "talk__description",
    "talks__tags",
    "event",
    "recording_date",
    "published_timestamp",
    "url__webpage",
    "url__photo__talk",
    "transcript",
    "view_count",
    "duration",
    "related_talks",
]


# ---------------------------- Custom Styling ----------------------------
def inject_custom_css() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@600;700;800&display=swap');

        :root {
            --ted-red: #E62B1E;
            --ted-red-soft: rgba(230, 43, 30, 0.16);
            --bg-main: #0B0C10;
            --bg-card: #131620;
            --bg-card-elevated: #1A1E2B;
            --border-subtle: rgba(255, 255, 255, 0.08);
            --border-hover: rgba(230, 43, 30, 0.45);
            --text-primary: #F3F4F6;
            --text-muted: #9CA3AF;
            --gold: #F59E0B;
        }

        html, body, [class*="css"] {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        }

        .stApp {
            background:
                radial-gradient(900px 420px at 12% -5%, rgba(230, 43, 30, 0.14), transparent 60%),
                radial-gradient(700px 360px at 90% 0%, rgba(59, 130, 246, 0.08), transparent 60%),
                var(--bg-main);
        }

        .block-container {
            padding-top: 1.6rem;
            padding-bottom: 3rem;
            max-width: 1380px;
        }

        /* Sidebar polish */
        section[data-testid="stSidebar"] {
            background-color: #0F1118;
            border-right: 1px solid var(--border-subtle);
        }

        /* Brand Header */
        .tedflix-brand {
            display: flex;
            align-items: center;
            gap: 14px;
            margin-bottom: 0.25rem;
        }
        .tedflix-logo {
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-size: 2.35rem;
            font-weight: 800;
            letter-spacing: -0.04em;
            line-height: 1;
            background: linear-gradient(135deg, #FF3B2F 0%, #E62B1E 55%, #FF8A7A 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }
        .tedflix-pill-tag {
            font-size: 0.72rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: #FCA5A5;
            background: var(--ted-red-soft);
            border: 1px solid rgba(230, 43, 30, 0.35);
            padding: 4px 10px;
            border-radius: 999px;
        }
        .tedflix-subtitle {
            color: var(--text-muted);
            font-size: 0.94rem;
            margin-top: 0.25rem;
            margin-bottom: 1rem;
        }

        /* Active seed badge */
        .active-seed-box {
            background: linear-gradient(135deg, rgba(230, 43, 30, 0.16), rgba(20, 22, 31, 0.92));
            border: 1px solid rgba(230, 43, 30, 0.38);
            border-radius: 12px;
            padding: 10px 14px;
            margin-top: 4px;
        }
        .active-seed-label {
            font-size: 0.68rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: #FCA5A5;
            font-weight: 700;
        }
        .active-seed-title {
            font-size: 0.88rem;
            font-weight: 600;
            color: #FFFFFF;
            margin-top: 2px;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }

        /* KPI Strip */
        .kpi-grid {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 12px;
            margin: 0.6rem 0 1.25rem 0;
        }
        @media (max-width: 900px) {
            .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
        }
        .kpi-card {
            background: linear-gradient(180deg, rgba(26, 30, 43, 0.85), rgba(19, 22, 32, 0.92));
            border: 1px solid var(--border-subtle);
            border-radius: 14px;
            padding: 14px 16px;
        }
        .kpi-label {
            font-size: 0.74rem;
            text-transform: uppercase;
            letter-spacing: 0.07em;
            color: var(--text-muted);
            font-weight: 600;
        }
        .kpi-value {
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-size: 1.55rem;
            font-weight: 700;
            color: var(--text-primary);
            margin-top: 4px;
            line-height: 1.15;
        }
        .kpi-delta {
            font-size: 0.78rem;
            color: #FCA5A5;
            margin-top: 3px;
        }

        /* Tabs styling */
        .stTabs [data-baseweb="tab-list"] {
            gap: 8px;
            border-bottom: 1px solid var(--border-subtle);
            padding-bottom: 4px;
        }
        .stTabs [data-baseweb="tab"] {
            height: 42px;
            background: rgba(255, 255, 255, 0.02);
            border-radius: 10px 10px 0 0;
            padding: 0 18px;
            font-weight: 600;
            color: var(--text-muted);
        }
        .stTabs [aria-selected="true"] {
            background: rgba(230, 43, 30, 0.12) !important;
            color: #FFFFFF !important;
        }

        /* Hero Spotlight */
        .hero-thumb-wrap {
            position: relative;
            width: 100%;
            aspect-ratio: 16 / 9;
            border-radius: 14px;
            overflow: hidden;
            border: 1px solid rgba(255, 255, 255, 0.1);
            background: #14161F;
        }
        .hero-thumb-wrap img {
            width: 100%;
            height: 100%;
            object-fit: cover;
            display: block;
        }
        .hero-badge-overlay {
            position: absolute;
            top: 12px;
            left: 12px;
            background: rgba(11, 12, 16, 0.82);
            backdrop-filter: blur(6px);
            border: 1px solid rgba(230, 43, 30, 0.55);
            color: #FFFFFF;
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.07em;
            text-transform: uppercase;
            padding: 5px 10px;
            border-radius: 999px;
        }
        .hero-duration-overlay {
            position: absolute;
            bottom: 10px;
            right: 10px;
            background: rgba(11, 12, 16, 0.86);
            color: #F3F4F6;
            font-size: 0.75rem;
            font-weight: 600;
            padding: 4px 9px;
            border-radius: 6px;
        }
        .hero-kicker {
            font-size: 0.76rem;
            font-weight: 700;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: #FF5C52;
            margin-bottom: 6px;
        }
        .hero-title {
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-size: 1.7rem;
            font-weight: 800;
            line-height: 1.2;
            color: #FFFFFF;
            margin: 0 0 8px 0;
        }
        .hero-meta {
            color: #D1D5DB;
            font-size: 0.92rem;
            margin-bottom: 10px;
        }
        .hero-desc {
            color: #9CA3AF;
            font-size: 0.92rem;
            line-height: 1.55;
            margin-bottom: 12px;
        }

        /* Talk Card Elements */
        div[data-testid="stVerticalBlockBorderWrapper"] {
            background: linear-gradient(180deg, rgba(22, 26, 38, 0.92), rgba(16, 19, 28, 0.96));
            border: 1px solid var(--border-subtle) !important;
            border-radius: 16px !important;
            transition: border-color 0.2s ease, transform 0.2s ease;
        }
        div[data-testid="stVerticalBlockBorderWrapper"]:hover {
            border-color: rgba(255, 255, 255, 0.18) !important;
        }

        .card-thumb-wrap {
            position: relative;
            width: 100%;
            aspect-ratio: 16 / 9;
            border-radius: 10px;
            overflow: hidden;
            margin-bottom: 10px;
            background: linear-gradient(135deg, #1E2233, #11131B);
            border: 1px solid rgba(255, 255, 255, 0.06);
        }
        .card-thumb-wrap img {
            width: 100%;
            height: 100%;
            object-fit: cover;
            display: block;
        }
        .card-rank-pill {
            position: absolute;
            top: 8px;
            left: 8px;
            background: rgba(230, 43, 30, 0.92);
            color: #FFFFFF;
            font-size: 0.72rem;
            font-weight: 700;
            padding: 3px 8px;
            border-radius: 6px;
        }
        .card-curated-pill {
            position: absolute;
            top: 8px;
            right: 8px;
            background: rgba(245, 158, 11, 0.92);
            color: #111827;
            font-size: 0.68rem;
            font-weight: 800;
            letter-spacing: 0.03em;
            padding: 3px 8px;
            border-radius: 6px;
        }
        .card-dur-pill {
            position: absolute;
            bottom: 8px;
            right: 8px;
            background: rgba(11, 12, 16, 0.84);
            color: #F3F4F6;
            font-size: 0.72rem;
            font-weight: 600;
            padding: 2px 7px;
            border-radius: 5px;
        }
        .card-kicker {
            font-size: 0.73rem;
            color: #FF6B61;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            margin-bottom: 4px;
        }
        .card-title {
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-size: 1.02rem;
            font-weight: 700;
            color: #FFFFFF;
            line-height: 1.3;
            min-height: 2.6em;
            margin-bottom: 4px;
        }
        .card-meta {
            font-size: 0.81rem;
            color: var(--text-muted);
            margin-bottom: 8px;
        }
        .card-desc {
            font-size: 0.84rem;
            color: #B4BCC8;
            line-height: 1.45;
            min-height: 3.6em;
            margin-bottom: 10px;
        }

        /* Similarity bar */
        .sim-wrap {
            margin: 6px 0 10px 0;
        }
        .sim-header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            font-size: 0.78rem;
            margin-bottom: 5px;
        }
        .sim-pct {
            font-weight: 700;
            color: #FFFFFF;
        }
        .sim-sub {
            color: var(--text-muted);
            font-size: 0.72rem;
        }
        .sim-track {
            width: 100%;
            height: 6px;
            background: rgba(255, 255, 255, 0.08);
            border-radius: 999px;
            overflow: hidden;
        }
        .sim-fill {
            height: 100%;
            border-radius: 999px;
            background: linear-gradient(90deg, #E62B1E, #FF7A59);
        }

        /* Chips */
        .chip-row {
            display: flex;
            flex-wrap: wrap;
            gap: 5px;
            margin: 6px 0 10px 0;
        }
        .topic-chip {
            display: inline-block;
            font-size: 0.72rem;
            font-weight: 500;
            color: #D1D5DB;
            background: rgba(255, 255, 255, 0.06);
            border: 1px solid rgba(255, 255, 255, 0.09);
            padding: 2px 8px;
            border-radius: 999px;
        }
        .theme-chip {
            display: inline-block;
            font-size: 0.72rem;
            font-weight: 600;
            color: #FCA5A5;
            background: rgba(230, 43, 30, 0.13);
            border: 1px solid rgba(230, 43, 30, 0.28);
            padding: 2px 8px;
            border-radius: 999px;
        }
        .curated-inline-badge {
            display: inline-block;
            font-size: 0.7rem;
            font-weight: 700;
            color: #FCD34D;
            background: rgba(245, 158, 11, 0.15);
            border: 1px solid rgba(245, 158, 11, 0.35);
            padding: 2px 8px;
            border-radius: 999px;
            margin-left: 6px;
        }

        /* Buttons polish */
        .stButton > button, .stLinkButton > a {
            border-radius: 9px !important;
            font-weight: 600 !important;
            font-size: 0.84rem !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------- Cached Engine & Precomputed Data ----------------------------
@st.cache_resource(show_spinner="Loading TEDFLIX catalog & TF-IDF engine...")
def load_engine() -> TEDTalkRecommender:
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

    df["search_blob"] = (
        df["talk__name"]
        + " "
        + df["speaker__name"]
        + " "
        + df["event"]
        + " "
        + df["talks__tags"]
        + " "
        + df["talk__description"]
    ).str.lower()

    df["category_blob"] = (
        df["talks__tags"] + " " + df["talk__name"] + " " + df["talk__description"]
    ).str.lower()

    select_labels: list[str] = []
    label_to_index: dict[str, int] = {}
    tids = df["talk__id"].tolist() if "talk__id" in df.columns else list(range(len(df)))
    for idx_row, (title, speaker, year, tid) in enumerate(
        zip(
            df["talk__name"].tolist(),
            df["speaker__name"].replace("", "Unknown Speaker").tolist(),
            df["year_num"].tolist(),
            tids,
        )
    ):
        base_label = f"{title} — {speaker}" + (f" ({year})" if year > 0 else "")
        label = base_label if base_label not in label_to_index else f"{base_label} [#{tid}]"
        select_labels.append(label)
        label_to_index[label] = idx_row
    engine.select_labels = select_labels
    engine.label_to_index = label_to_index

    return engine


# ---------------------------- Formatting Helpers ----------------------------
def safe_text(value, fallback: str = "Not available") -> str:
    text = str(value or "").strip()
    return text if text else fallback


def truncate_text(text: str, max_chars: int = 120) -> str:
    cleaned = re.sub(r"\s+", " ", str(text or "")).strip()
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[: max_chars - 1].rstrip() + "…"


def format_duration(seconds_val) -> str:
    try:
        seconds = int(float(seconds_val))
        if seconds <= 0:
            return "Unlisted"
        mins, secs = divmod(seconds, 60)
        if mins >= 60:
            hrs, rem_mins = divmod(mins, 60)
            return f"{hrs}h {rem_mins}m"
        return f"{mins}m" if secs == 0 else f"{mins}m {secs}s"
    except (ValueError, TypeError):
        return "Unlisted"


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


def render_chips_html(items: list[str], css_class: str = "topic-chip", title_case: bool = True) -> str:
    if not items:
        return ""
    chips = "".join(
        f'<span class="{css_class}">{html.escape(t.title() if title_case else t)}</span>'
        for t in items
    )
    return f'<div class="chip-row">{chips}</div>'


# ---------------------------- Session State ----------------------------
def init_state(min_year: int, max_year: int) -> None:
    defaults = {
        "selected_talk": None,
        "saved_talks": [],
        "history": [],
        "discover_limit": 9,
        "last_filter_sig": None,
        "search_query": "",
        "category_choice": "All topics",
        "duration_filter": "Any duration",
        "min_views_label": "All talks",
        "sort_by": "Most viewed",
        "year_range": (min_year, max_year),
        "show_thumbnails": True,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def select_talk(index: int) -> None:
    idx = int(index)
    st.session_state["selected_talk"] = idx
    history = [i for i in st.session_state["history"] if i != idx]
    st.session_state["history"] = [idx] + history[:7]


def handle_select_talk(index: int, title: str, toast_msg: str | None = None) -> None:
    select_talk(index)
    st.toast(toast_msg or f"Selected '{truncate_text(title, 40)}' — open Recommendations tab to explore matches.")


def handle_surprise_me(catalog_size: int) -> None:
    if catalog_size > 0:
        select_talk(random.randint(0, catalog_size - 1))
        st.toast("Picked a random talk — open Recommendations to explore!")


def clear_selected_talk() -> None:
    st.session_state["selected_talk"] = None


def clear_watchlist() -> None:
    st.session_state["saved_talks"] = []


def load_more_discover() -> None:
    st.session_state["discover_limit"] += 9


def toggle_save_talk(index: int, title: str) -> None:
    idx = int(index)
    saved = list(st.session_state["saved_talks"])
    if idx in saved:
        saved.remove(idx)
        st.session_state["saved_talks"] = saved
        st.toast(f"Removed '{truncate_text(title, 42)}' from watchlist.")
    else:
        saved.append(idx)
        st.session_state["saved_talks"] = saved
        st.toast(f"Saved '{truncate_text(title, 42)}' to watchlist.")


def set_category(category: str) -> None:
    st.session_state["category_choice"] = category
    st.session_state["discover_limit"] = 9


def reset_filters(min_year: int, max_year: int) -> None:
    st.session_state["search_query"] = ""
    st.session_state["category_choice"] = "All topics"
    st.session_state["duration_filter"] = "Any duration"
    st.session_state["min_views_label"] = "All talks"
    st.session_state["sort_by"] = "Most viewed"
    st.session_state["year_range"] = (min_year, max_year)
    st.session_state["discover_limit"] = 9


# ---------------------------- UI Components ----------------------------
def render_talk_card(
    df: pd.DataFrame,
    index: int,
    key_prefix: str,
    show_thumbnails: bool = True,
    score: float | None = None,
    content_score: float | None = None,
    shared_keywords: list[str] | None = None,
    is_curated: bool = False,
    rank: int | None = None,
) -> None:
    row = df.iloc[index]
    title = safe_text(row["talk__name"], "Untitled TED Talk")
    speaker = safe_text(row["speaker__name"], "Unknown Speaker")
    duration = format_duration(row["duration_num"])
    views = format_views(row["view_count_num"])
    year = int(row["year_num"])
    tags = row["parsed_tags"][:3] if isinstance(row["parsed_tags"], list) else []
    primary_topic = tags[0].title() if tags else "TED Talk"
    description = truncate_text(safe_text(row["talk__description"], "No description available."), 118)
    url = safe_text(row["url__webpage"], "")
    photo = safe_text(row["url__photo__talk"], "")
    is_saved = index in st.session_state["saved_talks"]
    is_selected = st.session_state["selected_talk"] == index

    with st.container(border=True):
        if show_thumbnails and photo.startswith("http"):
            rank_badge = f'<span class="card-rank-pill">#{rank} MATCH</span>' if rank is not None else ""
            curated_badge = '<span class="card-curated-pill">★ TED CURATED</span>' if is_curated else ""
            dur_badge = f'<span class="card-dur-pill">{html.escape(duration)}</span>'
            st.markdown(
                f"""
                <div class="card-thumb-wrap">
                    <img src="{html.escape(photo)}" alt="{html.escape(title)}" loading="lazy" />
                    {rank_badge}
                    {curated_badge}
                    {dur_badge}
                </div>
                """,
                unsafe_allow_html=True,
            )

        kicker_parts = []
        if rank is not None and not (show_thumbnails and photo.startswith("http")):
            kicker_parts.append(f"#{rank}")
        kicker_parts.append(primary_topic)
        if year > 0:
            kicker_parts.append(str(year))
        curated_inline = (
            '<span class="curated-inline-badge">★ TED Curated</span>'
            if is_curated and not (show_thumbnails and photo.startswith("http"))
            else ""
        )

        st.markdown(
            f'<div class="card-kicker">{html.escape(" · ".join(kicker_parts))}{curated_inline}</div>'
            f'<div class="card-title">{html.escape(truncate_text(title, 66))}</div>'
            f'<div class="card-meta">{html.escape(truncate_text(speaker, 32))} · {html.escape(views)} · {html.escape(duration)}</div>',
            unsafe_allow_html=True,
        )

        if score is not None:
            pct = min(max(float(score), 0.0), 1.0) * 100.0
            sub_txt = (
                f"Text {min(max(float(content_score), 0.0), 1.0) * 100:.1f}% + TED link"
                if (is_curated and content_score is not None)
                else "TF-IDF cosine match"
            )
            st.markdown(
                f"""
                <div class="sim-wrap">
                    <div class="sim-header">
                        <span class="sim-pct">{pct:.1f}% Match</span>
                        <span class="sim-sub">{html.escape(sub_txt)}</span>
                    </div>
                    <div class="sim-track">
                        <div class="sim-fill" style="width: {pct:.1f}%;"></div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if shared_keywords:
                st.markdown(
                    render_chips_html(shared_keywords, css_class="theme-chip", title_case=False),
                    unsafe_allow_html=True,
                )
        else:
            st.markdown(f'<div class="card-desc">{html.escape(description)}</div>', unsafe_allow_html=True)
            if tags:
                st.markdown(render_chips_html(tags, css_class="topic-chip"), unsafe_allow_html=True)

        btn_col1, btn_col2 = st.columns([2, 1])
        with btn_col1:
            label = "✓ Selected" if is_selected else "Explore Similar"
            btn_type = "primary" if not is_selected else "secondary"
            st.button(
                label,
                key=f"{key_prefix}_select_{index}",
                type=btn_type,
                use_container_width=True,
                disabled=is_selected,
                on_click=handle_select_talk,
                args=(index, title),
            )

        with btn_col2:
            save_label = "★ Saved" if is_saved else "☆ Save"
            st.button(
                save_label,
                key=f"{key_prefix}_save_{index}",
                use_container_width=True,
                on_click=toggle_save_talk,
                args=(index, title),
            )

        if url.startswith("http"):
            st.link_button("Watch on TED ↗", url, use_container_width=True)


def render_card_grid(
    df: pd.DataFrame,
    indices: list[int],
    key_prefix: str,
    show_thumbnails: bool = True,
    columns_count: int = 3,
    scores: dict[int, float] | None = None,
    content_scores: dict[int, float] | None = None,
    keywords_map: dict[int, list[str]] | None = None,
    curated_map: dict[int, bool] | None = None,
    ranked: bool = False,
) -> None:
    for start in range(0, len(indices), columns_count):
        row_indices = indices[start : start + columns_count]
        cols = st.columns(columns_count, gap="medium")
        for offset, idx in enumerate(row_indices):
            with cols[offset]:
                render_talk_card(
                    df=df,
                    index=idx,
                    key_prefix=f"{key_prefix}_{start}_{offset}",
                    show_thumbnails=show_thumbnails,
                    score=scores.get(idx) if scores else None,
                    content_score=content_scores.get(idx) if content_scores else None,
                    shared_keywords=keywords_map.get(idx) if keywords_map else None,
                    is_curated=curated_map.get(idx, False) if curated_map else False,
                    rank=(start + offset + 1) if ranked else None,
                )


def render_spotlight_banner(df: pd.DataFrame, spotlight_idx: int, show_thumbnails: bool = True) -> None:
    row = df.iloc[spotlight_idx]
    title = safe_text(row["talk__name"], "Untitled TED Talk")
    speaker = safe_text(row["speaker__name"], "Unknown Speaker")
    speaker_role = safe_text(row["speaker__who_he_is"], "")
    event = safe_text(row["event"], "TED")
    year = int(row["year_num"])
    duration = format_duration(row["duration_num"])
    views = format_views(row["view_count_num"])
    description = truncate_text(safe_text(row["talk__description"], "Explore this featured TED Talk."), 260)
    tags = row["parsed_tags"][:6] if isinstance(row["parsed_tags"], list) else []
    url = safe_text(row["url__webpage"], "")
    photo = safe_text(row["url__photo__talk"], "")
    is_saved = spotlight_idx in st.session_state["saved_talks"]

    with st.container(border=True):
        if show_thumbnails and photo.startswith("http"):
            img_col, info_col = st.columns([1.25, 1.55], gap="large")
            with img_col:
                st.markdown(
                    f"""
                    <div class="hero-thumb-wrap">
                        <img src="{html.escape(photo)}" alt="{html.escape(title)}" />
                        <span class="hero-badge-overlay">Featured Spotlight</span>
                        <span class="hero-duration-overlay">{html.escape(duration)}</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
        else:
            info_col = st.container()

        with info_col:
            kicker = f"{event} · {year}" if year > 0 else event
            speaker_line = f"{speaker} — {speaker_role}" if speaker_role else speaker
            st.markdown(
                f'<div class="hero-kicker">★ {html.escape(kicker)}</div>'
                f'<div class="hero-title">{html.escape(title)}</div>'
                f'<div class="hero-meta"><b>{html.escape(speaker_line)}</b> · {html.escape(views)} · {html.escape(duration)}</div>'
                f'<div class="hero-desc">{html.escape(description)}</div>'
                f'{render_chips_html(tags, css_class="topic-chip")}',
                unsafe_allow_html=True,
            )

            a1, a2, a3 = st.columns([1.25, 1.15, 1.0])
            with a1:
                st.button(
                    "Find Similar Talks",
                    key=f"spotlight_similar_{spotlight_idx}",
                    type="primary",
                    use_container_width=True,
                    on_click=handle_select_talk,
                    args=(spotlight_idx, title, "Recommendations ready — switch to the Recommendations tab."),
                )
            with a2:
                st.button(
                    "★ In Watchlist" if is_saved else "☆ Save to Watchlist",
                    key=f"spotlight_save_{spotlight_idx}",
                    use_container_width=True,
                    on_click=toggle_save_talk,
                    args=(spotlight_idx, title),
                )
            with a3:
                if url.startswith("http"):
                    st.link_button("Watch on TED ↗", url, use_container_width=True)


# ---------------------------- Main App ----------------------------
inject_custom_css()

try:
    engine = load_engine()
    talks_df = engine.df
except Exception as exc:
    st.error(str(exc))
    st.stop()

valid_years = talks_df.loc[talks_df["year_num"] > 0, "year_num"]
MIN_YEAR = int(valid_years.min()) if not valid_years.empty else 1972
MAX_YEAR = int(valid_years.max()) if not valid_years.empty else 2020

init_state(MIN_YEAR, MAX_YEAR)

# ---------------------------- Sidebar Controls ----------------------------
with st.sidebar:
    st.markdown("### 🎛️ TEDFLIX Studio")
    st.caption("Filter the catalog, explore by topic, or jump into a random talk.")

    st.text_input(
        "Search catalog",
        key="search_query",
        placeholder="Title, speaker, tag, or event...",
    )

    st.selectbox("Topic category", CATEGORIES, key="category_choice")

    st.radio(
        "Talk length",
        ["Any duration", "Short (under 8 min)", "Standard (8–15 min)", "Deep dive (15+ min)"],
        key="duration_filter",
    )

    min_views_map = {
        "All talks": 0,
        "500K+ views": 500_000,
        "1M+ views": 1_000_000,
        "5M+ views": 5_000_000,
        "10M+ views": 10_000_000,
    }
    st.selectbox("Minimum views", list(min_views_map.keys()), key="min_views_label")

    st.slider(
        "Recording year",
        min_value=MIN_YEAR,
        max_value=MAX_YEAR,
        key="year_range",
    )

    st.selectbox(
        "Sort order",
        ["Most viewed", "Newest first", "Shortest first", "Longest first", "Alphabetical (A–Z)"],
        key="sort_by",
    )

    st.toggle("Show talk thumbnails", key="show_thumbnails")

    side_c1, side_c2 = st.columns(2)
    with side_c1:
        st.button(
            "🎲 Surprise me",
            use_container_width=True,
            on_click=handle_surprise_me,
            args=(len(talks_df),),
        )
    with side_c2:
        st.button(
            "↺ Reset filters",
            use_container_width=True,
            on_click=reset_filters,
            args=(MIN_YEAR, MAX_YEAR),
        )

    if st.session_state["history"]:
        st.divider()
        st.markdown("#### 🕘 Recently Explored")
        for hist_idx in st.session_state["history"][:6]:
            if 0 <= hist_idx < len(talks_df):
                hist_title = truncate_text(talks_df.iloc[hist_idx]["talk__name"], 34)
                st.button(
                    hist_title,
                    key=f"sidebar_hist_{hist_idx}",
                    use_container_width=True,
                    on_click=select_talk,
                    args=(hist_idx,),
                )


# ---------------------------- Vectorized Filtering (Zero Full-DF Copies) ----------------------------
search_query = st.session_state["search_query"].strip().lower()
category_choice = st.session_state["category_choice"]
duration_filter = st.session_state["duration_filter"]
min_views_val = min_views_map[st.session_state["min_views_label"]]
year_lo, year_hi = st.session_state["year_range"]
sort_by = st.session_state["sort_by"]
show_thumbnails = bool(st.session_state["show_thumbnails"])

filter_sig = (search_query, category_choice, duration_filter, min_views_val, year_lo, year_hi, sort_by)
if st.session_state["last_filter_sig"] != filter_sig:
    st.session_state["discover_limit"] = 9
    st.session_state["last_filter_sig"] = filter_sig

mask = np.ones(len(talks_df), dtype=bool)

if search_query:
    mask &= talks_df["search_blob"].str.contains(search_query, regex=False, na=False).to_numpy()

if category_choice != "All topics":
    mask &= talks_df["category_blob"].str.contains(category_choice.lower(), regex=False, na=False).to_numpy()

if duration_filter == "Short (under 8 min)":
    mask &= (talks_df["duration_num"] > 0).to_numpy() & (talks_df["duration_num"] < 480).to_numpy()
elif duration_filter == "Standard (8–15 min)":
    mask &= (talks_df["duration_num"] >= 480).to_numpy() & (talks_df["duration_num"] <= 900).to_numpy()
elif duration_filter == "Deep dive (15+ min)":
    mask &= (talks_df["duration_num"] > 900).to_numpy()

if min_views_val > 0:
    mask &= (talks_df["view_count_num"] >= min_views_val).to_numpy()

if year_lo > MIN_YEAR or year_hi < MAX_YEAR:
    years_arr = talks_df["year_num"].to_numpy()
    mask &= (years_arr >= year_lo) & (years_arr <= year_hi)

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


# ---------------------------- Top Brand Header & KPI Strip ----------------------------
header_left, header_right = st.columns([2.6, 1.1])
with header_left:
    st.markdown(
        """
        <div class="tedflix-brand">
            <span class="tedflix-logo">TEDFLIX</span>
            <span class="tedflix-pill-tag">TF-IDF + Curated Hybrid</span>
        </div>
        <div class="tedflix-subtitle">
            Discover ideas worth spreading — search 4,600+ TED talks, inspect shared themes, and build a personalized watchlist.
        </div>
        """,
        unsafe_allow_html=True,
    )
with header_right:
    if st.session_state["selected_talk"] is not None and 0 <= int(st.session_state["selected_talk"]) < len(talks_df):
        sel_idx_hdr = int(st.session_state["selected_talk"])
        sel_name_hdr = truncate_text(talks_df.iloc[sel_idx_hdr]["talk__name"], 44)
        sel_spk_hdr = truncate_text(talks_df.iloc[sel_idx_hdr]["speaker__name"], 32)
        st.markdown(
            f"""
            <div class="active-seed-box">
                <div class="active-seed-label">Active Recommendation Seed</div>
                <div class="active-seed-title">{html.escape(sel_name_hdr)}</div>
                <div style="font-size:0.76rem; color:#9CA3AF; margin-top:2px;">{html.escape(sel_spk_hdr)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

avg_minutes = int(talks_df["duration_num"].replace(0, np.nan).mean() // 60) if len(talks_df) else 0
unique_speakers = int(talks_df["speaker__name"].replace("", np.nan).dropna().nunique())
vocab_size = engine.matrix.shape[1]

st.markdown(
    f"""
    <div class="kpi-grid">
        <div class="kpi-card">
            <div class="kpi-label">Catalog Talks</div>
            <div class="kpi-value">{len(talks_df):,}</div>
            <div class="kpi-delta">{len(filtered_indices):,} matching filters</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-label">Speakers</div>
            <div class="kpi-value">{unique_speakers:,}</div>
            <div class="kpi-delta">{MIN_YEAR}–{MAX_YEAR} archive</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-label">Avg. Talk Length</div>
            <div class="kpi-value">{avg_minutes} min</div>
            <div class="kpi-delta">{vocab_size:,} TF-IDF features</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-label">Saved Watchlist</div>
            <div class="kpi-value">{len(st.session_state['saved_talks'])}</div>
            <div class="kpi-delta">Session personalization</div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# ---------------------------- Main Tabs ----------------------------
tab_discover, tab_recommend, tab_watchlist, tab_catalog = st.tabs(
    [
        "✨ Discover",
        "🎯 Recommendations",
        f"⭐ Watchlist ({len(st.session_state['saved_talks'])})",
        "📋 Catalog Explorer",
    ]
)


# -------- Tab 1: Discover --------
with tab_discover:
    # Unified Quick Topic Bar — directly updates session_state["category_choice"]
    st.caption("Quick topic filter (synced with sidebar):")
    chip_cols = st.columns(5)
    for idx_cat, cat_name in enumerate(CATEGORIES):
        with chip_cols[idx_cat % 5]:
            is_active = category_choice == cat_name
            st.button(
                cat_name,
                key=f"quick_cat_{idx_cat}",
                type="primary" if is_active else "secondary",
                use_container_width=True,
                on_click=set_category,
                args=(cat_name,),
            )

    st.write("")

    if not filtered_indices:
        st.warning(
            "No TED Talks match your current filters. Try clearing the search box or clicking 'Reset filters' in the sidebar."
        )
    else:
        spotlight_index = (
            st.session_state["selected_talk"]
            if st.session_state["selected_talk"] in filtered_indices
            else filtered_indices[0]
        )
        render_spotlight_banner(talks_df, spotlight_index, show_thumbnails=show_thumbnails)

        st.subheader("Trending & Matching Talks")
        st.caption(
            f"Showing {min(st.session_state['discover_limit'], len(filtered_indices))} of {len(filtered_indices):,} matching talks"
        )

        visible_indices = filtered_indices[: st.session_state["discover_limit"]]
        render_card_grid(
            talks_df,
            visible_indices,
            key_prefix="discover",
            show_thumbnails=show_thumbnails,
            columns_count=3,
        )

        if len(filtered_indices) > st.session_state["discover_limit"]:
            _, load_mid, _ = st.columns([1, 1, 1])
            with load_mid:
                st.button(
                    "Load 9 more talks",
                    use_container_width=True,
                    on_click=load_more_discover,
                )


# -------- Tab 2: Recommendations --------
with tab_recommend:
    st.subheader("Content-Based & Curated Hybrid Engine")
    st.caption(
        "Rankings combine TF-IDF cosine similarity across titles, descriptions, tags, and transcripts "
        "with an optional boost for TED's editorial related-talk links (no user interaction logs are in this dataset)."
    )

    current_sel = st.session_state["selected_talk"]
    default_idx = (
        int(current_sel)
        if current_sel is not None and 0 <= int(current_sel) < len(talks_df)
        else None
    )

    picker_col, action_col = st.columns([3.2, 1])
    with picker_col:
        chosen_label = st.selectbox(
            "Select a seed TED Talk",
            options=engine.select_labels,
            index=default_idx,
            placeholder="Type to search any talk or speaker...",
        )
        chosen_title = engine.label_to_index.get(chosen_label) if chosen_label is not None else None
    with action_col:
        st.write("")
        if current_sel is not None:
            st.button(
                "Clear Selection",
                use_container_width=True,
                on_click=clear_selected_talk,
            )
        else:
            st.button(
                "🎲 Pick Random Talk",
                use_container_width=True,
                on_click=handle_surprise_me,
                args=(len(talks_df),),
            )

    if chosen_title is not None and chosen_title != current_sel:
        select_talk(int(chosen_title))
        current_sel = int(chosen_title)

    if current_sel is None or not (0 <= int(current_sel) < len(talks_df)):
        st.info("Pick a seed talk above or click 'Explore Similar' on any card in the Discover tab.")
        st.markdown("#### Popular Starting Points")
        top_seeds = talks_df.sort_values("view_count_num", ascending=False).head(6).index.tolist()
        render_card_grid(
            talks_df,
            top_seeds,
            key_prefix="seed_start",
            show_thumbnails=show_thumbnails,
            columns_count=3,
        )
    else:
        selected_idx = int(current_sel)
        sel_row = talks_df.iloc[selected_idx]
        sel_title = safe_text(sel_row["talk__name"], "Untitled TED Talk")
        sel_speaker = safe_text(sel_row["speaker__name"], "Unknown Speaker")
        sel_role = safe_text(sel_row["speaker__who_he_is"], "")
        sel_event = safe_text(sel_row["event"], "TED")
        sel_year = int(sel_row["year_num"])
        sel_duration = format_duration(sel_row["duration_num"])
        sel_views = format_views(sel_row["view_count_num"])
        sel_desc = safe_text(sel_row["talk__description"], "No description available.")
        sel_tags = sel_row["parsed_tags"][:10] if isinstance(sel_row["parsed_tags"], list) else []
        sel_url = safe_text(sel_row["url__webpage"], "")
        sel_photo = safe_text(sel_row["url__photo__talk"], "")
        sel_transcript = safe_text(sel_row["transcript"], "")
        is_saved = selected_idx in st.session_state["saved_talks"]
        curated_count = len(engine.related.get(selected_idx, set()))

        with st.container(border=True):
            if show_thumbnails and sel_photo.startswith("http"):
                seed_img_col, seed_info_col = st.columns([1.05, 1.95], gap="large")
                with seed_img_col:
                    st.markdown(
                        f"""
                        <div class="hero-thumb-wrap">
                            <img src="{html.escape(sel_photo)}" alt="{html.escape(sel_title)}" />
                            <span class="hero-badge-overlay">Active Seed</span>
                            <span class="hero-duration-overlay">{html.escape(sel_duration)}</span>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
            else:
                seed_info_col = st.container()

            with seed_info_col:
                kicker = f"{sel_event} · {sel_year}" if sel_year > 0 else sel_event
                speaker_full = f"{sel_speaker} ({sel_role})" if sel_role else sel_speaker
                st.markdown(
                    f'<div class="hero-kicker">{html.escape(kicker)} · {curated_count} TED Curated Links</div>'
                    f'<div class="hero-title">{html.escape(sel_title)}</div>'
                    f'<div class="hero-meta"><b>{html.escape(speaker_full)}</b> · {html.escape(sel_views)} · {html.escape(sel_duration)}</div>'
                    f'<div class="hero-desc">{html.escape(sel_desc)}</div>'
                    f'{render_chips_html(sel_tags, css_class="topic-chip")}',
                    unsafe_allow_html=True,
                )

                act1, act2, _ = st.columns([1.1, 1.1, 1.3])
                with act1:
                    if sel_url.startswith("http"):
                        st.link_button("Watch on TED ↗", sel_url, use_container_width=True)
                with act2:
                    st.button(
                        "★ Remove from Watchlist" if is_saved else "☆ Save to Watchlist",
                        key=f"rec_save_{selected_idx}",
                        use_container_width=True,
                        on_click=toggle_save_talk,
                        args=(selected_idx, sel_title),
                    )

            if sel_transcript:
                word_cnt = len(sel_transcript.split())
                with st.expander(f"Read transcript excerpt ({word_cnt:,} words)"):
                    st.write(truncate_text(sel_transcript, 2200))

        st.write("")
        ctrl1, ctrl2, ctrl3 = st.columns([1.4, 1.4, 1.0])
        with ctrl1:
            top_n = st.slider("Number of recommendations", min_value=3, max_value=15, value=6, step=3)
        with ctrl2:
            ranking_mode = st.radio(
                "Ranking mode",
                ["Hybrid (TF-IDF + TED Links)", "Pure Content (TF-IDF only)"],
                horizontal=True,
            )
        with ctrl3:
            st.write("")
            exclude_same = st.checkbox("Exclude same speaker", value=False)

        use_hybrid = ranking_mode.startswith("Hybrid")
        recs_df = engine.recommend_by_index(
            selected_idx,
            top_n=top_n,
            hybrid=use_hybrid,
            hybrid_boost=HYBRID_RELATED_BOOST,
            exclude_same_speaker=exclude_same,
            include_keywords=True,
        )

        if recs_df.empty:
            st.info("No closely matching talks were found under the current settings.")
        else:
            st.subheader("More Like This")
            rec_indices = recs_df["catalog_index"].tolist()
            score_map = dict(zip(rec_indices, recs_df["similarity_score"].tolist()))
            content_map = dict(zip(rec_indices, recs_df["content_score"].tolist()))
            kw_map = dict(zip(rec_indices, recs_df["shared_keywords"].tolist()))
            curated_map = dict(zip(rec_indices, recs_df["is_curated_related"].tolist()))
            render_card_grid(
                talks_df,
                rec_indices,
                key_prefix="similar_rec",
                show_thumbnails=show_thumbnails,
                columns_count=3,
                scores=score_map,
                content_scores=content_map,
                keywords_map=kw_map,
                curated_map=curated_map if use_hybrid else None,
                ranked=True,
            )


# -------- Tab 3: Saved Watchlist --------
with tab_watchlist:
    saved_ids = [i for i in st.session_state["saved_talks"] if 0 <= i < len(talks_df)]
    if not saved_ids:
        st.info("Your watchlist is empty. Click '☆ Save' on any talk card to build a personal session playlist.")
    else:
        saved_subset = talks_df.iloc[saved_ids]
        total_watch_mins = int(saved_subset["duration_num"].sum() // 60)
        tag_counter: Counter[str] = Counter()
        for tlist in saved_subset["parsed_tags"]:
            if isinstance(tlist, list):
                tag_counter.update(t.lower() for t in tlist)
        top_profile_tags = [t for t, _ in tag_counter.most_common(6)]

        top_bar1, top_bar2, top_bar3 = st.columns([2.2, 1, 1])
        with top_bar1:
            st.subheader(f"Your Watchlist ({len(saved_ids)} talks · ~{total_watch_mins} min)")
            if top_profile_tags:
                st.markdown(
                    '<span style="font-size:0.82rem; color:#9CA3AF;">Your recurring topics:</span>'
                    + render_chips_html(top_profile_tags, css_class="theme-chip"),
                    unsafe_allow_html=True,
                )
        with top_bar2:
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
                "⬇ Download CSV",
                data=export_df.to_csv(index=False).encode("utf-8"),
                file_name="tedflix_watchlist.csv",
                mime="text/csv",
                use_container_width=True,
            )
        with top_bar3:
            st.button(
                "🗑 Clear Watchlist",
                use_container_width=True,
                on_click=clear_watchlist,
            )

        render_card_grid(
            talks_df,
            saved_ids,
            key_prefix="watchlist",
            show_thumbnails=show_thumbnails,
            columns_count=3,
        )

        st.divider()
        st.subheader("Recommended From Your Watchlist")
        st.caption(
            "Computed from the combined TF-IDF centroid of all talks in your watchlist, with a light boost for TED-curated neighbors."
        )
        centroid_recs = engine.recommend_for_watchlist(saved_ids, top_n=6, hybrid=True, include_keywords=True)
        if centroid_recs:
            c_indices = [r["index"] for r in centroid_recs]
            c_scores = {r["index"]: r["score"] for r in centroid_recs}
            c_content = {r["index"]: r["content_score"] for r in centroid_recs}
            c_keywords = {r["index"]: r["keywords"] for r in centroid_recs}
            c_curated = {r["index"]: r["is_curated_related"] for r in centroid_recs}
            render_card_grid(
                talks_df,
                c_indices,
                key_prefix="watchlist_recs",
                show_thumbnails=show_thumbnails,
                columns_count=3,
                scores=c_scores,
                content_scores=c_content,
                keywords_map=c_keywords,
                curated_map=c_curated,
                ranked=True,
            )
        else:
            st.info("Save a few more diverse talks to unlock multi-talk recommendations.")


# -------- Tab 4: Catalog Explorer --------
with tab_catalog:
    st.subheader("Full Filtered Catalog")
    st.caption(f"Displaying {len(filtered_view):,} talks matching your sidebar filters. Click any column header to sort.")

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
        "tags_display": st.column_config.TextColumn("Top Tags", width="medium"),
        "url__webpage": st.column_config.LinkColumn("TED Link", display_text="Watch ↗"),
    }
    if show_thumbnails:
        col_config["url__photo__talk"] = st.column_config.ImageColumn("Preview", width="small")
    else:
        table_df = table_df.drop(columns=["url__photo__talk"])

    st.dataframe(
        table_df,
        use_container_width=True,
        hide_index=True,
        column_config=col_config,
    )


# ---------------------------- Footer ----------------------------
st.divider()
st.caption(
    "TEDFLIX · Content-based TED Talks discovery powered by TF-IDF cosine similarity and TED-curated related links. "
    "Watchlist data lives in your active browser session."
)
