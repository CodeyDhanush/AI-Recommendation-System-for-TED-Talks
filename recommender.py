"""Shared TF-IDF configuration and TED Talks recommendation engine."""
from __future__ import annotations

import ast
import re
from difflib import get_close_matches
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import load_npz
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"

FEATURES_PATH = DATA_DIR / "ted_talks_features.csv"
APP_DATA_PATH = DATA_DIR / "ted_talks_app.csv.gz"
PROCESSED_PATH = DATA_DIR / "ted_talks_processed.csv"
VECTORIZER_PATH = MODELS_DIR / "tfidf_vectorizer.joblib"
MATRIX_PATH = MODELS_DIR / "tfidf_matrix.npz"

APP_DATA_COLUMNS = (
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
    "url__photo__speaker",
    "transcript",
    "view_count",
    "duration",
    "related_talks",
)

HYBRID_RELATED_BOOST = 0.12

# Single source of truth for TF-IDF feature generation across scripts and fallback paths.
TFIDF_CONFIG = {
    "lowercase": True,
    "strip_accents": "unicode",
    "stop_words": "english",
    "ngram_range": (1, 2),
    "max_features": 10_000,
    "max_df": 0.95,
    "sublinear_tf": True,
    "token_pattern": r"(?u)\b(?:[a-zA-Z][a-zA-Z0-9_]+|[a-zA-Z])\b",
    "dtype": np.float32,
}

# Meaningful two-character domain terms preserved in keyword explanations.
SHORT_ALLOWED_TERMS = {"ai", "vr", "ar", "ml", "iq", "uk", "us", "eu", "un", "3d", "5g", "tv", "dna"}


def _is_clean_keyword(term: str) -> bool:
    """Reject contraction fragments like 'd say' or 's going' while keeping domain acronyms."""
    parts = term.lower().split()
    if not parts:
        return False
    if any(len(p) == 1 for p in parts):
        return False
    if len(parts) == 1 and len(parts[0]) <= 2:
        return parts[0] in SHORT_ALLOWED_TERMS
    return True


def make_tfidf_vectorizer(doc_count: int) -> TfidfVectorizer:
    """Create a TfidfVectorizer with the project's canonical configuration."""
    return TfidfVectorizer(
        min_df=2 if doc_count >= 20 else 1,
        **TFIDF_CONFIG,
    )


def parse_tags(raw_tags, limit: int | None = None) -> list[str]:
    """Parse stringified Python list or delimiter-separated tags into clean strings."""
    if raw_tags is None or (isinstance(raw_tags, float) and np.isnan(raw_tags)):
        return []
    raw = str(raw_tags).strip()
    if not raw:
        return []
    try:
        parsed = ast.literal_eval(raw)
        if isinstance(parsed, (list, tuple, set)):
            tags = [str(x).strip() for x in parsed if str(x).strip()]
            return tags[:limit] if limit is not None else tags
    except (ValueError, SyntaxError):
        pass
    parts = re.split(r"[,;|]", raw.strip("[]"))
    cleaned = [p.strip().strip("'\"") for p in parts]
    tags = [t for t in cleaned if t]
    return tags[:limit] if limit is not None else tags


def build_related_links(df: pd.DataFrame) -> dict[int, set[int]]:
    """Map row index -> set of curated TED related-talk row indices."""
    if "talk__id" not in df.columns or "related_talks" not in df.columns:
        return {}
    id_to_index = {str(v): i for i, v in enumerate(df["talk__id"])}
    result: dict[int, set[int]] = {}
    for i, raw in enumerate(df["related_talks"].fillna("")):
        try:
            items = ast.literal_eval(raw) if isinstance(raw, str) and raw.strip() else []
        except (ValueError, SyntaxError):
            items = []
        neighbors: set[int] = set()
        if isinstance(items, list):
            for item in items:
                if isinstance(item, dict):
                    tid = str(item.get("id", ""))
                    if tid in id_to_index:
                        j = id_to_index[tid]
                        if i != j:
                            neighbors.add(j)
        result[i] = neighbors
    return result


def extract_shared_keywords(
    feature_names: np.ndarray,
    matrix,
    idx_a: int,
    idx_b: int,
    top_k: int = 4,
) -> list[str]:
    """Extract top shared TF-IDF terms between two sparse rows without dense conversion."""
    if feature_names is None or matrix is None:
        return []
    try:
        overlap = matrix[idx_a].multiply(matrix[idx_b]).tocoo()
        if overlap.nnz == 0:
            return []
        order = np.argsort(overlap.data)[::-1]
        keywords: list[str] = []
        for pos in order:
            if overlap.data[pos] <= 0:
                break
            term = str(feature_names[overlap.col[pos]]).strip()
            if _is_clean_keyword(term):
                keywords.append(term)
                if len(keywords) >= top_k:
                    break
        return keywords
    except Exception:
        return []


def extract_profile_keywords(
    feature_names: np.ndarray,
    profile_vec: np.ndarray,
    matrix,
    cand_idx: int,
    top_k: int = 4,
) -> list[str]:
    """Extract top shared TF-IDF terms between a dense profile vector and a sparse row."""
    if feature_names is None or matrix is None:
        return []
    try:
        cand_row = matrix[cand_idx].tocoo()
        if cand_row.nnz == 0:
            return []
        weights = cand_row.data * profile_vec[cand_row.col]
        order = np.argsort(weights)[::-1]
        keywords: list[str] = []
        for pos in order:
            if weights[pos] <= 0:
                break
            term = str(feature_names[cand_row.col[pos]]).strip()
            if _is_clean_keyword(term):
                keywords.append(term)
                if len(keywords) >= top_k:
                    break
        return keywords
    except Exception:
        return []


class TEDTalkRecommender:
    """Content-based + TED curated-link hybrid recommender."""

    def __init__(
        self,
        data_path: Path | None = None,
        vectorizer_path: Path | None = None,
        matrix_path: Path | None = None,
        usecols: list[str] | None = None,
        allow_fallback_fit: bool = False,
    ):
        data_file = data_path or next(
            (p for p in (FEATURES_PATH, APP_DATA_PATH, PROCESSED_PATH) if p.exists()),
            FEATURES_PATH,
        )
        vec_file = vectorizer_path or VECTORIZER_PATH
        mat_file = matrix_path or MATRIX_PATH

        if not data_file.exists():
            raise FileNotFoundError(
                f"{data_file} not found. Run Module 2 and 03_feature_engineering.py first."
            )

        if usecols is not None:
            available = set(pd.read_csv(data_file, nrows=0).columns)
            cols_to_read = [c for c in usecols if c in available]
            self.df = pd.read_csv(data_file, usecols=cols_to_read, low_memory=False)
        else:
            self.df = pd.read_csv(data_file, low_memory=False)

        self.df = self.df.reset_index(drop=True)
        if "talk__name" not in self.df.columns:
            self.df["talk__name"] = ""
        self.df["talk__name"] = self.df["talk__name"].fillna("").astype(str)

        if vec_file.exists() and mat_file.exists():
            self.vectorizer = joblib.load(vec_file)
            self.matrix = load_npz(mat_file)
            self.feature_names = np.asarray(self.vectorizer.get_feature_names_out())
            if len(self.df) != self.matrix.shape[0]:
                if allow_fallback_fit:
                    self._fit_fallback()
                else:
                    raise ValueError("CSV row order/count does not match saved TF-IDF matrix.")
            elif self.matrix.shape[1] != len(self.feature_names):
                if allow_fallback_fit:
                    self._fit_fallback()
                else:
                    raise ValueError("Saved TF-IDF matrix does not match its vectorizer.")
        elif allow_fallback_fit:
            self._fit_fallback()
        else:
            missing = [str(p) for p in (vec_file, mat_file) if not p.exists()]
            raise FileNotFoundError(
                f"Missing model artifacts: {', '.join(missing)}. Run 03_feature_engineering.py first."
            )

        # TED's curated related-talk links are editorial edges, not user logs.
        # Keep them separate from collaborative filtering and apply as a modest optional boost.
        self.related = build_related_links(self.df)
        self._search_cache: dict[str, pd.Series] | None = None

    def _get_search_fields(self) -> dict[str, pd.Series]:
        """Lazily precompute lowercased metadata series for fast repeated searches."""
        if self._search_cache is not None and len(self._search_cache["titles_lower"]) == len(self.df):
            return self._search_cache

        titles_lower = self.df["talk__name"].fillna("").astype(str).str.lower()
        cache: dict[str, pd.Series] = {"titles_lower": titles_lower}
        meta_blob = titles_lower

        if "speaker__name" in self.df.columns:
            speakers_lower = self.df["speaker__name"].fillna("").astype(str).str.lower()
            cache["speakers_lower"] = speakers_lower
            meta_blob = meta_blob + " " + speakers_lower
        if "talks__tags" in self.df.columns:
            tags_lower = self.df["talks__tags"].fillna("").astype(str).str.lower()
            cache["tags_lower"] = tags_lower
            meta_blob = meta_blob + " " + tags_lower
        if "event" in self.df.columns:
            cache["events_lower"] = self.df["event"].fillna("").astype(str).str.lower()

        cache["meta_blob"] = meta_blob
        self._search_cache = cache
        return cache

    def _fit_fallback(self) -> None:
        if "combined_text" in self.df.columns:
            texts = self.df["combined_text"].fillna("").astype(str).tolist()
        else:
            cols = [c for c in ["talk__name", "talk__description", "talks__tags", "transcript"] if c in self.df.columns]
            texts = self.df[cols].fillna("").astype(str).agg(" ".join, axis=1).tolist()
        self.vectorizer = make_tfidf_vectorizer(len(texts))
        self.matrix = self.vectorizer.fit_transform(texts)
        self.feature_names = np.asarray(self.vectorizer.get_feature_names_out())

    def search_titles(self, query: str, limit: int = 8) -> list[int]:
        q = str(query).strip().lower()
        if not q:
            return []
        titles = self.df["talk__name"].tolist()
        exact = [i for i, t in enumerate(titles) if t.lower() == q]
        if exact:
            return exact[:limit]
        partial = [i for i, t in enumerate(titles) if q in t.lower()]
        if partial:
            return partial[:limit]

        lower_to_indices: dict[str, list[int]] = {}
        for i, t in enumerate(titles):
            lower_to_indices.setdefault(t.lower(), []).append(i)
        matched_titles = get_close_matches(q, list(lower_to_indices.keys()), n=limit, cutoff=0.45)
        results: list[int] = []
        for mt in matched_titles:
            for idx in lower_to_indices[mt]:
                results.append(idx)
                if len(results) >= limit:
                    return results
        return results

    def search_talks(self, query: str, limit: int = 100) -> list[tuple[int, float]]:
        """Hybrid TF-IDF + lexical search across titles, speakers, tags, descriptions, and transcripts."""
        q_raw = str(query or "").strip()
        if not q_raw:
            return []
        q_lower = q_raw.lower()
        q_tokens = [tok for tok in re.findall(r"[a-z0-9]+", q_lower) if len(tok) > 1]

        # 1. TF-IDF semantic/content similarity across the full 10k-feature matrix
        q_vec = self.vectorizer.transform([q_raw])
        scores = cosine_similarity(q_vec, self.matrix).ravel().astype(np.float64)

        # 2. Lexical boosts on precomputed lowercased metadata fields
        fields = self._get_search_fields()
        titles_lower = fields["titles_lower"]
        scores += np.where(titles_lower.eq(q_lower), 2.0, 0.0)
        scores += np.where(titles_lower.str.contains(q_lower, regex=False, na=False), 0.85, 0.0)

        if "speakers_lower" in fields:
            speakers_lower = fields["speakers_lower"]
            scores += np.where(speakers_lower.eq(q_lower), 1.4, 0.0)
            scores += np.where(speakers_lower.str.contains(q_lower, regex=False, na=False), 0.75, 0.0)

        if "tags_lower" in fields:
            scores += np.where(fields["tags_lower"].str.contains(q_lower, regex=False, na=False), 0.45, 0.0)

        if "events_lower" in fields:
            scores += np.where(fields["events_lower"].str.contains(q_lower, regex=False, na=False), 0.35, 0.0)

        if len(q_tokens) > 1:
            meta_blob = fields["meta_blob"]
            token_hits = np.zeros(len(self.df), dtype=np.float64)
            for tok in q_tokens:
                pattern = rf"\b{re.escape(tok)}\b"
                token_hits += meta_blob.str.contains(pattern, regex=True, na=False).to_numpy(dtype=np.float64)
            scores += 0.35 * (token_hits / len(q_tokens))

        nonzero_idx = np.flatnonzero(scores > 0.03)
        if len(nonzero_idx) == 0:
            # Fallback to fuzzy title match when query has typos
            fuzzy = self.search_titles(q_raw, limit=min(limit, 12))
            return [(idx, 0.25) for idx in fuzzy]

        ranked = nonzero_idx[np.argsort(scores[nonzero_idx])[::-1][:limit]]
        return [(int(i), float(scores[i])) for i in ranked]

    def score_all_for_index(
        self,
        index: int,
        hybrid: bool = True,
        hybrid_boost: float = HYBRID_RELATED_BOOST,
    ) -> tuple[np.ndarray, np.ndarray, set[int]]:
        """Return (final_scores, content_scores, curated_neighbors) for a seed talk."""
        idx = int(index)
        if not 0 <= idx < len(self.df):
            raise IndexError("Invalid talk index.")

        content_scores = cosine_similarity(self.matrix[idx], self.matrix).ravel()
        content_scores[idx] = -1.0
        final_scores = content_scores.copy()
        neighbors = self.related.get(idx, set())

        if hybrid and neighbors:
            for j in neighbors:
                final_scores[j] = min(max(float(final_scores[j]), 0.0) + hybrid_boost, 1.0)
        return final_scores, content_scores, neighbors

    def recommend_by_index(
        self,
        index: int,
        top_n: int = 5,
        hybrid: bool = True,
        hybrid_boost: float = HYBRID_RELATED_BOOST,
        exclude_same_speaker: bool = False,
        include_keywords: bool = False,
    ) -> pd.DataFrame:
        idx = int(index)
        if not 0 <= idx < len(self.df):
            raise IndexError("Invalid talk index.")

        k = min(max(1, int(top_n)), len(self.df) - 1)
        scores, content_scores, neighbors = self.score_all_for_index(
            idx, hybrid=hybrid, hybrid_boost=hybrid_boost
        )
        order = np.argsort(scores)[::-1]

        selected_speaker = ""
        if exclude_same_speaker and "speaker__name" in self.df.columns:
            selected_speaker = str(self.df.iloc[idx]["speaker__name"] or "").strip().lower()

        chosen_ids: list[int] = []
        for cand in order:
            cand_idx = int(cand)
            if scores[cand_idx] <= 0:
                break
            if exclude_same_speaker and selected_speaker:
                cand_speaker = str(self.df.iloc[cand_idx]["speaker__name"] or "").strip().lower()
                if cand_speaker == selected_speaker:
                    continue
            chosen_ids.append(cand_idx)
            if len(chosen_ids) >= k:
                break

        out = self.df.iloc[chosen_ids].copy().reset_index(drop=True)
        out.insert(0, "rank", range(1, len(out) + 1))
        out["catalog_index"] = chosen_ids
        out["content_score"] = np.clip(content_scores[chosen_ids], 0.0, 1.0)
        out["similarity_score"] = np.clip(scores[chosen_ids], 0.0, 1.0)
        out["similarity_percentage"] = (out["similarity_score"] * 100).round(2)
        out["is_curated_related"] = [cid in neighbors for cid in chosen_ids]
        if include_keywords:
            out["shared_keywords"] = [
                extract_shared_keywords(self.feature_names, self.matrix, idx, cid)
                for cid in chosen_ids
            ]
        return out

    def recommend_for_watchlist(
        self,
        saved_indices: list[int],
        top_n: int = 6,
        hybrid: bool = True,
        hybrid_boost: float = HYBRID_RELATED_BOOST,
        include_keywords: bool = True,
    ) -> list[dict]:
        """Recommend talks matching the combined TF-IDF centroid of saved talks."""
        valid_indices = [int(i) for i in saved_indices if 0 <= int(i) < len(self.df)]
        if not valid_indices:
            return []

        centroid = np.asarray(self.matrix[valid_indices].mean(axis=0), dtype=np.float32)
        if centroid.ndim == 1:
            centroid = centroid.reshape(1, -1)
        content_scores = cosine_similarity(centroid, self.matrix).ravel()
        scores = content_scores.copy()

        curated_union: set[int] = set()
        if hybrid:
            for s_idx in valid_indices:
                curated_union.update(self.related.get(s_idx, set()))
            curated_union.difference_update(valid_indices)
            for j in curated_union:
                scores[j] = min(max(float(scores[j]), 0.0) + (hybrid_boost * 0.65), 1.0)

        for i in valid_indices:
            scores[i] = -1.0

        order = np.argsort(scores)[::-1]
        profile_flat = centroid.ravel()
        results: list[dict] = []
        for cand in order:
            cand_idx = int(cand)
            score = float(scores[cand_idx])
            if score <= 0:
                break
            item = {
                "index": cand_idx,
                "score": min(max(score, 0.0), 1.0),
                "content_score": min(max(float(content_scores[cand_idx]), 0.0), 1.0),
                "is_curated_related": cand_idx in curated_union,
                "keywords": (
                    extract_profile_keywords(self.feature_names, profile_flat, self.matrix, cand_idx)
                    if include_keywords
                    else []
                ),
            }
            results.append(item)
            if len(results) >= top_n:
                break
        return results

    def recommend(self, title: str, top_n: int = 5, hybrid: bool = True):
        matches = self.search_titles(title, limit=1)
        if not matches:
            return None, self.search_titles(title, limit=5)
        return self.recommend_by_index(matches[0], top_n=top_n, hybrid=hybrid), matches[0]
