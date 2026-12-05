"""Module 3: Build canonical TF-IDF artifacts and aligned talk metadata."""
from pathlib import Path
import sys

import joblib
import pandas as pd
from scipy.sparse import save_npz

_ROOT = str(Path(__file__).resolve().parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from recommender import (
    APP_DATA_COLUMNS,
    APP_DATA_PATH,
    DATA_DIR,
    FEATURES_PATH,
    MATRIX_PATH,
    MODELS_DIR,
    PROCESSED_PATH,
    REPORTS_DIR,
    TFIDF_CONFIG,
    VECTORIZER_PATH,
    make_tfidf_vectorizer,
)


def main() -> None:
    for folder in (DATA_DIR, MODELS_DIR, REPORTS_DIR):
        folder.mkdir(parents=True, exist_ok=True)

    if not PROCESSED_PATH.exists():
        raise FileNotFoundError(f"{PROCESSED_PATH} not found. Run Module 2 first.")

    df = pd.read_csv(PROCESSED_PATH, low_memory=False)
    if "combined_text" not in df.columns:
        cols = ["talk__name", "talk__description", "talks__tags", "transcript"]
        missing = [c for c in cols if c not in df.columns]
        if missing:
            raise ValueError(f"Missing required columns: {missing}")
        for c in cols:
            df[c] = df[c].fillna("").astype(str)
        df["combined_text"] = df[cols].agg(" ".join, axis=1)

    df["combined_text"] = df["combined_text"].fillna("").astype(str).str.strip()
    df = df[df["combined_text"].ne("")].reset_index(drop=True)
    if df.empty:
        raise ValueError("No non-empty combined_text rows.")

    vectorizer = make_tfidf_vectorizer(len(df))
    matrix = vectorizer.fit_transform(df["combined_text"])
    min_df_val = vectorizer.min_df

    joblib.dump(vectorizer, VECTORIZER_PATH)
    save_npz(MATRIX_PATH, matrix)
    df.to_csv(FEATURES_PATH, index=False, encoding="utf-8")
    app_cols = [c for c in APP_DATA_COLUMNS if c in df.columns]
    df[app_cols].to_csv(APP_DATA_PATH, index=False, compression="gzip", encoding="utf-8")

    density = matrix.nnz / (matrix.shape[0] * matrix.shape[1]) * 100
    (REPORTS_DIR / "feature_engineering_report.md").write_text(
        f"# Feature Engineering Report\n\n"
        f"- Input: `data/ted_talks_processed.csv`\n"
        f"- Documents: {matrix.shape[0]:,}\n"
        f"- Vocabulary size: {matrix.shape[1]:,}\n"
        f"- Non-zero values: {matrix.nnz:,}\n"
        f"- Density: {density:.4f}%\n"
        f"- Vectorizer: TF-IDF, `ngram_range={TFIDF_CONFIG['ngram_range']}`, English stop words, "
        f"`min_df={min_df_val}`, `max_df={TFIDF_CONFIG['max_df']}`, "
        f"`max_features={TFIDF_CONFIG['max_features']:,}`, `sublinear_tf=True`\n\n"
        f"## Outputs\n"
        f"- `models/tfidf_vectorizer.joblib`\n"
        f"- `models/tfidf_matrix.npz`\n"
        f"- `data/ted_talks_features.csv`\n\n"
        f"## Notes\n"
        f"The metadata rows and sparse matrix rows are written from the same filtered frame and preserve the same order. "
        f"These are content features; no user interaction data is available.\n",
        encoding="utf-8",
    )

    (REPORTS_DIR / "feature_engineering_report.txt").write_text(
        f"Documents: {matrix.shape[0]}\n"
        f"Features: {matrix.shape[1]}\n"
        f"Non-zero values: {matrix.nnz}\n"
        f"Density: {density:.4f}%\n",
        encoding="utf-8",
    )

    print(f"Feature engineering complete: {matrix.shape[0]:,} talks, {matrix.shape[1]:,} features.")


if __name__ == "__main__":
    main()
