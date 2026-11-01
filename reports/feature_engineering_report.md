# Module 3 — Feature Engineering Report

- Input file: `data\ted_talks_processed.csv`
- Usable talks: 4,609
- Vocabulary size: 50,000
- TF-IDF matrix shape: 4,609 × 50,000
- Non-zero values: 2,391,816
- `ngram_range`: (1, 2)
- `max_features`: 50,000
- `min_df`: 2
- Stop words: English
- Matrix format: sparse CSR, saved as `.npz`

## Outputs
- `models\tfidf_vectorizer.joblib`
- `models\tfidf_matrix.npz`
- `data\ted_talks_features.csv`
- `reports\figures\tfidf_top_terms.png`

## Notes
The metadata CSV row order matches the TF-IDF matrix row order. Keep these files together.
The model uses content-based text features; this notebook does not establish user preference or collaborative-filtering signals.
