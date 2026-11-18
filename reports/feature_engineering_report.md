# Feature Engineering Report

- Input: `data/ted_talks_processed.csv`
- Documents: 4,609
- Vocabulary size: 10,000
- Non-zero values: 1,798,377
- Density: 3.9019%
- Vectorizer: TF-IDF, `ngram_range=(1, 2)`, English stop words, `min_df=2`, `max_df=0.95`, `max_features=10,000`, `sublinear_tf=True`

## Outputs
- `models/tfidf_vectorizer.joblib`
- `models/tfidf_matrix.npz`
- `data/ted_talks_features.csv`

## Notes
The metadata rows and sparse matrix rows are written from the same filtered frame and preserve the same order. These are content features; no user interaction data is available.
