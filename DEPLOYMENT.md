# Local setup and deployment

## Requirements

- Python 3.10+
- The TED Talk source CSV, placed at `data/TED_Talk.csv`
- Network access only when installing Python packages

## Prepare artifacts

From the repository root, create and activate a virtual environment, install `requirements.txt`, then run the EDA/preprocessing cells in `notebooks/Module_2_EDA.ipynb`. This writes `data/ted_talks_processed.csv`. Run `python 03_feature_engineering.py` to create the aligned feature CSV, vectorizer, sparse matrix and feature report. Run `python 05_evaluation.py` to write proxy metrics to `reports/`.

## Run the app

Run `streamlit run 06_streamlit_app.py`. Streamlit prints a local address; open that address in a browser. The app supports catalog search and filters, selecting a seed talk, hybrid recommendations using text similarity plus TED-curated related links, and a session watchlist. The watchlist is not persistent between sessions.

## Deploy to a server

Include the Python files, `requirements.txt`, `06_streamlit_app.py`, matching files in `models/`, and the feature CSV in `data/`. Keep the model, vectorizer and feature rows from the same feature-engineering run. The source dataset can remain outside the deployed package if the generated feature CSV and model artifacts are present. Start the service with `streamlit run 06_streamlit_app.py --server.address 0.0.0.0`; configure the platform's port and access controls for its environment.

## Known data limitation

The supplied dataset has no user-item events. The app therefore cannot train collaborative filtering. Tag overlap is used only for exploratory proxy evaluation; because tags are included in input text, these scores are not independent evidence of recommendation quality. Collect consented user interactions and define a time-based holdout before making user-behavior claims.
