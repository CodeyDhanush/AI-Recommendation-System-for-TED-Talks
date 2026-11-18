TED TALKS STREAMLIT MODULES 3-6

Copy the four .py files and requirements.txt into your project ROOT, alongside
your data/, models/, and reports/ folders.

Expected input after Module 2:
    data/ted_talks_processed.csv

Install:
    pip install -r requirements.txt

Run Module 3:
    python 03_feature_engineering.py

Optional terminal test:
    python 04_recommendation_engine.py

Optional evaluation:
    python 05_evaluation.py

Launch website:
    streamlit run 06_streamlit_app.py

Run all commands from the project root (not from notebooks/).

Evaluation note:
Module 5 uses shared tags as proxy relevance because this dataset does not
contain explicit user ratings or ground-truth relevance labels. Metrics are
exploratory and should not be presented as actual user satisfaction scores.
