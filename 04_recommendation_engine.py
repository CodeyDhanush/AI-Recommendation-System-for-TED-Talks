"""Module 4: CLI entrypoint and re-export of TEDTalkRecommender."""
from pathlib import Path
import sys

_ROOT = str(Path(__file__).resolve().parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from recommender import TEDTalkRecommender

__all__ = ["TEDTalkRecommender"]


if __name__ == "__main__":
    engine = TEDTalkRecommender()
    query = input("Enter a TED Talk title: ").strip()
    results, info = engine.recommend(query, top_n=5)
    if results is None:
        suggestions = [engine.df.iloc[i]["talk__name"] for i in info]
        print("No match. Suggestions:", suggestions)
    else:
        display_cols = [
            c
            for c in ["rank", "talk__name", "speaker__name", "similarity_percentage", "is_curated_related"]
            if c in results.columns
        ]
        print(results[display_cols].to_string(index=False))
