"""Module 5: Offline ranking evaluation using both shared-tag proxies and curated-link holdout."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

_ROOT = str(Path(__file__).resolve().parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from recommender import HYBRID_RELATED_BOOST, REPORTS_DIR, TEDTalkRecommender, parse_tags


def ranking_metrics(ranked: list[int], relevant: set[int], k: int) -> tuple[float, float, float, float, float]:
    top = ranked[:k]
    hits = np.array([int(i in relevant) for i in top], dtype=float)
    precision = float(hits.sum() / k)
    recall = float(hits.sum() / max(len(relevant), 1))
    hit_rate = float(hits.sum() > 0)
    discounts = 1.0 / np.log2(np.arange(2, len(hits) + 2))
    dcg = float((hits * discounts).sum())
    ideal = float(discounts[: min(len(relevant), k)].sum())
    ndcg = dcg / ideal if ideal else 0.0
    precision_at_hits = [hits[: i + 1].sum() / (i + 1) for i, v in enumerate(hits) if v]
    ap = float(np.sum(precision_at_hits) / min(len(relevant), k)) if relevant else 0.0
    return precision, recall, hit_rate, ndcg, ap


def evaluate_all(ks: tuple[int, ...] = (5, 10), sample_size: int = 100) -> tuple[pd.DataFrame, pd.DataFrame]:
    engine = TEDTalkRecommender(usecols=["talk__id", "talk__name", "talks__tags", "related_talks"])
    if "talks__tags" not in engine.df.columns:
        raise ValueError("talks__tags column is required for proxy evaluation.")

    tags = [{t.lower() for t in parse_tags(v)} for v in engine.df["talks__tags"]]
    eligible = np.array([i for i, t in enumerate(tags) if t])
    if not len(eligible):
        raise ValueError("No usable tags for proxy evaluation.")

    rng = np.random.default_rng(42)
    chosen = rng.choice(eligible, min(sample_size, len(eligible)), replace=False)

    tag_values: dict[tuple[str, int], list[tuple[float, float, float, float, float]]] = {
        (mode, k): [] for mode in ("content", "hybrid") for k in ks
    }
    curated_values: dict[int, list[tuple[float, float, float, float, float]]] = {k: [] for k in ks}

    for i in chosen:
        idx = int(i)
        relevant_tags = {j for j, t in enumerate(tags) if j != idx and tags[idx].intersection(t)}
        content_scores, _, neighbors = engine.score_all_for_index(idx, hybrid=False)
        hybrid_scores, _, _ = engine.score_all_for_index(idx, hybrid=True, hybrid_boost=HYBRID_RELATED_BOOST)

        ranked_content = np.argsort(content_scores)[::-1].tolist()
        ranked_hybrid = np.argsort(hybrid_scores)[::-1].tolist()

        if relevant_tags:
            for k in ks:
                tag_values[("content", k)].append(ranking_metrics(ranked_content, relevant_tags, k))
                tag_values[("hybrid", k)].append(ranking_metrics(ranked_hybrid, relevant_tags, k))

        # Non-leaky editorial retrieval benchmark: pure TF-IDF predicting TED's curated links
        # (related_talks is NOT part of combined_text).
        if neighbors:
            for k in ks:
                curated_values[k].append(ranking_metrics(ranked_content, neighbors, k))

    tag_rows = []
    for k in ks:
        for mode in ("content", "hybrid"):
            scores = tag_values[(mode, k)]
            if not scores:
                continue
            means = np.asarray(scores).mean(axis=0)
            tag_rows.append(
                {
                    "Model": mode,
                    "K": k,
                    "Evaluated talks": len(scores),
                    "Proxy Precision@K": means[0],
                    "Proxy Recall@K": means[1],
                    "Proxy Hit Rate@K": means[2],
                    "Proxy NDCG@K": means[3],
                    "Proxy MAP@K": means[4],
                }
            )

    curated_rows = []
    for k in ks:
        scores = curated_values[k]
        if not scores:
            continue
        means = np.asarray(scores).mean(axis=0)
        curated_rows.append(
            {
                "Model": "content (zero-leakage)",
                "K": k,
                "Evaluated talks": len(scores),
                "Curated Precision@K": means[0],
                "Curated Recall@K": means[1],
                "Curated Hit Rate@K": means[2],
                "Curated NDCG@K": means[3],
                "Curated MAP@K": means[4],
            }
        )

    return pd.DataFrame(tag_rows), pd.DataFrame(curated_rows)


def _df_to_markdown(df: pd.DataFrame) -> str:
    header = "| " + " | ".join(df.columns) + " |\n"
    divider = "| " + " | ".join(["---"] * len(df.columns)) + " |\n"
    body = "".join(
        "| "
        + " | ".join(f"{v:.4f}" if isinstance(v, (float, np.floating)) else str(v) for v in row)
        + " |\n"
        for row in df.itertuples(index=False, name=None)
    )
    return header + divider + body


if __name__ == "__main__":
    tag_report, curated_report = evaluate_all(ks=(5, 10), sample_size=100)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    tag_report.to_csv(REPORTS_DIR / "recommendation_evaluation_proxy.csv", index=False)

    md_sections = [
        "# Recommendation Evaluation\n",
        "## 1. Shared-Tag Proxy Evaluation (Exploratory)\n",
        _df_to_markdown(tag_report),
        "Shared-tag relevance is an exploratory proxy; tags are also included in model text, "
        "so these values are optimistic and not independent measures of user satisfaction.\n",
    ]
    if not curated_report.empty:
        md_sections.extend(
            [
                "\n## 2. Curated TED Related-Talk Retrieval (Content-Only, Non-Leaky)\n",
                _df_to_markdown(curated_report),
                "Measures how often pure TF-IDF content similarity recovers TED's editorial `related_talks` "
                "edges without using `related_talks` as an input feature.\n",
            ]
        )

    (REPORTS_DIR / "recommendation_evaluation_report.md").write_text(
        "\n".join(md_sections),
        encoding="utf-8",
    )

    print("=== Shared-Tag Proxy Evaluation ===")
    print(tag_report.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    if not curated_report.empty:
        print("\n=== Curated Related-Talk Retrieval (Pure Content, Non-Leaky) ===")
        print(curated_report.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(
        "\nNote: Shared-tag metrics use tags present in model text; curated-link retrieval measures "
        "editorial alignment, not user interaction logs."
    )
