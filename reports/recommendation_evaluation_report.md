# Recommendation Evaluation

## 1. Shared-Tag Proxy Evaluation (Exploratory)

| Model | K | Evaluated talks | Proxy Precision@K | Proxy Recall@K | Proxy Hit Rate@K | Proxy NDCG@K | Proxy MAP@K |
| --- | --- | --- | --- | --- | --- | --- | --- |
| content | 5 | 100 | 0.9100 | 0.0041 | 1.0000 | 0.9247 | 0.8914 |
| hybrid | 5 | 100 | 0.9360 | 0.0046 | 1.0000 | 0.9385 | 0.9119 |
| content | 10 | 100 | 0.8970 | 0.0082 | 1.0000 | 0.9104 | 0.8590 |
| hybrid | 10 | 100 | 0.9150 | 0.0085 | 1.0000 | 0.9235 | 0.8820 |

Shared-tag relevance is an exploratory proxy; tags are also included in model text, so these values are optimistic and not independent measures of user satisfaction.


## 2. Curated TED Related-Talk Retrieval (Content-Only, Non-Leaky)

| Model | K | Evaluated talks | Curated Precision@K | Curated Recall@K | Curated Hit Rate@K | Curated NDCG@K | Curated MAP@K |
| --- | --- | --- | --- | --- | --- | --- | --- |
| content (zero-leakage) | 5 | 100 | 0.3080 | 0.2617 | 0.7800 | 0.3475 | 0.2340 |
| content (zero-leakage) | 10 | 100 | 0.2200 | 0.3750 | 0.8800 | 0.3758 | 0.2380 |

Measures how often pure TF-IDF content similarity recovers TED's editorial `related_talks` edges without using `related_talks` as an input feature.
