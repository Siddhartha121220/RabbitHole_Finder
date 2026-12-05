# Leiden resolution sweep (FULL)

Modularity is computed at resolution 1 for every row, so rows are comparable. Coherence = mean intra-community cosine similarity of article embeddings (communities with >= 8 articles); coherence_lift = coherence minus the mean cosine of random article pairs. score = modularity x coherence_lift.

| resolution | communities | eligible | median_size | max_size | share_in_eligible | modularity | coherence | coherence_lift | score |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 3013 | 99 | 461 | 44992 | 0.9951 | 0.7964 | 0.5258 | 0.09551 | 0.07607 |
| 2 | 3043 | 173 | 1206 | 25927 | 0.9953 | 0.7848 | 0.5148 | 0.08448 | 0.0663 |
| 3 | 3112 | 248 | 1119 | 22642 | 0.9953 | 0.7714 | 0.5043 | 0.07395 | 0.05705 |
| 4 | 3171 | 304 | 973 | 15733 | 0.9953 | 0.7603 | 0.4997 | 0.06937 | 0.05274 |
| 6 | 3321 | 453 | 711 | 14409 | 0.9953 | 0.7483 | 0.5026 | 0.07229 | 0.05409 |
| 8 | 3455 | 566 | 561.5 | 13387 | 0.9951 | 0.7414 | 0.504 | 0.07374 | 0.05467 |
| 12 | 3669 | 792 | 432.5 | 10777 | 0.9952 | 0.7277 | 0.5037 | 0.0734 | 0.05341 |
| 20 | 4040 | 1149 | 318 | 6478 | 0.9951 | 0.7109 | 0.5065 | 0.07621 | 0.05418 |
| 30 | 4473 | 1578 | 239 | 5540 | 0.9951 | 0.6978 | 0.5108 | 0.08052 | 0.05619 |
| 50 | 5213 | 2283 | 182 | 4127 | 0.9949 | 0.6791 | 0.5149 | 0.08464 | 0.05747 |
| 80 | 6222 | 3218 | 135.5 | 3121 | 0.9945 | 0.6601 | 0.5216 | 0.09134 | 0.06029 |

**Chosen resolution: 80** (finest resolution within 5% of the best score, median community size in 20-200).
