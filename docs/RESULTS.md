# Results

## Offline evaluation

### v1 vs baselines — DEV, 2026-11-01 ([full report](../reports/eval_2026-11-01.md))
*Graded with the Phase 5 tertile labels; with only 44 communities they were meaningful, at FULL scale they were not (see the FULL section and DECISIONS.md).*

Graph and features come from **2026-07**. Labels come only from **2026-08 + 2026-09**: where readers walked within 3 clicks of the seed articles, excluding pages one click away (graded 0–3). 500 test queries, 9 held-out seed communities, 44 candidate communities. Mean [95% bootstrap CI].

| System | NDCG@5 | Recall@10 | MRR | Serendipity | Diversity | Novelty |
|---|---|---|---|---|---|---|
| Random | 0.366 [0.348, 0.383] | 0.241 | 0.649 | 0.266 | 0.236 | 6.24 |
| Popularity | 0.324 [0.309, 0.340] | 0.277 | 0.525 | 0.276 | 0.237 | 3.82 |
| **Nearest neighbour** | **0.835** [0.819, 0.850] | **0.425** | **0.978** | 0.000 | 0.149 | 5.99 |
| Heuristic v1 | 0.434 [0.416, 0.451] | 0.237 | 0.822 | **0.561** | 0.215 | 6.01 |
| Heuristic v1 + MMR | 0.429 [0.411, 0.447] | 0.235 | 0.822 | 0.554 | 0.220 | 6.03 |
| v1 + MMR, no rh_score | 0.416 [0.399, 0.434] | 0.219 | 0.825 | 0.518 | 0.220 | 6.28 |
| v1 + MMR, no bridge | 0.362 [0.346, 0.378] | 0.217 | 0.709 | 0.494 | 0.222 | 6.13 |
| v1 + MMR, surprise 0 | 0.583 [0.563, 0.603] | 0.331 | 0.869 | 0.420 | 0.201 | 6.02 |
| v1 + MMR, surprise 1 | 0.284 [0.269, 0.299] | 0.158 | 0.648 | 0.382 | 0.234 | 6.01 |

![Accuracy vs novelty and serendipity](../reports/figures/eval_2026-11-01_accuracy_vs_novelty.png)

**What this says**

- **Nearest neighbour wins accuracy by a wide margin, and that is expected.** The label is "where readers went next", and readers mostly go next door. v1 is *designed* not to recommend next door: its Goldilocks band targets the middle of the distance range (surprise 0.5). It skips the most obvious neighbours on purpose, which is also why its serendipity (relevant **and** not in NN's top 10) is 0.55 against NN's 0 by construction.
- **v1 beats random and popularity** on NDCG@5 (paired bootstrap: +0.063 and +0.105, both p < 0.01) and on MRR. It finds communities readers really reach, at a distance NN would not offer.
- **The Surprise slider behaves as a real dial.** Surprise 0 → NDCG 0.58; 0.5 → 0.43; 1 → 0.28. Accuracy on "next door" labels falls as the band moves outward. This is the trade-off the user controls.
- **Ablations:** bridge strength carries the most signal (removing it: −0.066 NDCG, p < 0.001). It is the one feature built from actual click paths. rh_score adds a small but significant +0.012 (p ≈ 0.01). It is not trying to predict next clicks, so a small effect on this label is fine; its job is depth, not proximity.
- **MMR costs a little accuracy for a little diversity** (−0.005 NDCG, +0.005 diversity). It is significant but tiny on DEV, where 44 communities leave little room to diversify. Kept for the product; re-check on FULL.
- **Novelty barely separates systems on DEV** (only Popularity stands out), because DEV communities have similar view totals. Expect more spread on FULL.

**Caveats (honest list)**
- The label is a **proxy** for "fell into a rabbit hole": future click mass, which favours nearby, well-linked communities. It structurally rewards NN.
- 500 queries come from only **9 test communities**, so queries are clustered. The bootstrap CIs resample queries and are therefore **too narrow**; differences that are small relative to CI width should not be trusted. FULL data (hundreds of communities) fixes this.
- DEV is a 5,000-article BFS around 25 unrelated seeds, so some "bridges" are odd (keyboards → Nintendo Switch → Titanic). FULL density should give more natural paths.

### FULL: all systems and ablations — 2026-12-05 ([full report](../reports/eval_2026-12-05_full.md))
FULL = 653,540 articles, 3,218 eligible communities (Leiden resolution 80, picked by the sweep), 500 test queries from 644 held-out seed communities. Features from 2026-07, labels from the clicks of 2026-08 and 2026-09. A community is relevant only if it is among the query's top 20 by 3-step walk mass (about 14 relevant out of 3,218 per query); grade 3/2/1 by thirds of that list. Mean [95% bootstrap CI].

| System | NDCG@5 | Recall@10 | MRR | Novelty | Serendipity |
|---|---|---|---|---|---|
| Random | 0.027 [0.022, 0.033] | 0.025 | 0.100 | 12.10 | 0.028 |
| Popularity | 0.053 [0.044, 0.062] | 0.049 | 0.161 | 9.52 | 0.047 |
| Nearest neighbour | 0.216 [0.194, 0.239] | 0.127 | 0.435 | 11.91 | 0.000 (by definition) |
| Heuristic v1 + MMR | 0.058 [0.049, 0.067] | 0.035 | 0.188 | 11.49 | 0.064 |
| v1 + MMR, no rh_score | 0.078 [0.067, 0.090] | 0.038 | 0.249 | 11.76 | 0.080 |
| v1 + MMR, no bridge | 0.027 [0.021, 0.033] | 0.020 | 0.089 | 11.62 | 0.035 |
| v1 + MMR, surprise 0 / 1 | 0.093 / 0.036 | 0.058 / 0.022 | 0.280 / 0.118 | 11.46 / 11.49 | 0.106 / 0.042 |
| **LTR v2** | **0.631 [0.608, 0.654]** | **0.343** | **0.889** | 11.48 | **0.450** |
| LTR v2 + MMR, no band | 0.603 [0.581, 0.625] | 0.339 | 0.889 | 11.50 | 0.458 |
| LTR v2 + band over all 200 candidates (first design, replaced) | 0.144 [0.130, 0.159] | 0.077 | 0.405 | 11.58 | 0.151 |
| **LTR v2 + band within its top 10 + MMR, surprise 0 / 0.5 / 1 (served)** | 0.386 / **0.415 [0.393, 0.437]** / 0.460 | 0.343 | 0.663 / 0.645 / 0.667 | 11.48 / 11.49 / 11.49 | 0.420 / 0.426 / 0.422 |

![accuracy vs novelty](../reports/figures/eval_2026-12-05_full_accuracy_vs_novelty.png)

**What this says, honestly**
- **LTR v2 is the clear accuracy winner.** NDCG@5 0.63 against 0.22 for the nearest-neighbour baseline and 0.06 for heuristic v1 (paired differences are all far outside zero). It also keeps serendipity high (0.45): most of what it gets right is not what plain semantic similarity would have suggested. Novelty is about the same as every other system (11.5 vs 11.9 for nearest neighbour), so it is not buying accuracy by recommending only popular topics.
- **Heuristic v1 does not beat the baselines on this label.** It is barely above Popularity (paired difference +0.005, p = 0.40) and well below nearest neighbour (-0.16). The bridge feature carries it (removing it drops NDCG to the Random level), while `rh_score` actually lowers accuracy (0.058 with it, 0.078 without). That is expected from the design: the Goldilocks band deliberately steers away from the nearest topics and `rh_score` favours deep, not likely, holes, while the label rewards where readers actually went next. v1 is the explainable, user-steerable version; this label does not measure what it was designed to give.
- **The band costs accuracy, so it now only reorders the model's top 10.** Applying the Goldilocks band to all 200 LTR candidates at surprise 0.5 dropped NDCG@5 from 0.63 to 0.14, and weakening it did not help (10% strength already cost 0.25) while novelty barely moved (11.5 to 11.6). The served version lets the model choose its best 10 communities and the slider reorders only those (half model rank, half band). Recall@10 is unchanged (0.343) at every slider position, NDCG@5 is 0.39-0.46 (still about twice nearest neighbour; paired diff +0.20 at surprise 0.5), and the slider visibly moves the picks: mean semantic-distance percentile of the top 5 goes from 0.20 at surprise 0 to 0.43 at surprise 1. Report: [eval_2026-12-23_full](../reports/eval_2026-12-23_full.md).
- **The label is a proxy.** It measures where readers click within 3 hops one to two months later, and LTR's top feature is the bridge percentile (72% of gain), which comes from the same click graph. LTR is therefore partly learning "readers follow the links readers followed before". Whether people *enjoy* these holes is not measured here; that is what the user study (Phase 10) is for.
- **How the label was fixed.** The first FULL run used the Phase 5 definition (tertiles of all walk mass). At 3,218 communities that made a median of 1,881 communities "relevant" per query, so Random scored NDCG@5 0.75 and every ranker looked good. Limiting relevance to a query's top 20 communities fixed it (Random 0.03). The change is in DECISIONS.md; DEV reports from before it used the old definition.
- Coverage CIs are bootstrapped over queries, so they sit below the full-sample coverage; read them as indicative.

## Rabbit-holeness validation
_TBD (Phase 4)._

## RAG trail evaluation
- **Trails as chains of real links (FULL, 100 random rabbit holes, template captions).** A chain could be built for 80 of 100 (the rest fall back to the gentle → deep trail). Every hop is a link readers click, against 14% of consecutive steps in the old trail. 78% of hops (365/469) are explained by an actual sentence from one of the two pages. Honest caveat: linked pages are a little closer in meaning than the old, unconnected steps (mean 1 - cosine 0.38 vs 0.44), so "surprise" here means an unexpected but real connection, not a random jump. Example: Norah Jones → Shubhendra Shankar (half-brother) → Ali Akbar Khan (his uncle) → Maihar → Allauddin Khan → Annapurna Devi.
- **Link validity: 100% by construction and in tests.** The LLM never sees URLs; invented ids, duplicates and cross-article chunk citations are dropped (`tests/test_api.py`).
- **Faithfulness (LLM judge) and judge-vs-human agreement: pending.** Run `rabbithole judge-trails --n 50` (needs `ANTHROPIC_API_KEY`, ≈ $1), then fill `reports/trail_check.csv` and run `rabbithole judge-trails --agreement`.

## Human study
_TBD (Phase 10)._
