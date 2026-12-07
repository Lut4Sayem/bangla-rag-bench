# Stage 2: retrieval comparison

test_gold: 200 questions (93 bn, 107 en), searched against the whole corpus (6716 chunks, bn and en mixed). dev (1002 questions) is used only to pick the hybrid's components and weight. A hit is the gold chunk or a chunk with identical text; relaxed R@5 also counts any chunk containing the question's normalized evidence. xlang@5 = share of the top 5 in the other language than the question.

95% CIs: bootstrap over questions (1000 resamples, seed 42). Dense search is an exact brute-force numpy dot product over normalized embeddings, the same as a FAISS flat inner-product index. Hardware: GPU Tesla T4.

## Main table (test_gold)

| config | R@1 | R@5 | R@10 | MRR@10 | relaxed R@5 | xlang@5 |
| --- | --- | --- | --- | --- | --- | --- |
| bm25_whitespace | 0.460 [0.390, 0.530] | 0.775 [0.710, 0.830] | 0.830 [0.775, 0.875] | 0.596 [0.539, 0.649] | 0.795 | 0.003 |
| bm25_nctb | 0.480 [0.410, 0.550] | 0.760 [0.695, 0.820] | 0.850 [0.795, 0.895] | 0.614 [0.557, 0.671] | 0.790 | 0.003 |
| bm25_norm | 0.515 [0.440, 0.585] | 0.840 [0.785, 0.890] | 0.890 [0.845, 0.930] | 0.656 [0.597, 0.709] | 0.855 | 0.003 |
| bm25_norm+nctb | 0.550 [0.470, 0.620] | 0.850 [0.800, 0.895] | 0.900 [0.855, 0.940] | 0.681 [0.624, 0.736] | 0.870 | 0.003 |
| dense_multilingual-e5-large | 0.465 [0.395, 0.535] | 0.780 [0.720, 0.840] | 0.875 [0.825, 0.920] | 0.606 [0.553, 0.663] | 0.835 | 0.088 |
| dense_multilingual-e5-small | 0.440 [0.370, 0.510] | 0.755 [0.695, 0.815] | 0.835 [0.780, 0.885] | 0.578 [0.522, 0.637] | 0.810 | 0.091 |
| dense_bge-m3 | 0.475 [0.405, 0.540] | 0.785 [0.730, 0.845] | 0.870 [0.820, 0.915] | 0.605 [0.546, 0.661] | 0.830 | 0.220 |
| dense_bangla-embed-e5-small | 0.350 [0.285, 0.415] | 0.645 [0.580, 0.710] | 0.740 [0.680, 0.800] | 0.480 [0.423, 0.536] | 0.705 | 0.198 |
| hybrid_tuned | 0.540 [0.465, 0.610] | 0.900 [0.855, 0.940] | 0.935 [0.895, 0.970] | 0.684 [0.629, 0.736] | 0.935 | 0.013 |
| hybrid_0.7 | 0.525 [0.450, 0.590] | 0.875 [0.825, 0.920] | 0.940 [0.905, 0.970] | 0.677 [0.624, 0.725] | 0.920 | 0.024 |
| rerank_msmarco_cut512 | 0.305 [0.240, 0.370] | 0.445 [0.375, 0.515] | 0.575 [0.510, 0.650] | 0.375 [0.316, 0.439] | 0.535 | 0.002 |
| rerank_msmarco_full | 0.330 [0.260, 0.400] | 0.570 [0.500, 0.640] | 0.655 [0.590, 0.725] | 0.439 [0.380, 0.498] | 0.615 | 0.002 |
| rerank_bge_cut512 | 0.560 [0.490, 0.630] | 0.750 [0.685, 0.810] | 0.840 [0.785, 0.890] | 0.647 [0.589, 0.703] | 0.870 | 0.241 |
| rerank_bge_full | 0.595 [0.530, 0.660] | 0.910 [0.870, 0.945] | 0.935 [0.900, 0.965] | 0.740 [0.695, 0.787] | 0.955 | 0.198 |

## Per language (test_gold)

| config | lang | n | R@1 | R@5 | R@10 | MRR@10 | relaxed R@5 | xlang@5 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bm25_whitespace | bn | 93 | 0.548 | 0.817 [0.731, 0.892] | 0.871 | 0.666 | 0.828 | 0.000 |
| bm25_whitespace | en | 107 | 0.383 | 0.738 [0.654, 0.822] | 0.794 | 0.534 | 0.766 | 0.006 |
| bm25_nctb | bn | 93 | 0.570 | 0.796 [0.710, 0.871] | 0.892 | 0.682 | 0.817 | 0.000 |
| bm25_nctb | en | 107 | 0.402 | 0.729 [0.645, 0.813] | 0.813 | 0.555 | 0.766 | 0.006 |
| bm25_norm | bn | 93 | 0.559 | 0.849 [0.763, 0.925] | 0.871 | 0.677 | 0.860 | 0.000 |
| bm25_norm | en | 107 | 0.477 | 0.832 [0.757, 0.897] | 0.907 | 0.639 | 0.850 | 0.006 |
| bm25_norm+nctb | bn | 93 | 0.591 | 0.849 [0.774, 0.914] | 0.892 | 0.698 | 0.871 | 0.000 |
| bm25_norm+nctb | en | 107 | 0.514 | 0.850 [0.776, 0.907] | 0.907 | 0.667 | 0.869 | 0.006 |
| dense_multilingual-e5-large | bn | 93 | 0.462 | 0.763 [0.667, 0.849] | 0.860 | 0.591 | 0.817 | 0.052 |
| dense_multilingual-e5-large | en | 107 | 0.467 | 0.794 [0.710, 0.869] | 0.888 | 0.619 | 0.850 | 0.120 |
| dense_multilingual-e5-small | bn | 93 | 0.387 | 0.731 [0.645, 0.817] | 0.806 | 0.537 | 0.806 | 0.006 |
| dense_multilingual-e5-small | en | 107 | 0.486 | 0.776 [0.692, 0.850] | 0.860 | 0.614 | 0.813 | 0.164 |
| dense_bge-m3 | bn | 93 | 0.473 | 0.774 [0.688, 0.849] | 0.817 | 0.584 | 0.806 | 0.252 |
| dense_bge-m3 | en | 107 | 0.477 | 0.794 [0.710, 0.869] | 0.916 | 0.623 | 0.850 | 0.193 |
| dense_bangla-embed-e5-small | bn | 93 | 0.323 | 0.559 [0.462, 0.656] | 0.667 | 0.423 | 0.613 | 0.426 |
| dense_bangla-embed-e5-small | en | 107 | 0.374 | 0.720 [0.626, 0.804] | 0.804 | 0.529 | 0.785 | 0.000 |
| hybrid_tuned | bn | 93 | 0.548 | 0.892 [0.828, 0.946] | 0.935 | 0.692 | 0.935 | 0.019 |
| hybrid_tuned | en | 107 | 0.533 | 0.907 [0.850, 0.953] | 0.935 | 0.678 | 0.935 | 0.007 |
| hybrid_0.7 | bn | 93 | 0.538 | 0.860 [0.785, 0.925] | 0.935 | 0.680 | 0.903 | 0.030 |
| hybrid_0.7 | en | 107 | 0.514 | 0.888 [0.822, 0.944] | 0.944 | 0.674 | 0.935 | 0.019 |
| rerank_msmarco_cut512 | bn | 93 | 0.022 | 0.086 [0.032, 0.151] | 0.226 | 0.060 | 0.151 | 0.000 |
| rerank_msmarco_cut512 | en | 107 | 0.551 | 0.757 [0.673, 0.832] | 0.879 | 0.650 | 0.869 | 0.004 |
| rerank_msmarco_full | bn | 93 | 0.054 | 0.161 [0.086, 0.237] | 0.290 | 0.113 | 0.226 | 0.000 |
| rerank_msmarco_full | en | 107 | 0.570 | 0.925 [0.879, 0.972] | 0.972 | 0.723 | 0.953 | 0.004 |
| rerank_bge_cut512 | bn | 93 | 0.570 | 0.753 [0.656, 0.839] | 0.860 | 0.659 | 0.860 | 0.260 |
| rerank_bge_cut512 | en | 107 | 0.551 | 0.748 [0.663, 0.832] | 0.822 | 0.637 | 0.879 | 0.224 |
| rerank_bge_full | bn | 93 | 0.581 | 0.892 [0.828, 0.946] | 0.925 | 0.723 | 0.946 | 0.191 |
| rerank_bge_full | en | 107 | 0.607 | 0.925 [0.869, 0.972] | 0.944 | 0.755 | 0.963 | 0.204 |

![R@5 by language](stage2_recall_by_lang.png)

## Dev tuning

Components picked by dev R@5: BM25 `bm25_norm+nctb`, dense `dense_bge-m3`.

| config | dev R@5 | dev MRR@10 |
| --- | --- | --- |
| bm25_whitespace | 0.768 | 0.609 |
| bm25_nctb | 0.789 | 0.624 |
| bm25_norm | 0.858 | 0.690 |
| bm25_norm+nctb | 0.871 | 0.702 |
| dense_multilingual-e5-large | 0.814 | 0.627 |
| dense_multilingual-e5-small | 0.776 | 0.592 |
| dense_bge-m3 | 0.817 | 0.634 |
| dense_bangla-embed-e5-small | 0.693 | 0.519 |

Hybrid: RRF (k=60, pool 50, unified chunk IDs), dense weight w and BM25 weight 1−w. Chosen by dev MRR@10: **w = 0.5**. `hybrid_0.7` uses NCTBench's 0.7/0.3.

| w | dev R@5 | dev MRR@10 |
| --- | --- | --- |
| 0.3 | 0.896 | 0.728 |
| 0.4 | 0.901 | 0.728 |
| 0.5 (chosen) | 0.904 | 0.729 |
| 0.6 | 0.897 | 0.723 |
| 0.7 | 0.892 | 0.714 |
| 0.8 | 0.882 | 0.704 |
| 0.9 | 0.862 | 0.693 |

## Latency

Mean ms per test question, one query at a time, on GPU Tesla T4. Dense and hybrid include encoding the query; rerank is the cross-encoder scoring the hybrid's top 50 (fp16 on GPU).

| config | search ms/query | rerank ms/query |
| --- | --- | --- |
| bm25_whitespace | 13.6 |  |
| bm25_nctb | 16.7 |  |
| bm25_norm | 13.7 |  |
| bm25_norm+nctb | 13.4 |  |
| dense_multilingual-e5-large | 26.0 |  |
| dense_multilingual-e5-small | 13.8 |  |
| dense_bge-m3 | 28.8 |  |
| dense_bangla-embed-e5-small | 14.9 |  |
| hybrid_tuned | 53.8 |  |
| hybrid_0.7 | 52.4 |  |
| rerank_msmarco_cut512 | 53.8 | 75.3 |
| rerank_msmarco_full | 53.8 | 97.1 |
| rerank_bge_cut512 | 53.8 | 452.2 |
| rerank_bge_full | 53.8 | 790.1 |

## Paired comparisons (test_gold)

Δ = A − B on the same questions; 95% CI and two-sided p from a paired bootstrap.

| A | B | metric | Δ | 95% CI | p |
| --- | --- | --- | --- | --- | --- |
| hybrid_tuned | dense_bge-m3 | R@5 | +0.115 | [+0.060, +0.175] | <0.001 |
| hybrid_tuned | dense_bge-m3 | MRR@10 | +0.080 | [+0.031, +0.127] | 0.002 |
| hybrid_tuned | bm25_norm+nctb | R@5 | +0.050 | [+0.010, +0.090] | 0.013 |
| hybrid_tuned | bm25_norm+nctb | MRR@10 | +0.003 | [-0.033, +0.042] | 0.894 |
| rerank_msmarco_cut512 | hybrid_tuned | R@5 | -0.455 | [-0.530, -0.385] | <0.001 |
| rerank_msmarco_cut512 | hybrid_tuned | MRR@10 | -0.309 | [-0.375, -0.239] | <0.001 |
| rerank_msmarco_full | hybrid_tuned | R@5 | -0.330 | [-0.405, -0.255] | <0.001 |
| rerank_msmarco_full | hybrid_tuned | MRR@10 | -0.245 | [-0.312, -0.173] | <0.001 |
| rerank_bge_cut512 | hybrid_tuned | R@5 | -0.150 | [-0.215, -0.090] | <0.001 |
| rerank_bge_cut512 | hybrid_tuned | MRR@10 | -0.037 | [-0.092, +0.015] | 0.174 |
| rerank_bge_full | hybrid_tuned | R@5 | +0.010 | [-0.030, +0.050] | 0.723 |
| rerank_bge_full | hybrid_tuned | MRR@10 | +0.056 | [+0.009, +0.104] | 0.021 |

## Is the Bangla gap in search?

Gap = bn − en, with an unpaired bootstrap 95% CI.

| config | bn R@5 | en R@5 | gap R@5 | gap relaxed R@5 |
| --- | --- | --- | --- | --- |
| bm25_norm+nctb | 0.849 | 0.850 | -0.001 [-0.101, +0.098] | +0.002 [-0.089, +0.094] |
| dense_bge-m3 | 0.774 | 0.794 | -0.020 [-0.136, +0.084] | -0.044 [-0.145, +0.058] |
| hybrid_tuned | 0.892 | 0.907 | -0.014 [-0.102, +0.069] | +0.001 [-0.070, +0.069] |
| rerank_bge_full | 0.892 | 0.925 | -0.033 [-0.122, +0.050] | -0.016 [-0.079, +0.044] |

Best config by test R@5 is `rerank_bge_full` (picked on test, so descriptive only): R@5 bn 0.892 vs en 0.925, gap -0.033 [-0.122, +0.050]. The CI includes zero: at this sample size search shows no reliable Bangla gap. The best reranker (`rerank_bge_full`) changes R@5 by +0.000 [-0.054, +0.054] for bn and +0.019 [-0.037, +0.075] for en, relative to the tuned hybrid. The interval still allows Bangla to be up to 0.122 lower, so a small gap is not ruled out. Configs where Bangla R@5 is reliably lower: `dense_bangla-embed-e5-small` (-0.160), `rerank_msmarco_cut512` (-0.671), `rerank_msmarco_full` (-0.764).

## Models

| model | dim | max_seq_length |
| --- | --- | --- |
| intfloat/multilingual-e5-large | 1024 | 512 |
| intfloat/multilingual-e5-small | 384 | 512 |
| BAAI/bge-m3 | 1024 | 512 |
| kazalbrur/bangla-embed-e5-small | 1024 | 512 |
