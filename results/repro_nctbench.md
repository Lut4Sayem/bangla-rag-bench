# Reproducing NCTBench retrieval on test_gold

200 questions searched against the whole corpus (bn and en mixed). A hit is the gold chunk_id or a chunk with identical text. 'theirs' = values reported by NCTBench.

Their recall@k ID comparison gives the same numbers as ours for every config.

## Main table

| config | R@1 | R@1 theirs | R@3 | R@3 theirs | R@5 | R@10 | MRR@10 | xlang@5 | relaxed R@5 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bm25_nctb | 0.480 | 0.452 | 0.715 | 0.678 | 0.760 | 0.850 | 0.614 | 0.003 | 0.790 |
| dense_e5large | 0.465 | 0.447 | 0.730 | 0.699 | 0.780 | 0.875 | 0.606 | 0.088 | 0.835 |
| hybrid_buggy | 0.465 | 0.455 | 0.730 | 0.545 | 0.780 | 0.875 | 0.606 | 0.088 | 0.835 |
| hybrid_fixed | 0.530 | – | 0.790 | – | 0.860 | 0.935 | 0.674 | 0.024 | 0.905 |
| rerank_dense | 0.445 | 0.435 | 0.590 | 0.575 | 0.615 | 0.655 | 0.520 | 0.007 | 0.710 |
| rerank_hybrid | 0.445 | 0.435 | 0.590 | 0.575 | 0.615 | 0.655 | 0.520 | 0.007 | 0.710 |
| rerank_bm25 | 0.400 | 0.39 | 0.525 | 0.51 | 0.555 | 0.565 | 0.465 | 0.000 | 0.645 |
| rerank_dense_nocut | 0.435 | – | 0.615 | – | 0.655 | 0.685 | 0.535 | 0.006 | 0.730 |

xlang@5 = share of top-5 results in the other language than the question. relaxed = any chunk containing the question's normalized evidence counts.

## Per language

| config | lang | R@1 | R@3 | R@5 | R@10 | MRR@10 | xlang@5 | relaxed R@5 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bm25_nctb | bn | 0.570 | 0.774 | 0.796 | 0.892 | 0.682 | 0.000 | 0.817 |
| bm25_nctb | en | 0.402 | 0.664 | 0.729 | 0.813 | 0.555 | 0.006 | 0.766 |
| dense_e5large | bn | 0.462 | 0.699 | 0.763 | 0.860 | 0.591 | 0.052 | 0.817 |
| dense_e5large | en | 0.467 | 0.757 | 0.794 | 0.888 | 0.619 | 0.120 | 0.850 |
| hybrid_buggy | bn | 0.462 | 0.699 | 0.763 | 0.860 | 0.591 | 0.052 | 0.817 |
| hybrid_buggy | en | 0.467 | 0.757 | 0.794 | 0.888 | 0.619 | 0.120 | 0.850 |
| hybrid_fixed | bn | 0.559 | 0.785 | 0.860 | 0.935 | 0.692 | 0.011 | 0.903 |
| hybrid_fixed | en | 0.505 | 0.794 | 0.860 | 0.935 | 0.658 | 0.036 | 0.907 |
| rerank_dense | bn | 0.301 | 0.355 | 0.355 | 0.366 | 0.328 | 0.000 | 0.473 |
| rerank_dense | en | 0.570 | 0.794 | 0.841 | 0.907 | 0.687 | 0.013 | 0.916 |
| rerank_hybrid | bn | 0.301 | 0.355 | 0.355 | 0.366 | 0.328 | 0.000 | 0.473 |
| rerank_hybrid | en | 0.570 | 0.794 | 0.841 | 0.907 | 0.687 | 0.013 | 0.916 |
| rerank_bm25 | bn | 0.237 | 0.280 | 0.280 | 0.280 | 0.258 | 0.000 | 0.398 |
| rerank_bm25 | en | 0.542 | 0.738 | 0.794 | 0.813 | 0.645 | 0.000 | 0.860 |
| rerank_dense_nocut | bn | 0.290 | 0.355 | 0.366 | 0.376 | 0.326 | 0.000 | 0.484 |
| rerank_dense_nocut | en | 0.561 | 0.841 | 0.907 | 0.953 | 0.716 | 0.011 | 0.944 |

## Bug verdicts

**(a) Hybrid fusion.** Chunks per question with both a BM25 and a dense score: buggy 0.00 (max 0), fixed 11.86. hybrid_buggy top-10 equals dense top-10 for 100.0% of questions. R@1/R@5: buggy 0.465/0.780, fixed 0.530/0.860, dense 0.465/0.780.

**(b) Reranker vs its first stage.**

- rerank_dense vs dense_e5large: ΔR@1 -0.020; ΔR@5 all -0.165, bn -0.409, en +0.047
- rerank_hybrid vs hybrid_buggy: ΔR@1 -0.020; ΔR@5 all -0.165, bn -0.409, en +0.047
- rerank_bm25 vs bm25_nctb: ΔR@1 -0.080; ΔR@5 all -0.205, bn -0.516, en +0.065

**(c) 512-char cut.** rerank_dense R@1/R@5 with cut 0.445/0.615, without 0.435/0.655.

## Chunk overlap

Corpus chunks containing the question's normalized evidence (NFC, case-folded, whitespace collapsed).

| chunks | questions |
| --- | --- |
| 0 | 11 |
| 1 | 101 |
| 2 | 86 |
| 3 | 1 |
| 4 | 1 |

Gold chunk contains the evidence for 94.0% of questions; 44.0% have more than one containing chunk.
