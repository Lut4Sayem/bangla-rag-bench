# Stage 4: fine-tuning multilingual-e5-small

Base `intfloat/multilingual-e5-small`, "query: "/"passage: " prefixes, max_seq_length 512. 10025 train pairs (train questions whose gold chunk is not a dev/test gold chunk, has no text identical to one and contains no dev/test evidence; only questions with a mined hard negative, so A and B see the same questions). 1 epoch, lr 2e-5, warmup 10%, fp16, seed 42, CachedMultipleNegativesRankingLoss (batch 128, mini-batch 32), NO_DUPLICATES batch sampler.

- **A**: in-batch negatives only.
- **B**: in-batch negatives plus one BM25 (norm+nctb) hard negative that is not the gold text and does not contain the question's evidence.

The checkpoint with the best dev R@5 (whole corpus, 1002 questions, both languages) is kept, including step 0 (the base model). Test: test_gold, 200 questions (93 bn, 107 en), whole corpus (6716 chunks), metrics and bootstrap CIs exactly as Stage 2. Hardware: GPU Tesla T4.

## Main table (test_gold)

| config | R@1 | R@5 | R@10 | MRR@10 | relaxed R@5 | xlang@5 |
| --- | --- | --- | --- | --- | --- | --- |
| dense_e5-small_base | 0.440 [0.370, 0.510] | 0.755 [0.695, 0.815] | 0.835 [0.780, 0.885] | 0.578 [0.522, 0.637] | 0.810 | 0.091 |
| ft_A | 0.430 [0.360, 0.500] | 0.800 [0.745, 0.860] | 0.900 [0.860, 0.940] | 0.591 [0.538, 0.646] | 0.840 | 0.010 |
| ft_B | 0.450 [0.385, 0.520] | 0.830 [0.775, 0.885] | 0.910 [0.870, 0.950] | 0.614 [0.563, 0.666] | 0.870 | 0.005 |
| dense_bge-m3 | 0.475 [0.405, 0.540] | 0.785 [0.730, 0.845] | 0.870 [0.820, 0.915] | 0.605 [0.546, 0.661] | 0.830 | 0.220 |
| stage2_hybrid_tuned | 0.540 [0.465, 0.610] | 0.900 [0.855, 0.940] | 0.935 [0.895, 0.970] | 0.684 [0.629, 0.736] | 0.935 | 0.013 |
| hybrid_ft_B | 0.570 [0.495, 0.635] | 0.865 [0.820, 0.910] | 0.940 [0.905, 0.970] | 0.701 [0.647, 0.749] | 0.900 | 0.001 |
| rerank_bge_full_hybrid_ft_B | 0.625 [0.555, 0.685] | 0.915 [0.875, 0.950] | 0.940 [0.905, 0.970] | 0.757 [0.713, 0.802] | 0.960 | 0.054 |

`hybrid_ft_B`: BM25 norm+nctb + `ft_B`, RRF k=60, pool 50, dense weight w = 0.5 (re-tuned on dev MRR@10). `stage2_hybrid_tuned` is Stage 2's BM25 + bge-m3 hybrid (w = 0.5), read from stage2_rankings.jsonl. `rerank_bge_full_hybrid_ft_B`: bge-reranker-v2-m3 (fp16) on the full passages of the hybrid's top 50.

## Per language (test_gold)

| config | lang | n | R@1 | R@5 | R@10 | MRR@10 | relaxed R@5 | xlang@5 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| dense_e5-small_base | bn | 93 | 0.387 | 0.731 [0.645, 0.817] | 0.806 | 0.537 | 0.806 | 0.006 |
| dense_e5-small_base | en | 107 | 0.486 | 0.776 [0.692, 0.850] | 0.860 | 0.614 | 0.813 | 0.164 |
| ft_A | bn | 93 | 0.462 | 0.817 [0.742, 0.892] | 0.892 | 0.608 | 0.860 | 0.015 |
| ft_A | en | 107 | 0.402 | 0.785 [0.701, 0.860] | 0.907 | 0.576 | 0.822 | 0.006 |
| ft_B | bn | 93 | 0.441 | 0.849 [0.774, 0.914] | 0.882 | 0.607 | 0.892 | 0.011 |
| ft_B | en | 107 | 0.458 | 0.813 [0.738, 0.888] | 0.935 | 0.619 | 0.850 | 0.000 |
| dense_bge-m3 | bn | 93 | 0.473 | 0.774 [0.688, 0.849] | 0.817 | 0.584 | 0.806 | 0.252 |
| dense_bge-m3 | en | 107 | 0.477 | 0.794 [0.710, 0.869] | 0.916 | 0.623 | 0.850 | 0.193 |
| stage2_hybrid_tuned | bn | 93 | 0.548 | 0.892 [0.828, 0.946] | 0.935 | 0.692 | 0.935 | 0.019 |
| stage2_hybrid_tuned | en | 107 | 0.533 | 0.907 [0.850, 0.953] | 0.935 | 0.678 | 0.935 | 0.007 |
| hybrid_ft_B | bn | 93 | 0.602 | 0.860 [0.785, 0.925] | 0.946 | 0.721 | 0.903 | 0.000 |
| hybrid_ft_B | en | 107 | 0.542 | 0.869 [0.804, 0.925] | 0.935 | 0.683 | 0.897 | 0.002 |
| rerank_bge_full_hybrid_ft_B | bn | 93 | 0.624 | 0.892 [0.828, 0.946] | 0.935 | 0.747 | 0.946 | 0.054 |
| rerank_bge_full_hybrid_ft_B | en | 107 | 0.626 | 0.935 [0.879, 0.972] | 0.944 | 0.766 | 0.972 | 0.054 |

## Dev curves (R@5)

| run | step | dev R@5 |
| --- | --- | --- |
| A | 0 | 0.776 |
| A | 20 | 0.747 |
| A | 40 | 0.798 |
| A | 59 | 0.829 |
| A | 79 | 0.831 (kept) |
| B | 0 | 0.776 |
| B | 20 | 0.751 |
| B | 40 | 0.816 |
| B | 59 | 0.836 |
| B | 79 | 0.844 (kept) |

Hybrid weight (dev):

| w | dev R@5 | dev MRR@10 |
| --- | --- | --- |
| 0.3 | 0.903 | 0.723 |
| 0.4 | 0.903 | 0.724 |
| 0.5 (chosen) | 0.904 | 0.726 |
| 0.6 | 0.901 | 0.717 |
| 0.7 | 0.894 | 0.708 |
| 0.8 | 0.886 | 0.698 |
| 0.9 | 0.872 | 0.686 |

## Training time

GPU Tesla T4, one GPU.

| run | train min (excl. dev evals) | dev-eval min |
| --- | --- | --- |
| A | 1.4 | 1.7 |
| B | 3.1 | 1.7 |

## Paired comparisons (test_gold)

Δ = A − B on the same questions; 95% CI and two-sided p from a paired bootstrap.

| A | B | metric | Δ | 95% CI | p |
| --- | --- | --- | --- | --- | --- |
| ft_B | dense_e5-small_base | R@5 | +0.075 | [+0.020, +0.125] | 0.004 |
| ft_B | dense_e5-small_base | MRR@10 | +0.036 | [-0.009, +0.078] | 0.113 |
| ft_B | dense_bge-m3 | R@5 | +0.045 | [-0.015, +0.105] | 0.158 |
| ft_B | dense_bge-m3 | MRR@10 | +0.009 | [-0.040, +0.059] | 0.755 |
| hybrid_ft_B | stage2_hybrid_tuned | R@5 | -0.035 | [-0.070, -0.010] | 0.036 |
| hybrid_ft_B | stage2_hybrid_tuned | MRR@10 | +0.016 | [-0.016, +0.052] | 0.374 |
| rerank_bge_full_hybrid_ft_B | hybrid_ft_B | R@5 | +0.050 | [+0.010, +0.095] | 0.031 |
| rerank_bge_full_hybrid_ft_B | hybrid_ft_B | MRR@10 | +0.056 | [+0.006, +0.107] | 0.032 |

## Bangla gap

Gap = bn − en, unpaired bootstrap 95% CI.

| config | bn R@5 | en R@5 | gap R@5 | gap relaxed R@5 |
| --- | --- | --- | --- | --- |
| dense_e5-small_base | 0.731 | 0.776 | -0.045 [-0.165, +0.079] | -0.007 [-0.121, +0.103] |
| ft_B | 0.849 | 0.813 | +0.036 [-0.067, +0.138] | +0.042 [-0.051, +0.137] |

## Did fine-tuning help, and for which language?

The better fine-tuned run on dev is `ft_B` (run B). Against base e5-small on test_gold it improved bn R@5 (+0.118 [+0.043, +0.194], p 0.001); did not reliably change en R@5 (+0.037 [-0.037, +0.112], p 0.397). Relative to bge-m3 it is +0.045 [-0.015, +0.105] R@5 (no reliable difference). Swapping it into the hybrid changes R@5 by -0.035 [-0.070, -0.010] versus the Stage 2 tuned hybrid (worse).
