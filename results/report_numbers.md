# Derived numbers for REPORT.md

Script: `src/error_analysis.py`, recomputed from the committed rankings with Stage 2's metric and bootstrap code (1000 resamples, seed 42). Prefix = source file: `repro:` repro_rankings.jsonl, `s2:` stage2_rankings.jsonl, `s4:` stage4_rankings.jsonl.

## Headline R@5 (test_gold, 95% CI)

| system | source | R@5 | bn R@5 | en R@5 |
| --- | --- | --- | --- | --- |
| NCTBench hybrid as reproduced (ID bug) | repro:hybrid_buggy | 0.780 [0.720, 0.840] | 0.763 [0.667, 0.849] | 0.794 [0.710, 0.869] |
| Fixed hybrid (same models, IDs unified) | repro:hybrid_fixed | 0.860 [0.810, 0.910] | 0.860 [0.785, 0.925] | 0.860 [0.794, 0.916] |
| Tuned hybrid (BM25 norm+nctb + bge-m3, w=0.5) | s2:hybrid_tuned | 0.900 [0.855, 0.940] | 0.892 [0.828, 0.946] | 0.907 [0.850, 0.953] |
| Tuned hybrid + bge-reranker-v2-m3 | s2:rerank_bge_full | 0.910 [0.870, 0.945] | 0.892 [0.828, 0.946] | 0.925 [0.869, 0.972] |
| ft-B alone (fine-tuned e5-small) | s4:ft_B | 0.830 [0.775, 0.885] | 0.849 [0.774, 0.914] | 0.813 [0.738, 0.888] |

## Paired and other checks

| quantity | value |
| --- | --- |
| fixed − buggy hybrid, R@5 (repro) | +0.080 [+0.025, +0.135], p 0.009 |
| buggy hybrid R@3 (repro; NCTBench reports 0.545) | 0.730 [0.670, 0.795] |
| rerank_dense − dense_e5large, R@5, bn (repro) | -0.409 [-0.538, -0.269], p <0.001 |
| rerank_dense − dense_e5large, R@5, en (repro) | +0.047 [-0.028, +0.121], p 0.252 |
| ft_B − ft_A, R@5 (s4) | +0.030 [+0.005, +0.055], p 0.044 |
| ft_B − base e5-small, R@5, bn (s4) | +0.118 [+0.043, +0.194], p 0.001 |
| ft_B − base e5-small, R@5, en (s4) | +0.037 [-0.037, +0.112], p 0.397 |
| ft_B − bge-m3, R@5 (s4) | +0.045 [-0.015, +0.105], p 0.158 |
| hybrid_ft_B − stage2 hybrid_tuned, R@5 (s4) | -0.035 [-0.070, -0.010], p 0.036 |
| ft_A − base, R@1, en (s4) | -0.084 [-0.187, +0.009], p 0.113 |
| ft_A − base, R@5, en (s4) | +0.009 [-0.075, +0.084], p 0.900 |
| xlang@5 en questions: base → ft_B (s4) | 0.164 → 0.000 |
| top-10 overlap with BM25 norm+nctb: base e5-small / ft_B / bge-m3 | 0.365 / 0.410 / 0.350 |
| e5-small parameters (HF API safetensors total) | 117,654,272 |
| bge-m3 parameters (pytorch_model.bin bytes / 4, fp32) | 567,786,457 |
| e5-small / bge-m3 parameter ratio | 0.21 |
