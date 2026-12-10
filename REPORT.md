# Where does Bangla lose in retrieval-augmented QA?

A re-analysis of NCTBench: reproduce, fix, sweep, generate, fine-tune.

## 1. Question

NCTBench (Reza et al.; see References) is a Bangla/English question-answering benchmark built from Bangladeshi
school textbooks. Its reported RAG scores for Bangla are about half of those for English. A gap like that
can come from two places: **search** (the retriever finds the right passage less often for Bangla
questions) or **answering** (the generator does worse with the right passage in hand). The two need
different fixes, so this project asks:

> Is the Bangla–English gap in search or in answering, and how much of it can be fixed?

Short answer: on this benchmark, after fixing a fusion bug and tuning the retriever, **search shows no reliable
Bangla gap**. Where a gap remains it is in **answering**, and it is not caused by output truncation.
Fine-tuning a small embedder on the training questions improves Bangla retrieval most.

## 2. Data

All data comes from the public NCTBench release (`ShihabReza/nctb-qa`, CC BY 4.0): ICT and Science
textbooks for classes 6–9, in a Bangla and an English edition.

- **Corpus:** 6716 chunks (3222 bn, 3494 en), mean 645 characters.
- **Splits** (`results/data_stats.md`): `test_gold` = the benchmark's 200 test questions (93 bn, 107 en);
  `dev` = 1002 questions (478 bn, 524 en) carved from the training data; `train` = the rest
  (5247 bn, 5763 en). Splits are leakage-safe by chunk: 191 training rows that shared a chunk with
  `test_gold` were dropped, and no question text occurs in more than one split.
- **Evidence is often duplicated.** Each question comes with an evidence string. Searching the corpus for it
  (after Unicode NFC, case-folding and whitespace collapse) shows that for 44.0% of test questions the evidence
  occurs in more than one chunk, usually two (86 questions), because chunks overlap. For 11 questions it occurs in
  **no** chunk. The gold chunk contains the evidence for 94.0% of questions. Every retrieval table
  therefore reports a strict hit (gold chunk, or a chunk with identical text) and a *relaxed* hit (any chunk
  containing the evidence).
- Gold answers are short and only partly extractive: the answer appears verbatim in its chunk for 41.9% of
  Bangla and 27.1% of English test questions.

## 3. Method

Every metric is computed on `test_gold` against the **whole** corpus, both languages mixed. 95% confidence
intervals come from a bootstrap over questions (1000 resamples, seed 42); comparisons between systems are
paired bootstraps on the same questions, and Bangla–English gaps use an unpaired bootstrap. The dev split is
used for every choice (components, fusion weight, checkpoint); the test split only for reporting.

**Stage 1 — reproduce.** I re-ran NCTBench's retrieval configurations (BM25 with their tokenizer,
multilingual-E5-large dense retrieval, their weighted reciprocal-rank-fusion hybrid, and their
cross-encoder reranking) and scored them with both their recall code and mine (identical numbers). Reading
their code exposed three issues, each tested in isolation: the hybrid's ID handling, an English-only reranker,
and a 512-character cut before reranking (`results/repro_nctbench.md`).

**Stage 2 — retrieval sweep.** Four BM25 tokenizers (whitespace, theirs, Unicode-normalised, normalised +
their stemmer), four dense models (multilingual-E5 small/large, BGE-M3, a Bangla E5-small), a hybrid with the
best of each picked on dev and the fusion weight tuned on dev MRR@10, and two rerankers (an English MS-MARCO
MiniLM and bge-reranker-v2-m3), each with and without truncation (`results/stage2_retrieval.md`).

**Stage 3 — generation and judge.** Two 8B generators (Qwen3-8B and BanglaLLama-3.1-8B) answer every test
question with three contexts — NCTBench's best retriever (top 5), ours (top 5) and the gold chunk alone
("oracle") — and two prompts: *plain*, and *grounded* (cite chunks, say "I don't know" if the answer is
absent). Greedy decoding, 128 new tokens. Scored with token F1/EM; an LLM judge (gpt-oss-120b) rates
faithfulness on a stratified sample of 100 grounded answers. The oracle setting separates the two error sources:
oracle F1 is the answering ceiling, and oracle F1 minus retrieved F1 is what was lost in search
(`results/stage3_generation.md`).

**Stage 3b — truncation check.** 815 of 2800 outputs hit the 128-token cap, and the cap hit Bangla much more
often than English. Every capped output was regenerated with up to 384 tokens to test whether truncation
explains the answering gap.

**Stage 4 — fine-tuning.** multilingual-E5-small fine-tuned for one epoch on 10025 training questions paired
with their gold chunk, after removing every training chunk that equals or contains the evidence of a dev/test
question. Run A uses in-batch negatives only (MultipleNegativesRankingLoss); run B adds one BM25-mined hard
negative per question that is neither the gold text nor contains the question's evidence (a false-negative
filter, needed because 44.0% of evidence is duplicated). Both use the cached (GradCache) variant of the loss for
an effective batch of 128 on one T4, and keep the checkpoint with the best dev R@5
(`results/stage4_finetune.md`).

## 4. Results

### Retrieval (test_gold, R@5 with 95% CI)

| system | R@5 | bn R@5 | en R@5 |
| --- | --- | --- | --- |
| NCTBench hybrid as reproduced (ID bug) | 0.780 [0.720, 0.840] | 0.763 [0.667, 0.849] | 0.794 [0.710, 0.869] |
| Fixed hybrid (same models, IDs unified) | 0.860 [0.810, 0.910] | 0.860 [0.785, 0.925] | 0.860 [0.794, 0.916] |
| Tuned hybrid (BM25 norm+nctb + bge-m3, w=0.5) | 0.900 [0.855, 0.940] | 0.892 [0.828, 0.946] | 0.907 [0.850, 0.953] |
| Tuned hybrid + bge-reranker-v2-m3 | 0.910 [0.870, 0.945] | 0.892 [0.828, 0.946] | 0.925 [0.869, 0.972] |
| ft-B alone (fine-tuned e5-small) | 0.830 [0.775, 0.885] | 0.849 [0.774, 0.914] | 0.813 [0.738, 0.888] |

Source: `results/report_numbers.md`, recomputed from the committed rankings with the Stage 2 code. The last row
is a single dense model; it belongs next to the other dense models (bge-m3 0.785, base e5-small 0.755), not
next to the hybrids.

### Generation (token F1 on answerable test questions, 128-token outputs, 95% CI)

Qwen3-8B, the generator that answers in the question's language:

| context | prompt | bn F1 | en F1 |
| --- | --- | --- | --- |
| oracle (gold chunk) | plain | 0.509 [0.449, 0.571] | 0.639 [0.587, 0.692] |
| oracle (gold chunk) | grounded | 0.567 [0.505, 0.630] | 0.528 [0.477, 0.579] |
| NCTBench retriever, top 5 | plain | 0.345 [0.290, 0.399] | 0.518 [0.459, 0.577] |
| NCTBench retriever, top 5 | grounded | 0.365 [0.301, 0.429] | 0.370 [0.326, 0.416] |
| our retriever, top 5 | plain | 0.423 [0.358, 0.482] | 0.527 [0.473, 0.581] |
| our retriever, top 5 | grounded | 0.506 [0.435, 0.581] | 0.446 [0.398, 0.498] |

BanglaLLama-3.1-8B answers 68–99% of English questions in Bangla (English F1 ≈ 0.03), so it cannot be used for a
bilingual comparison; on Bangla it is below Qwen in every setting (oracle grounded 0.417 vs 0.567).

## 5. Findings

**1. NCTBench's hybrid fuses nothing.** BM25 returns chunk IDs as `str(int)`; the dense retriever returns
ChromaDB IDs of the form `chunk_XXXXXX`. Reciprocal-rank fusion keys on the ID, so no chunk ever receives both
scores: 0.00 chunks per question are fused (11.86 after the fix), and the "hybrid" top 10 equals the dense top 10
for 100.0% of questions. Unifying the IDs raises R@5 from 0.780 to 0.860, a paired gain of +0.080
[+0.025, +0.135] (p 0.009).

**2. Their hybrid R@3 does not reproduce.** NCTBench reports hybrid R@3 = 0.545. Their own code, run as
published, gives 0.730 [0.670, 0.795] — exactly the dense model's R@3, as the bug predicts. Their BM25 and
dense numbers reproduce closely (R@3 0.715 vs 0.678 and 0.730 vs 0.699), so the hybrid number in their table
looks like it came from a different run than the published code.

**3. An English-only reranker collapses Bangla.** NCTBench reranks with `ms-marco-MiniLM-L-6-v2`, trained on
English only. Over dense retrieval it changes Bangla R@5 by -0.409 [-0.538, -0.269] and English by
+0.047 [-0.028, +0.121]. In Stage 2 the same reranker on the tuned hybrid leaves Bangla R@5 reliably below
English (gap -0.764 untruncated). The multilingual bge-reranker-v2-m3 does not have this problem.

**4. After tuning, search shows no reliable Bangla gap.** The tuned hybrid's bn − en R@5 gap is
-0.014 [-0.102, +0.069]; with the bge reranker it is -0.033 [-0.122, +0.050]. Both intervals include zero.
The second interval still allows Bangla to be up to 0.122 lower, so a small gap is not ruled out at 200 questions. The
tuned hybrid beats its own parts (+0.115 R@5 over bge-m3, +0.050 [+0.010, +0.090] over BM25), and the
bge reranker adds precision rather than recall (MRR@10 +0.056 [+0.009, +0.104]; R@5 +0.010 [-0.030, +0.050]) at
790.1 ms per query on a T4.

**5. The remaining gap is in answering, and truncation explains none of it.** With the gold chunk and the plain
prompt, Qwen3-8B is reliably worse in Bangla: oracle bn − en F1 = -0.129 [-0.209, -0.053]. What Bangla loses
to *search* is no larger than what English loses (bn − en difference -0.026 [-0.097, +0.048] with our
retriever). Swapping NCTBench's retriever for ours recovers most of the search loss (grounded bn F1
0.365 → 0.506; oracle 0.567). Lifting the output cap from 128 to 384 tokens moves the plain oracle gap from
-0.129 to -0.134, a change of -0.004 [-0.011, +0.002]: gold answers are short, so the extra text costs as
much precision as it adds recall. Under the grounded prompt the gap disappears (oracle +0.039
[-0.043, +0.116]), largely because English grounded answers become full sentences, which lowers English F1.

**6. Fine-tuning helps Bangla most, and hard negatives help.** ft-B against base e5-small: Bangla R@5
+0.118 [+0.043, +0.194] (p 0.001), English +0.037 [-0.037, +0.112] (not reliable). ft-B and bge-m3 are not
reliably different (+0.045 [-0.015, +0.105] R@5), with about a fifth of the parameters (117,654,272 vs
567,786,457; ratio 0.21) and 384- instead of 1024-dimensional vectors. Hard negatives help: dev R@5 0.844 (B)
vs 0.831 (A), and on test ft_B − ft_A = +0.030 [+0.005, +0.055] (p 0.044). Training took 1.4 min (A) and
3.1 min (B) on a Tesla T4.

## 6. What surprised me

All four are from Stage 4 and were re-checked from `results/stage4_rankings.jsonl` (`results/report_numbers.md`).

- **A better embedder made a worse hybrid.** Replacing bge-m3 with ft-B inside the tuned hybrid lowers R@5 from
  0.900 to 0.865: -0.035 [-0.070, -0.010], p 0.036 (MRR@10 +0.016, not reliable). My hypothesis is that the
  BM25-mined hard negatives taught ft-B to agree with BM25, so fusing them adds less. One cheap check is
  consistent with this but does not prove it: ft-B's top 10 overlaps BM25's top 10 by 0.410 on average, against
  0.365 for base e5-small and 0.350 for bge-m3. Testing it properly would need an A-based hybrid and negatives
  mined by a dense model.
- **ft-B stopped returning cross-language chunks.** For English questions the share of Bangla chunks in the top 5
  fell from 0.164 (base) to 0.000. On this benchmark gold is always in the question's language, so this helps;
  it would hurt a cross-lingual use case.
- **R@1 fell for English with ft-A.** ft-A's English R@1 went from 0.486 to 0.402 while overall R@5 rose
  (0.755 → 0.800). Paired, the English R@1 drop is -0.084 [-0.187, +0.009] and its English R@5 change
  +0.009 [-0.075, +0.084]; neither is reliable, so this is a hint, not a finding.
- **Training stopped too early.** Dev R@5 was still rising at the last step in both runs (A 0.829 → 0.831,
  B 0.836 → 0.844 over the last quarter). A second epoch was not tried.

## 7. Error analysis

`results/error_analysis.md` lists 20 failures (10 bn, 10 en), picked by a fixed seeded rule from five buckets,
with rule-based cause tags. Bucket sizes on `test_gold`: the best system misses both gold and evidence for 9
questions; Qwen3-8B answers wrongly (F1 < 0.3) despite having the gold chunk for 45; the best system finds a
duplicate of the evidence instead of the gold chunk for 8; fine-tuning fixes 23 and breaks 8 (7 of them English).
The largest group of real failures is therefore answering with the right passage, not search. In the sample,
answer failures are mostly verbose or capped answers scored against short gold answers (an F1 artefact more than
a wrong answer); retrieval misses are mostly a passage from the same textbook outranking the gold one; and
4 of 20 "misses" are duplicated evidence, which the strict metric counts as wrong but a reader would not.

## 8. Limitations

- **One benchmark**, two subjects, four grades, 200 test questions (93 bn, 107 en), so per-language confidence intervals are wide.
- **One epoch** of fine-tuning, one seed, no hyperparameter search.
- **The judge is one LLM** (gpt-oss-120b); the human spot-check column of `results/stage3_judge_sheet.csv` is
  still empty.
- **The hand-check sheet** (`results/handcheck.csv`) for gold-answer quality is not filled in.
- **8B generators only**; larger models may close the answering gap differently.
- **T4 compute**: no models above 8B, no full-epoch sweeps.
- Token F1 penalises long answers and paraphrase, so it understates fluent answers; the judge partly covers this.

## 9. References

- Robertson & Zaragoza (2009). *The Probabilistic Relevance Framework: BM25 and Beyond.* Foundations and Trends in IR. — BM25, the sparse baseline.
- Karpukhin et al. (2020). *Dense Passage Retrieval for Open-Domain Question Answering.* EMNLP. — dual-encoder retrieval with in-batch negatives.
- Wang et al. (2022). *Text Embeddings by Weakly-Supervised Contrastive Pre-training.* arXiv:2212.03533. — E5, the base of the fine-tuned model and a Stage 2 baseline.
- Chen et al. (2024). *M3-Embedding: Multi-Linguality, Multi-Functionality, Multi-Granularity Text Embeddings Through Self-Knowledge Distillation.* Findings of ACL (arXiv:2402.03216). — BGE-M3, the best dense model in Stage 2.
- Cormack, Clarke & Büttcher (2009). *Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods.* SIGIR. — RRF, the hybrid's fusion rule.
- Nogueira & Cho (2019). *Passage Re-ranking with BERT.* arXiv:1901.04085. — cross-encoder reranking.
- Reimers & Gurevych (2019). *Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks.* EMNLP-IJCNLP. — the sentence-transformers framework used for training.
- Henderson et al. (2017). *Efficient Natural Language Response Suggestion for Smart Reply.* arXiv:1705.00652. — the in-batch-negatives ranking loss (MNRL).
- Gao, Zhang, Han & Callan (2021). *Scaling Deep Contrastive Learning Batch Size under Memory Limited Setup.* RepL4NLP. — GradCache, behind the cached MNRL loss.
- Lewis et al. (2020). *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks.* NeurIPS. — the RAG setup.
- Reza, Hossain, Rahman & Chayon (2026). *NCTBench: When the Textbook Becomes the Oracle — A Dual-Language Retrieval-Augmented QA Benchmark for Low-Resource Educational NLP.* Dataset and code (v1.0.0), https://huggingface.co/datasets/ShihabReza/nctb-qa, https://github.com/ShihabRezaAdit/nctb-bench-rag-benchmark. — the benchmark, corpus and baseline code reproduced here.
- Ekram et al. (2022). *BanglaRQA: A Benchmark Dataset for Under-resourced Bangla Language Reading Comprehension-based Question Answering with Diverse Question-Answer Types.* Findings of EMNLP. — related Bangla QA benchmark.
- Eyasir, Ahmed & Ibrahim (2026). *NCTB-QA: A Large-Scale Bangla Educational Question Answering Dataset and Benchmarking Performance.* arXiv:2603.05462. — related Bangla textbook QA dataset (different from NCTBench).
- *BHRE-RAG: A Benchmark and Retrieval-Augmented Framework for Advancing Comprehension-Based Question Answering in Bangla.* IEEE Xplore document 11491594 (ICCIT 2025 according to a secondary source; full author list not confirmed). — related Bangla RAG work.
