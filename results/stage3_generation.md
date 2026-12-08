# Stage 3: generation and the Bangla gap

Models: `banglallama-3.1-8b`, `qwen3-8b`. Greedy decoding (temperature 0, seed 42), at most 128 new tokens. Contexts: `theirs` = NCTBench's best RAG retriever (rerank_hybrid, top 5, Stage 1 rankings), `ours` = rerank_bge_full top 5 (Stage 2), `oracle` = the gold chunk alone. Prompts: `plain`, `grounded` (cite chunks, reply "I don't know" / "জানি না" if absent); prompt version v1.

Scoring: token F1 and EM after NFC, lowercase, Bangla digits → ASCII, citation markers like [2] removed, punctuation (incl. । ॥) removed, whitespace tokens. `their F1` = NCTBench's `token_f1` on the same outputs (no citation stripping). 95% CIs: bootstrap over questions (1000 resamples, seed 42).

Outputs that hit the 128-token cap: 815 of 2800 (the cap cuts long answers, which lowers precision and so F1).

## Answer quality (answerable questions)

| model | context | prompt | lang | n | F1 [95% CI] | EM | their F1 | wrong language | at cap |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| banglallama-3.1-8b | theirs | plain | bn | 93 | 0.285 [0.235, 0.331] | 0.000 | 0.282 | 0.0% | 47.3% |
| banglallama-3.1-8b | theirs | plain | en | 107 | 0.032 [0.012, 0.055] | 0.000 | 0.032 | 95.3% | 53.3% |
| banglallama-3.1-8b | theirs | grounded | bn | 93 | 0.295 [0.242, 0.348] | 0.000 | 0.292 | 0.0% | 38.7% |
| banglallama-3.1-8b | theirs | grounded | en | 107 | 0.035 [0.016, 0.058] | 0.000 | 0.041 | 68.2% | 34.6% |
| banglallama-3.1-8b | ours | plain | bn | 93 | 0.359 [0.300, 0.409] | 0.022 | 0.354 | 0.0% | 57.0% |
| banglallama-3.1-8b | ours | plain | en | 107 | 0.024 [0.007, 0.045] | 0.000 | 0.024 | 97.2% | 42.1% |
| banglallama-3.1-8b | ours | grounded | bn | 93 | 0.383 [0.323, 0.439] | 0.043 | 0.380 | 0.0% | 49.5% |
| banglallama-3.1-8b | ours | grounded | en | 107 | 0.036 [0.013, 0.065] | 0.009 | 0.035 | 81.3% | 32.7% |
| banglallama-3.1-8b | oracle | plain | bn | 93 | 0.377 [0.318, 0.430] | 0.011 | 0.369 | 0.0% | 52.7% |
| banglallama-3.1-8b | oracle | plain | en | 107 | 0.020 [0.008, 0.035] | 0.000 | 0.020 | 99.1% | 45.8% |
| banglallama-3.1-8b | oracle | grounded | bn | 93 | 0.417 [0.355, 0.475] | 0.032 | 0.410 | 0.0% | 41.9% |
| banglallama-3.1-8b | oracle | grounded | en | 107 | 0.033 [0.008, 0.066] | 0.009 | 0.032 | 89.7% | 40.2% |
| qwen3-8b | theirs | plain | bn | 93 | 0.345 [0.290, 0.399] | 0.022 | 0.336 | 0.0% | 29.0% |
| qwen3-8b | theirs | plain | en | 107 | 0.518 [0.459, 0.577] | 0.159 | 0.518 | 0.0% | 0.0% |
| qwen3-8b | theirs | grounded | bn | 93 | 0.365 [0.301, 0.429] | 0.065 | 0.332 | 0.0% | 34.4% |
| qwen3-8b | theirs | grounded | en | 107 | 0.370 [0.326, 0.416] | 0.028 | 0.350 | 0.0% | 0.0% |
| qwen3-8b | ours | plain | bn | 93 | 0.423 [0.358, 0.482] | 0.054 | 0.414 | 0.0% | 35.5% |
| qwen3-8b | ours | plain | en | 107 | 0.527 [0.473, 0.581] | 0.168 | 0.527 | 0.0% | 0.0% |
| qwen3-8b | ours | grounded | bn | 93 | 0.506 [0.435, 0.581] | 0.118 | 0.452 | 0.0% | 33.3% |
| qwen3-8b | ours | grounded | en | 107 | 0.446 [0.398, 0.498] | 0.075 | 0.414 | 0.0% | 0.0% |
| qwen3-8b | oracle | plain | bn | 93 | 0.509 [0.449, 0.571] | 0.086 | 0.494 | 1.1% | 17.2% |
| qwen3-8b | oracle | plain | en | 107 | 0.639 [0.587, 0.692] | 0.224 | 0.639 | 0.0% | 0.0% |
| qwen3-8b | oracle | grounded | bn | 93 | 0.567 [0.505, 0.630] | 0.118 | 0.512 | 0.0% | 22.6% |
| qwen3-8b | oracle | grounded | en | 107 | 0.528 [0.477, 0.579] | 0.093 | 0.494 | 0.0% | 0.0% |


## Refusals and citations

Refusal = the output says "I don't know" / "জানি না" or a close variant (e.g. "not provided in the context", "জানা নেই", "তথ্য নেই", "উল্লেখ করা হয়নি"). On the unanswerable set (gold chunk and every chunk containing the evidence removed from `ours`) a refusal is the right answer; on answerable `grounded` rows it is a false refusal. Citation validity: among grounded answers that cite, the share whose cited numbers all exist in the context (1–5, or 1 for oracle).

| model | lang | n unans. | refusal (grounded) | refusal (plain) | false refusal (grounded, answerable) | cites ≥1 chunk | citations valid |
| --- | --- | --- | --- | --- | --- | --- | --- |
| banglallama-3.1-8b | bn | 46 | 0.0% | 0.0% | 0.0% | 0.0% | – |
| banglallama-3.1-8b | en | 54 | 5.6% | 1.9% | 1.9% | 22.4% | 91.7% |
| qwen3-8b | bn | 46 | 2.2% | 0.0% | 5.0% | 67.1% | 98.2% |
| qwen3-8b | en | 54 | 1.9% | 0.0% | 0.3% | 99.5% | 98.4% |


## Where the gap is lost: answering vs search

Answering ceiling = oracle F1. Lost in search = oracle F1 − retrieval F1 on the same questions (paired). bn−en = Bangla mean − English mean with an unpaired bootstrap CI; for "lost in search" this is how much more Bangla loses to retrieval than English.

| model | prompt | quantity | bn | en | bn−en |
| --- | --- | --- | --- | --- | --- |
| banglallama-3.1-8b | plain | oracle (ceiling) | 0.377 [0.318, 0.430] | 0.020 [0.008, 0.035] | +0.357 [+0.300, +0.409] |
| banglallama-3.1-8b | plain | theirs F1 | 0.285 [0.235, 0.331] | 0.032 [0.012, 0.055] | +0.253 [+0.198, +0.304] |
| banglallama-3.1-8b | plain | lost in search (theirs) | 0.093 [0.052, 0.135] | -0.011 [-0.034, 0.007] | +0.104 [+0.058, +0.151] |
| banglallama-3.1-8b | plain | ours F1 | 0.359 [0.300, 0.409] | 0.024 [0.007, 0.045] | +0.335 [+0.268, +0.387] |
| banglallama-3.1-8b | plain | lost in search (ours) | 0.019 [-0.009, 0.050] | -0.004 [-0.022, 0.014] | +0.022 [-0.011, +0.060] |
| banglallama-3.1-8b | grounded | oracle (ceiling) | 0.417 [0.355, 0.475] | 0.033 [0.008, 0.066] | +0.384 [+0.318, +0.447] |
| banglallama-3.1-8b | grounded | theirs F1 | 0.295 [0.242, 0.348] | 0.035 [0.016, 0.058] | +0.260 [+0.202, +0.313] |
| banglallama-3.1-8b | grounded | lost in search (theirs) | 0.122 [0.075, 0.171] | -0.002 [-0.032, 0.034] | +0.124 [+0.069, +0.181] |
| banglallama-3.1-8b | grounded | ours F1 | 0.383 [0.323, 0.439] | 0.036 [0.013, 0.065] | +0.348 [+0.278, +0.405] |
| banglallama-3.1-8b | grounded | lost in search (ours) | 0.034 [-0.006, 0.081] | -0.003 [-0.024, 0.021] | +0.036 [-0.010, +0.086] |
| qwen3-8b | plain | oracle (ceiling) | 0.509 [0.449, 0.571] | 0.639 [0.587, 0.692] | -0.129 [-0.209, -0.053] |
| qwen3-8b | plain | theirs F1 | 0.345 [0.290, 0.399] | 0.518 [0.459, 0.577] | -0.173 [-0.249, -0.092] |
| qwen3-8b | plain | lost in search (theirs) | 0.165 [0.097, 0.233] | 0.121 [0.068, 0.176] | +0.044 [-0.040, +0.128] |
| qwen3-8b | plain | ours F1 | 0.423 [0.358, 0.482] | 0.527 [0.473, 0.581] | -0.104 [-0.191, -0.018] |
| qwen3-8b | plain | lost in search (ours) | 0.086 [0.031, 0.144] | 0.112 [0.070, 0.157] | -0.026 [-0.097, +0.048] |
| qwen3-8b | grounded | oracle (ceiling) | 0.567 [0.505, 0.630] | 0.528 [0.477, 0.579] | +0.039 [-0.043, +0.116] |
| qwen3-8b | grounded | theirs F1 | 0.365 [0.301, 0.429] | 0.370 [0.326, 0.416] | -0.006 [-0.090, +0.074] |
| qwen3-8b | grounded | lost in search (theirs) | 0.203 [0.131, 0.272] | 0.158 [0.116, 0.199] | +0.045 [-0.042, +0.127] |
| qwen3-8b | grounded | ours F1 | 0.506 [0.435, 0.581] | 0.446 [0.398, 0.498] | +0.059 [-0.032, +0.145] |
| qwen3-8b | grounded | lost in search (ours) | 0.062 [0.011, 0.114] | 0.082 [0.045, 0.119] | -0.020 [-0.086, +0.042] |


## Faithfulness (LLM judge: `openai/gpt-oss-120b` on Groq)

100 of 100 sampled grounded answers judged (seed 42, stratified by language, model and context). Question asked: is every claim in the answer supported by the context? The full sheet with an empty `my_verdict` column is `stage3_judge_sheet.csv`.

| model | lang | n | supported | partly | unsupported | parse errors |
| --- | --- | --- | --- | --- | --- | --- |
| banglallama-3.1-8b | bn | 27 | 77.8% | 7.4% | 14.8% | 0 |
| banglallama-3.1-8b | en | 24 | 75.0% | 4.2% | 20.8% | 0 |
| qwen3-8b | bn | 25 | 84.0% | 0.0% | 16.0% | 0 |
| qwen3-8b | en | 24 | 91.7% | 4.2% | 4.2% | 0 |


## NCTBench metric check (task 0)

NCTBench's summary (`evaluation/results/enriched_summary_all.csv`) reports token F1 = 0.000 (config 1, BM25 + Llama,
grounded) and 0.007 (config 3, BM25 + Mixtral, grounded) next to ROUGE-L = 0.405 and 0.314. That pairing cannot come
from their metric code: `token_f1` and `rouge_l` in `evaluation/metrics.py` use the same `normalize_text` and the
same whitespace tokens, and the LCS of two token lists is never longer than their bag-of-tokens overlap, so per
answer ROUGE-L ≤ token F1. The same CSV row gives the proof: `token_f1_std` = 0.402 (config 1) and 0.361
(config 3); a mean of 0 over 199 answers with a standard deviation of 0.40 is impossible.

Cause: `evaluation/rescore_existing.py` recomputes F1 from the saved predictions (`f1_scores`) but only uses it for
the std and CI95 columns. The `token_f1` mean (and `bn_f1`, `en_f1`, `em`) is copied unchanged from the old
`summary_table.csv` row (`**base_row`), while ROUGE-L and BERTScore are recomputed from the current `predicted`
field. For configs 1 and 3 the old summary rows were written from a different (broken or earlier) run than the
predictions now on disk. **Verdict: not a bug in the metric functions; it is a stale-column bug in their results
pipeline**, so the reported F1 = 0 for BM25-grounded runs is wrong, and their BM25 vs dense generation comparison
should use the recomputed values (the per-answer files are not in the repo, so the true mean cannot be restored here).


## Where is the Bangla gap lost?

`banglallama-3.1-8b` (grounded): with the gold chunk the bn−en F1 gap is +0.384; with our retrieval it is +0.348, of which search accounts for -0.036 (Bangla loses +0.036 more F1 to retrieval than English) and answering for +0.384. `qwen3-8b` (grounded): with the gold chunk the bn−en F1 gap is +0.039; with our retrieval it is +0.059, of which search accounts for +0.020 (Bangla loses -0.020 more F1 to retrieval than English) and answering for +0.039.

Reading the tables (Qwen3-8B is the model that answers in the question's language, so it carries the comparison):

- **Search is not where Bangla loses more.** With our retriever, Qwen loses 0.06 F1 (grounded) / 0.09 (plain) to
  search in Bangla and 0.08 / 0.11 in English; the bn−en difference in "lost in search" is −0.02 / −0.03 with CIs
  spanning 0. With NCTBench's retriever the loss is 2–3× larger in both languages (bn 0.20, en 0.16 grounded), and
  Bangla loses slightly more (+0.045), but that difference is also not distinguishable from 0. Swapping their
  retriever for ours recovers most of the search loss: Qwen grounded bn F1 0.365 → 0.506 (oracle 0.567).
- **Where a gap exists, it is lost in answering.** Under the plain prompt Qwen is reliably worse in Bangla even
  with the gold chunk (oracle bn−en −0.13 [−0.21, −0.05]), and the retrieved settings show about the same gap
  (−0.10 to −0.17). Under the grounded prompt the gap disappears at every setting (oracle +0.04, ours +0.06, CIs
  spanning 0), partly because English grounded answers turn into full sentences (mean 17 vs 13 tokens), which
  costs F1 in English, not because Bangla answers improve much.
- **Output length is part of the answering gap.** 17–36% of Qwen's Bangla outputs hit the 128-token cap and none
  of its English outputs do: Bangla costs Qwen's tokenizer far more tokens per word, so the cap truncates Bangla
  answers and lowers their precision.
- **BanglaLLama-3.1-8B is not usable as a bilingual comparison.** It answers 68–99% of English questions in Bangla,
  so its English F1 (≈0.03) measures language following, not answering. On Bangla it is below Qwen at every setting
  (oracle grounded 0.417 vs 0.567), and it never cites chunks in Bangla.
- **Grounding works as an instruction, not as abstention.** Both models almost never refuse on the unanswerable set
  (0–6%), so the "reply I don't know" instruction is mostly ignored; they answer from the nearest chunk instead.
  The judge rates 76–92% of sampled grounded answers fully supported by their context, lowest for Bangla outputs
  (78–84%) and for BanglaLLama.
