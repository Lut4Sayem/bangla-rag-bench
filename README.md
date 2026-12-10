# bangla-rag-bench

Where does Bangla lose in retrieval-augmented QA: in search or in answering?
A re-analysis of the NCTBench Bangla/English textbook benchmark: reproduce it, fix a fusion bug, sweep retrievers,
measure generation with oracle contexts, and fine-tune a small multilingual embedder.
**Full write-up: [REPORT.md](REPORT.md).** Public Kaggle notebook:
[kaggle.com/code/lutfurrahmanlr/bangla-rag-bench](https://www.kaggle.com/code/lutfurrahmanlr/bangla-rag-bench).

## Headline numbers

R@5 on NCTBench `test_gold` (200 questions, whole bilingual corpus), 95% bootstrap CI
(source: [results/report_numbers.md](results/report_numbers.md)).

| system | R@5 | bn R@5 | en R@5 |
| --- | --- | --- | --- |
| NCTBench hybrid as reproduced (ID bug) | 0.780 [0.720, 0.840] | 0.763 [0.667, 0.849] | 0.794 [0.710, 0.869] |
| Fixed hybrid (same models, IDs unified) | 0.860 [0.810, 0.910] | 0.860 [0.785, 0.925] | 0.860 [0.794, 0.916] |
| Tuned hybrid (BM25 norm+nctb + bge-m3) | 0.900 [0.855, 0.940] | 0.892 [0.828, 0.946] | 0.907 [0.850, 0.953] |
| Tuned hybrid + bge-reranker-v2-m3 | 0.910 [0.870, 0.945] | 0.892 [0.828, 0.946] | 0.925 [0.869, 0.972] |
| ft-B alone (fine-tuned e5-small) | 0.830 [0.775, 0.885] | 0.849 [0.774, 0.914] | 0.813 [0.738, 0.888] |

After the fix and tuning, search shows no reliable Bangla gap; the remaining gap is in answering
(Qwen3-8B, gold chunk, plain prompt: bn − en F1 -0.129 [-0.209, -0.053]), and output truncation explains none of it.

## Repo map

```
src/data.py              Stage 0: download NCTBench (pinned revision), build corpus + leakage-safe splits
src/retrieval.py         BM25 variants, dense retrieval, RRF, rerankers (parts adapted from NCTBench, MIT)
src/repro_nctbench.py    Stage 1: reproduce NCTBench retrieval, test the fusion / reranker / cut issues
src/stage2.py            Stage 2: retrieval sweep, hybrid tuning, rerankers, bootstrap CIs
src/stage3_build.py      Stage 3: build generation inputs (contexts x prompts, unanswerable set)
src/stage3_generate.py   Stage 3: vLLM generation; --rerun-capped is Stage 3b
src/stage3_eval.py       Stage 3: F1/EM, refusals, citations, LLM judge, gap split
src/stage4.py            Stage 4: training data (--prepare), fine-tuning runs A/B, evaluation
src/error_analysis.py    Stage 5: error analysis + derived numbers for the report
results/                 every report (*.md) and the raw rankings / generations (*.jsonl) behind them
notebooks/kaggle_public.ipynb   public Kaggle notebook (also on Kaggle, link above): Stage 2 + Stage 4
REPORT.md                the write-up
```

`data/`, `cache/`, `models/` and `dist/` are generated and not committed.

## Reproduce

**Local, CPU (PowerShell).**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m src.data                        # data/corpus.jsonl, data/splits/*.jsonl, results/data_stats.md
python -m src.stage3_build                # data/stage3_inputs.jsonl
python -m src.stage4 --prepare            # data/stage4_train.jsonl (BM25 only)
python -m src.stage3_eval --no-judge      # results/stage3_generation.md from the committed generations + judge cache
python -m src.error_analysis              # results/error_analysis.md, results/report_numbers.md
$env:ALLOW_CPU = "1"; python -m src.stage4 --smoke   # optional plumbing test, small corpus
```

**GPU, Kaggle.** Zip the inputs, upload the zip as a Kaggle dataset, and run one notebook cell per stage with
*Save & Run All (Commit)* so the outputs are kept.

```powershell
# example: Stage 4 (Stage 2 needs src, requirements.txt, data; Stage 3 adds data\stage3_inputs.jsonl)
Compress-Archive -Force -DestinationPath dist\kaggle_stage4.zip -Path src, requirements.txt, data, `
  cache\emb\BAAI__bge-m3.*, results\stage2_rankings.jsonl
```

Kaggle cell (same copy step for every stage; it works whether or not Kaggle unzipped the dataset):

```python
import glob, os, shutil, zipfile
dst = "/kaggle/working/p"
hits = glob.glob("/kaggle/input/**/src/utils.py", recursive=True)
if hits:
    shutil.copytree(os.path.dirname(os.path.dirname(hits[0])), dst, dirs_exist_ok=True)
else:
    zipfile.ZipFile(glob.glob("/kaggle/input/**/*.zip", recursive=True)[0]).extractall(dst)
!pip install -q -U sentence-transformers rank_bm25
%cd /kaggle/working/p
!python -m src.stage4          # or src.repro_nctbench / src.stage2 / src.stage3_generate [--rerun-capped]
```

Stage 3 generation also needs vLLM, pinned to the version it ran with, on GPU T4 x2:

```python
!pip install -q "vllm==0.12.0"
!python -m src.stage3_generate                 # Stage 3b: add --rerun-capped
# T4 settings, already set inside src/stage3_generate.py (no action needed):
#   env VLLM_ATTENTION_BACKEND=TRITON_ATTN, VLLM_USE_FLASHINFER_SAMPLER=0 (set before vLLM is imported)
#   LLM(..., gpu_memory_utilization=0.85, max_num_seqs=64)
```

The judge in `src.stage3_eval`
calls Groq and reads `GROQ_API_KEY` from the environment; its answers are cached in
`results/stage3_judge_cache.jsonl`, so `--no-judge` rebuilds the report without any API call.

### What runs where

| stage | where | notes |
| --- | --- | --- |
| 0 data, 3 build, 3 eval, 4 prepare, 5 error analysis | laptop CPU | minutes; no GPU |
| 1 reproduce, 2 retrieval sweep | Kaggle, 1x T4 | encodes the corpus with each dense model; bge reranker costs 790.1 ms/query |
| 3 generation, 3b rerun of capped outputs | Kaggle, 2x T4 | vLLM, two 8B models |
| 4 fine-tuning + evaluation | Kaggle, 1x T4 | training 1.4 min (A) and 3.1 min (B) |

Wall-clock times for whole stages were not logged; the numbers above are the ones in `results/`.

## Licenses

- **This repository's code:** MIT, see [LICENSE](LICENSE). Data, models and the adapted NCTBench code keep their
  own licenses below.
- **NCTBench dataset** (`ShihabReza/nctb-qa`): "CC BY 4.0" (dataset card `license: cc-by-4.0`; `CITATION.cff`
  `license: CC-BY-4.0`). The corpus and splits here are derived from it; attribution below.
- **NCTBench code** (github.com/ShihabRezaAdit/nctb-bench-rag-benchmark): "MIT License, Copyright (c) 2026
  Md Shihab Reza, Sk Muktadir Hossain, Kazi Abdur Rahman, Muhammad Hasibur Rashid Chayon". The BM25 tokenizer,
  query expansion and reranking pipeline in `src/retrieval.py` are adapted from it.
- **Models** (license field of each Hugging Face model card, checked 2026-12-11; weights are downloaded, never
  redistributed): `intfloat/multilingual-e5-small` and `-large`: mit · `BAAI/bge-m3`: mit ·
  `BAAI/bge-reranker-v2-m3`: apache-2.0 · `cross-encoder/ms-marco-MiniLM-L-6-v2`: apache-2.0 ·
  `kazalbrur/bangla-embed-e5-small`: mit · `Qwen/Qwen3-8B`: apache-2.0 ·
  `BanglaLLM/BanglaLLama-3.1-8b-bangla-alpaca-orca-instruct-v0.0.1`: llama3.1 (Llama 3.1 Community License) ·
  `openai/gpt-oss-120b` (judge, via Groq): apache-2.0.
- The fine-tuned ft-A/ft-B weights are not published here.

## Credits

[NCTBench](https://huggingface.co/datasets/ShihabReza/nctb-qa) by Md Shihab Reza, Sk Muktadir Hossain,
Kazi Abdur Rahman and Muhammad Hasibur Rashid Chayon, licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); their code is MIT-licensed. Retrieval and training
use [sentence-transformers](https://www.sbert.net/), [rank_bm25](https://github.com/dorianbrown/rank_bm25) and
the models listed above. Generation uses [vLLM](https://github.com/vllm-project/vllm). References are in
[REPORT.md](REPORT.md#9-references).
