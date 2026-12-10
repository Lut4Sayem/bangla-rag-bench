"""Stage 3 scoring: F1/EM, refusals, citations, LLM judge, gap split -> results/stage3_generation.md.

python -m src.stage3_eval              # score + judge (Groq, cached) + report
python -m src.stage3_eval --model-c    # also run model C on Ollama Cloud first (cached, appends to generations)
python -m src.stage3_eval --no-judge   # report from the judge cache only, no API calls

Keys come from the environment only (GROQ_API_KEY, OLLAMA_API_KEY).
"""
import argparse
import csv
import hashlib
import importlib.util
import json
import os
import re
import sys
import time
import unicodedata
import urllib.error
import urllib.request
from collections import Counter, defaultdict

import numpy as np

from src.data import md_table
from src.stage3_build import PROMPT_VERSION, read, stratified
from src.utils import DATA, ROOT, RESULTS, SEED

INPUTS = DATA / "stage3_inputs.jsonl"
GENS = RESULTS / "stage3_generations.jsonl"
LONG_GENS = RESULTS / "stage3_generations_long.jsonl"  # rows that hit MAX_NEW, redone with MAX_LONG
JUDGE_CACHE = RESULTS / "stage3_judge_cache.jsonl"
JUDGE_SHEET = RESULTS / "stage3_judge_sheet.csv"
REPORT = RESULTS / "stage3_generation.md"
B = 1000
RETRIEVED = ("theirs", "ours")
SETTINGS = (*RETRIEVED, "oracle")
MAX_NEW = 128
MAX_LONG = 384

# ---------------------------------------------------------------- scoring
_BN_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
_CITE = re.compile(r"\[\s*\d+(?:\s*[,;]\s*\d+)*\s*\]")


def norm_tokens(text):
    """NFC, lowercase, Bangla digits -> ASCII, punctuation (incl. । ॥) -> space, whitespace tokens.
    Citation markers like [2] are dropped first so grounded answers are not charged for citing."""
    t = unicodedata.normalize("NFC", _CITE.sub(" ", text)).lower().translate(_BN_DIGITS)
    t = "".join(" " if unicodedata.category(c).startswith(("P", "S")) else c for c in t)
    return t.split()


def f1(pred, gold):
    p, g = norm_tokens(pred), norm_tokens(gold)
    same = sum((Counter(p) & Counter(g)).values())
    return 0.0 if not same else 2 * same / (len(p) + len(g))


def em(pred, gold):
    return float(norm_tokens(pred) == norm_tokens(gold))


def their_metrics():
    """NCTBench's own token_f1 / exact_match (ext/ is not committed; None if absent)."""
    path = ROOT / "ext/nctb-bench/evaluation/metrics.py"
    if not path.exists():
        return None
    spec = importlib.util.spec_from_file_location("nctb_metrics", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # top-level imports are stdlib only; the model classes import lazily
    return mod


# ---------------------------------------------------------------- refusals and citations
_REFUSAL = re.compile("|".join([
    r"\bi\s+(?:do\s*n[o']?t|don't|dont|cannot|can't)\s+know\b", r"\bdon'?t\s+know\b", r"\bunknown to me\b",
    r"\b(?:is|are)\s+not\s+(?:provided|mentioned|stated|given|found|available|included|specified)\s+in\s+the\s+"
    r"(?:context|passage|text|chunks?)",
    r"\bthe\s+(?:context|passage|text)\s+does\s+not\s+(?:contain|provide|mention|include|say|specify)",
    r"\bno\s+(?:relevant\s+)?information\b", r"\bnot\s+enough\s+information\b",
    r"\bcannot\s+(?:be\s+)?(?:answer|determin|found|find)",
    r"জানি\s*না", r"জানিনা", r"জানা\s*নেই", r"জানা\s*যায়\s*না", r"উত্তর\s*(?:নেই|দেওয়া\s*নেই|পাওয়া\s*যায়নি)",
    r"তথ্য\s*(?:নেই|দেওয়া\s*নেই|পাওয়া\s*যায়নি)", r"উল্লেখ\s*(?:নেই|করা\s*(?:নেই|হয়নি))", r"বলা\s*হয়নি",
]), re.I)


def is_refusal(text):
    t = unicodedata.normalize("NFC", text).replace("’", "'").replace("‘", "'")
    return bool(_REFUSAL.search(t))


def wrong_language(text, lang):
    """Output not in the question's language: by the share of Bangla-script letters (>= 0.5 means Bangla)."""
    letters = [c for c in text if c.isalpha()]
    bn = sum("ঀ" <= c <= "৿" for c in letters) / len(letters) if letters else float(lang == "bn")
    return (bn < 0.5) if lang == "bn" else (bn >= 0.5)


def citations(text):
    return [int(n) for m in _CITE.findall(text) for n in re.findall(r"\d+", m)]


# ---------------------------------------------------------------- HTTP with back-off (Groq, Ollama Cloud)
class QuotaExhausted(Exception):
    pass


def post_json(url, payload, key, max_wait=90, tries=6):
    """POST JSON; back off on 429/5xx. A 429 that asks for a long wait (a daily quota) raises QuotaExhausted."""
    req = urllib.request.Request(url, json.dumps(payload).encode(), method="POST", headers={
        "Authorization": f"Bearer {key}", "Content-Type": "application/json", "User-Agent": "python-client/1.0"})
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(req, timeout=180) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", "replace")[:300]
            if e.code == 429 or e.code >= 500:
                wait = float(e.headers.get("retry-after") or 2 ** (attempt + 2))
                if e.code == 429 and (wait > max_wait or re.search(r"per day|daily|weekly|quota", body, re.I)):
                    raise QuotaExhausted(f"{e.code}: {body}")
                print(f"  HTTP {e.code}, waiting {wait:.0f}s")
                time.sleep(min(wait, max_wait))
                continue
            raise RuntimeError(f"HTTP {e.code}: {body}") from None
    raise QuotaExhausted("still rate-limited after retries")


def cache_key(model, version, prompt):  # same as src/stage3_generate.key
    return hashlib.sha256(json.dumps([model, version, prompt], ensure_ascii=False).encode()).hexdigest()


def append(path, row):
    with open(path, "a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------- model C (Ollama Cloud); code kept, not run by default
MODEL_C = ("gpt-oss-120b", "gpt-oss:120b")  # (name in results, Ollama Cloud model id)


def run_model_c(inputs):
    key = os.environ.get("OLLAMA_API_KEY")
    if not key:
        sys.exit("OLLAMA_API_KEY is not set")
    name, mid = MODEL_C
    done = {r["key"] for r in read(GENS) if r["model"] == name}
    todo = [r for r in inputs if r["prompt"] == "grounded" and r["setting"] in ("ours", "oracle")]
    print(f"model C {mid}: {len(todo)} rows, {sum(cache_key(mid, r['prompt_version'], r['text']) in done for r in todo)} cached")
    for r in todo:
        k = cache_key(mid, r["prompt_version"], r["text"])
        if k in done:
            continue
        t0 = time.perf_counter()
        try:
            out = post_json("https://ollama.com/api/chat", {
                "model": mid, "stream": False, "messages": [{"role": "user", "content": r["text"]}],
                "options": {"temperature": 0, "seed": SEED, "num_predict": MAX_NEW}}, key)
        except QuotaExhausted as e:
            print(f"model C: usage limit reached, stopping cleanly (re-run resumes from the cache). {e}")
            return
        append(GENS, {"id": r["id"], "model": name, "key": k, "output": out["message"]["content"].strip(),
                      "prompt_tokens": out.get("prompt_eval_count"), "output_tokens": out.get("eval_count"),
                      "seconds": round(time.perf_counter() - t0, 3)})
        done.add(k)


# ---------------------------------------------------------------- LLM judge (Groq)
JUDGE_MODEL = "openai/gpt-oss-120b"
JUDGE_VERSION = "j1"
JUDGE_PROMPT = (
    "You check whether an answer is faithful to a context. Ignore whether the answer is correct in the real "
    "world; judge only support by the context. Citation markers like [2] refer to the numbered chunks.\n"
    "Is every claim in the answer supported by the context?\n"
    "- supported: every claim is supported\n- partly: some claims are supported, some are not\n"
    "- unsupported: the main claim is not supported\n"
    "If the answer is a refusal (\"I don't know\" / \"জানি না\"), say supported if the context indeed lacks the "
    "answer, else unsupported.\n"
    'Reply with JSON only: {{"verdict": "supported|partly|unsupported", "reason": "<one line>"}}\n\n'
    "Context:\n{context}\n\nQuestion: {question}\n\nAnswer: {answer}")
N_JUDGE = 100
JUDGE_GAP = 60 / 25  # <= 25 requests/min


def context_of(row):
    return row["text"].split("Context:\n", 1)[1].rsplit("\n\nQuestion:", 1)[0]


def judge_sample(rows):
    """N_JUDGE grounded answerable rows, stratified by language, model and setting (seed 42)."""
    strata = defaultdict(list)
    for r in rows:
        if r["prompt"] == "grounded" and r["setting"] in SETTINGS:
            strata[r["language"], r["model"], r["setting"]].append(r)
    keys = sorted(strata)
    rng = np.random.default_rng(SEED)
    out = []
    for i, k in enumerate(keys):
        n = N_JUDGE // len(keys) + (i < N_JUDGE % len(keys))
        out += [strata[k][j] for j in sorted(rng.choice(len(strata[k]), n, replace=False))]
    return out


def run_judge(sample, call_api=True):
    cache = {r["key"]: r for r in read(JUDGE_CACHE)} if JUDGE_CACHE.exists() else {}
    key = os.environ.get("GROQ_API_KEY")
    if call_api and not key:
        print("GROQ_API_KEY not set: judging from the cache only")
        call_api = False
    new, last = 0, 0.0
    for r in sample:
        prompt = JUDGE_PROMPT.format(context=context_of(r), question=r["question"], answer=r["output"])
        k = cache_key(JUDGE_MODEL, JUDGE_VERSION, prompt)
        r["judge_key"] = k
        if k in cache or not call_api:
            continue
        time.sleep(max(0.0, JUDGE_GAP - (time.time() - last)))
        last = time.time()
        try:
            out = post_json("https://api.groq.com/openai/v1/chat/completions", {
                "model": JUDGE_MODEL, "messages": [{"role": "user", "content": prompt}], "temperature": 0,
                "seed": SEED, "max_completion_tokens": 1024, "reasoning_effort": "low",
                "response_format": {"type": "json_object"}}, key)
        except RuntimeError as e:  # e.g. 413 request too large: skip the row, nothing cached
            print(f"judge: skipped {r['id']} ({r['model']}): {e}")
            continue
        except QuotaExhausted as e:
            print(f"judge: quota reached after {new} new calls, stopping cleanly (re-run resumes). {e}")
            break
        raw = out["choices"][0]["message"]["content"]
        try:
            v = json.loads(raw)
            verdict, reason = str(v.get("verdict", "")).strip().lower(), str(v.get("reason", "")).strip()
        except json.JSONDecodeError:
            verdict, reason = "parse_error", raw[:200]
        cache[k] = {"key": k, "model": JUDGE_MODEL, "version": JUDGE_VERSION, "id": r["id"],
                    "gen_model": r["model"], "verdict": verdict, "reason": reason}
        append(JUDGE_CACHE, cache[k])
        new += 1
    print(f"judge: {new} new calls, {sum(r['judge_key'] in cache for r in sample)}/{len(sample)} judged")
    for r in sample:
        j = cache.get(r["judge_key"])
        r["verdict"], r["reason"] = (j["verdict"], j["reason"]) if j else ("", "")
    with open(JUDGE_SHEET, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "model", "language", "setting", "question", "gold_answer", "context", "answer",
                    "judge_verdict", "judge_reason", "my_verdict"])
        for r in sample:
            w.writerow([r["id"], r["model"], r["language"], r["setting"], r["question"], r["answer"],
                        context_of(r), r["output"], r["verdict"], r["reason"], ""])
    return sample


# ---------------------------------------------------------------- statistics (as in Stage 2)
def boot(x, seed=SEED):
    x = np.asarray(x, dtype=float)
    return x[np.random.default_rng(seed).integers(0, len(x), (B, len(x)))].mean(1)


def mci(x):
    lo, hi = np.percentile(boot(x), [2.5, 97.5])
    return f"{np.mean(x):.3f} [{lo:.3f}, {hi:.3f}]"


def gap_ci(bn, en):
    """bn mean - en mean, unpaired bootstrap 95% CI."""
    lo, hi = np.percentile(boot(bn, SEED) - boot(en, SEED + 1), [2.5, 97.5])
    return f"{np.mean(bn) - np.mean(en):+.3f} [{lo:+.3f}, {hi:+.3f}]"


def pct(x):
    return f"{100 * np.mean(x):.1f}%" if len(x) else "–"


# ---------------------------------------------------------------- main
METRIC_BUG = """\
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
"""

CONCLUSION = """\
Reading the tables (Qwen3-8B is the model that answers in the question's language, so it carries the comparison;
numbers are for the original 128-token outputs unless marked len384):

- **Search is not where Bangla loses more.** With our retriever, Qwen loses 0.06 F1 (grounded) / 0.09 (plain) to
  search in Bangla and 0.08 / 0.11 in English; the bn−en difference in "lost in search" is −0.02 / −0.03 with CIs
  spanning 0. With NCTBench's retriever the loss is 2–3× larger in both languages (bn 0.20, en 0.16 grounded), and
  Bangla loses slightly more (+0.045), but that difference is also not distinguishable from 0. Swapping their
  retriever for ours recovers most of the search loss: Qwen grounded bn F1 0.365 → 0.506 (oracle 0.567). At len384
  this is unchanged (bn−en difference −0.02 in both prompts with our retriever).
- **Where a gap exists, it is lost in answering.** Under the plain prompt Qwen is reliably worse in Bangla even
  with the gold chunk (oracle bn−en −0.13 [−0.21, −0.05]), and the retrieved settings show about the same gap
  (−0.10 to −0.17). Under the grounded prompt the gap disappears at every setting (oracle +0.04, ours +0.06, CIs
  spanning 0), partly because English grounded answers turn into full sentences (mean 17 vs 13 tokens), which
  costs F1 in English, not because Bangla answers improve much.
- **None of the answering gap was truncation.** The cap hit 17–36% of Qwen's answerable Bangla outputs per setting
  and none of its English ones, so it looked like a handicap for Bangla. Lifting it to 384 tokens does not close the
  gap: Qwen's oracle bn−en moves from −0.129 to −0.134 under the plain prompt (change −0.004 [−0.011, +0.002]) and
  from +0.039 to +0.030 under the grounded prompt (−0.009 [−0.018, −0.002]). With our retriever it moves by −0.013
  and −0.012, also against Bangla. The reason is that gold answers are short (about 8 words): the extra text adds
  little recall (+0.01 to +0.02) and costs about as much precision or more, so the cap was slightly flattering Bangla
  F1, not lowering it. The plain-prompt gap is therefore an answering gap, not an artefact of the output limit.
  Token F1 penalises length, so this says nothing about whether the longer answers are better to read.
- **BanglaLLama-3.1-8B is not usable as a bilingual comparison.** It answers 68–99% of English questions in Bangla,
  so its English F1 (≈0.03) measures language following, not answering. On Bangla it is below Qwen at every setting
  (oracle grounded 0.417 vs 0.567), and it never cites chunks in Bangla.
- **Grounding works as an instruction, not as abstention.** Both models almost never refuse on the unanswerable set
  (0–6%), so the "reply I don't know" instruction is mostly ignored; they answer from the nearest chunk instead.
  The judge rates 76–92% of sampled grounded answers fully supported by their context, lowest for Bangla outputs
  (78–84%) and for BanglaLLama.
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-c", action="store_true", help="run model C on Ollama Cloud before scoring")
    ap.add_argument("--no-judge", action="store_true", help="no judge API calls; use the cache only")
    args = ap.parse_args()

    inputs = read(INPUTS)
    if args.model_c:
        run_model_c(inputs)
    by_id = {r["id"]: r for r in inputs}
    long = {(r["id"], r["model"]): r for r in read(LONG_GENS)}
    rows = []
    for g in read(GENS):
        r = {**by_id[g["id"]], **g}
        r["f1"], r["em"] = f1(r["output"], r["answer"]), em(r["output"], r["answer"])
        r["refusal"] = is_refusal(r["output"])
        r["wrong_lang"] = wrong_language(r["output"], r["language"])
        r["capped"] = (r.get("output_tokens") or 0) >= MAX_NEW
        r["f1_long"], r["em_long"], r["capped_long"] = r["f1"], r["em"], False
        if r["capped"]:  # len384: the same prompt redone with a higher cap
            new = long.pop((r["id"], r["model"]), None)
            assert new and new["key"] == r["key"], f"no {MAX_LONG}-token rerun for {r['model']} {r['id']}"
            r["f1_long"], r["em_long"] = f1(new["output"], r["answer"]), em(new["output"], r["answer"])
            r["capped_long"] = new["output_tokens"] >= MAX_LONG
            r["drifted"] = not new["output"].startswith(r["output"].rstrip("\ufffd").rstrip())
        rows.append(r)
    assert not long, f"{len(long)} reruns do not belong to a capped row"
    assert len({(r["id"], r["model"]) for r in rows}) == len(rows), "duplicate generations"
    theirs = their_metrics()
    for r in rows:
        r["their_f1"] = theirs.token_f1(r["output"], r["answer"]) if theirs else np.nan
        r["their_em"] = theirs.exact_match(r["output"], r["answer"]) if theirs else np.nan
    models = sorted({r["model"] for r in rows})
    langs = ("bn", "en")
    print(f"{len(rows)} generations, models {models}")

    def sel(**kw):
        return [r for r in rows if all(r[k] == v for k, v in kw.items())]

    def col(rs, k):
        return np.array([r[k] for r in rs], dtype=float)

    capped = [r for r in rows if r["capped"]]
    md = ["# Stage 3: generation and the Bangla gap\n",
          f"Models: {', '.join(f'`{m}`' for m in models)}. Greedy decoding (temperature 0, seed {SEED}), at most "
          f"{MAX_NEW} new tokens. Contexts: `theirs` = NCTBench's best RAG retriever (rerank_hybrid, top 5, Stage 1 "
          "rankings), `ours` = rerank_bge_full top 5 (Stage 2), `oracle` = the gold chunk alone. Prompts: `plain`, "
          f"`grounded` (cite chunks, reply \"I don't know\" / \"জানি না\" if absent); prompt version {PROMPT_VERSION}.\n",
          "Scoring: token F1 and EM after NFC, lowercase, Bangla digits → ASCII, citation markers like [2] removed, "
          "punctuation (incl. । ॥) removed, whitespace tokens. `their F1` = NCTBench's `token_f1` on the same "
          "outputs (no citation stripping). 95% CIs: bootstrap over questions "
          f"({B} resamples, seed {SEED}).\n",
          f"Outputs that hit the {MAX_NEW}-token cap: {len(capped)} of {len(rows)}. `len384` replaces exactly these "
          f"with a rerun of the same prompt at up to {MAX_LONG} new tokens ({LONG_GENS.name}); all other rows are "
          f"identical in both versions. {sum(r['drifted'] for r in capped)} reruns do not start with their "
          f"{MAX_NEW}-token text (small numeric differences between runs), so for those the change is not purely the "
          "cap. Only the F1/EM and gap tables have a len384 version; everything marked (128), the refusal and "
          f"citation table and the judge use the {MAX_NEW}-token outputs.\n"]
    t = []
    for m in models:
        for lang in langs:
            rs = sel(model=m, language=lang)
            n, still = sum(r["capped"] for r in rs), sum(r["capped_long"] for r in rs)
            t.append([m, lang, len(rs), n, still])
    md.append(md_table(["model", "lang", "outputs (incl. unanswerable)", f"hit {MAX_NEW}, rerun",
                        f"still at {MAX_LONG}"], t) + "\n")

    # main table
    md.append("## Answer quality (answerable questions)\n")
    t = []
    for m in models:
        for s in SETTINGS:
            for p in ("plain", "grounded"):
                for lang in langs:
                    rs = sel(model=m, setting=s, prompt=p, language=lang)
                    if rs:
                        t.append([m, s, p, lang, len(rs), mci(col(rs, "f1")), mci(col(rs, "f1_long")),
                                  f"{col(rs, 'em').mean():.3f}", f"{col(rs, 'em_long').mean():.3f}",
                                  f"{np.nanmean(col(rs, 'their_f1')):.3f}", pct(col(rs, "wrong_lang")),
                                  pct(col(rs, "capped")), pct(col(rs, "capped_long"))])
    md.append(md_table(["model", "context", "prompt", "lang", "n", "F1 (128) [95% CI]", "F1 (len384) [95% CI]",
                        "EM (128)", "EM (len384)", "their F1 (128)", "wrong language (128)", "at 128 cap",
                        "at 384 cap"], t))

    # refusals, citations
    md.append("\n## Refusals and citations\n")
    md.append("Refusal = the output says \"I don't know\" / \"জানি না\" or a close variant (e.g. \"not provided in the "
              "context\", \"জানা নেই\", \"তথ্য নেই\", \"উল্লেখ করা হয়নি\"). On the unanswerable set (gold chunk and every "
              "chunk containing the evidence removed from `ours`) a refusal is the right answer; on answerable "
              "`grounded` rows it is a false refusal. Citation validity: among grounded answers that cite, the share "
              "whose cited numbers all exist in the context (1–5, or 1 for oracle).\n")
    t = []
    for m in models:
        for lang in langs:
            un = {p: sel(model=m, setting="unanswerable", prompt=p, language=lang) for p in ("plain", "grounded")}
            ans = [r for s in SETTINGS for r in sel(model=m, setting=s, prompt="grounded", language=lang)]
            gr = [r for r in sel(model=m, prompt="grounded", language=lang)]
            cited = [r for r in gr if citations(r["output"])]
            valid = [all(1 <= n <= len(r["chunk_ids"]) for n in citations(r["output"])) for r in cited]
            if not ans:
                continue
            t.append([m, lang, len(un["grounded"]), pct(col(un["grounded"], "refusal")),
                      pct(col(un["plain"], "refusal")), pct(col(ans, "refusal")),
                      pct([bool(citations(r["output"])) for r in gr]), pct(valid)])
    md.append(md_table(["model", "lang", "n unans.", "refusal (grounded)", "refusal (plain)",
                        "false refusal (grounded, answerable)", "cites ≥1 chunk", "citations valid"], t))

    # gap split
    md.append("\n## Where the gap is lost: answering vs search\n")
    md.append("Answering ceiling = oracle F1. Lost in search = oracle F1 − retrieval F1 on the same questions "
              "(paired). bn−en = Bangla mean − English mean with an unpaired bootstrap CI; for \"lost in search\" "
              "this is how much more Bangla loses to retrieval than English. The last column is the paired effect of "
              "lifting the cap: bn−en (len384) minus bn−en (128).\n")
    t, gaps = [], {}
    for m in models:
        for p in ("plain", "grounded"):
            lang_of = {r["qid"]: r["language"] for r in sel(model=m, setting="oracle", prompt=p)}
            if not lang_of:
                continue
            q = {lang: [k for k, v in lang_of.items() if v == lang] for lang in langs}

            def split(metric):
                f = {(s, r["qid"]): r[metric] for s in SETTINGS for r in sel(model=m, setting=s, prompt=p)}
                vals = {"oracle (ceiling)": {lang: [f["oracle", k] for k in q[lang]] for lang in langs}}
                for s in RETRIEVED:
                    vals[f"{s} F1"] = {lang: [f[s, k] for k in q[lang] if (s, k) in f] for lang in langs}
                    vals[f"lost in search ({s})"] = {lang: [f["oracle", k] - f[s, k] for k in q[lang] if (s, k) in f]
                                                     for lang in langs}
                return vals

            long_vals = split("f1_long")
            for name, v in split("f1").items():
                w = long_vals[name]
                gaps[m, p, name] = [np.mean(x["bn"]) - np.mean(x["en"]) for x in (v, w)]
                change = {lang: np.subtract(w[lang], v[lang]) for lang in langs}  # paired per question
                t.append([m, p, name, mci(v["bn"]), mci(w["bn"]), mci(v["en"]), mci(w["en"]),
                          gap_ci(v["bn"], v["en"]), gap_ci(w["bn"], w["en"]), gap_ci(change["bn"], change["en"])])
    md.append(md_table(["model", "prompt", "quantity", "bn (128)", "bn (len384)", "en (128)", "en (len384)",
                        "bn−en (128)", "bn−en (len384)", "change in bn−en"], t))

    # judge
    md.append(f"\n## Faithfulness (LLM judge: `{JUDGE_MODEL}` on Groq)\n")
    sample = run_judge(judge_sample([r for r in rows if r["model"] in models]), call_api=not args.no_judge)
    judged = [r for r in sample if r["verdict"]]
    md.append(f"{len(judged)} of {len(sample)} sampled grounded answers judged (seed {SEED}, stratified by language, "
              "model and context). Question asked: is every claim in the answer supported by the context? The full "
              f"sheet with an empty `my_verdict` column is `{JUDGE_SHEET.name}`. The judge saw the {MAX_NEW}-token "
              "answers; it was not rerun on len384.\n")
    t = []
    for m in models:
        for lang in langs:
            js = [r["verdict"] for r in judged if r["model"] == m and r["language"] == lang]
            c = Counter(js)
            if js:
                t.append([m, lang, len(js), *(pct([v == k for v in js]) for k in ("supported", "partly", "unsupported")),
                          c.get("parse_error", 0)])
    md.append(md_table(["model", "lang", "n", "supported", "partly", "unsupported", "parse errors"], t)
              if t else "No judge verdicts yet.\n")

    md += ["\n## NCTBench metric check (task 0)\n", METRIC_BUG]

    # where is the gap lost
    md.append("\n## Where is the Bangla gap lost?\n")
    lines = []
    for m in models:
        p = "grounded"
        if (m, p, "oracle (ceiling)") not in gaps:
            continue
        for i, cap in enumerate((f"{MAX_NEW}-token", "len384")):
            ceil, tot = gaps[m, p, "oracle (ceiling)"][i], gaps[m, p, "ours F1"][i]
            srch = gaps[m, p, "lost in search (ours)"][i]
            lines.append(f"`{m}` (grounded, {cap} outputs): with the gold chunk the bn−en F1 gap is {ceil:+.3f}; with "
                         f"our retrieval it is {tot:+.3f}, of which search accounts for {-srch:+.3f} (Bangla loses "
                         f"{srch:+.3f} more F1 to retrieval than English) and answering for {ceil:+.3f}.")
    md.append(" ".join(lines) + "\n\n" + CONCLUSION)
    REPORT.write_text("\n".join(md), encoding="utf-8", newline="\n")
    print(f"-> {REPORT}")


def _selfcheck():
    assert is_refusal("I don't know.") and is_refusal("I do not know") and is_refusal("I don’t know")
    assert is_refusal("জানি না।") and is_refusal('"আমি জানি না"') and is_refusal("জানিনা") and is_refusal("উত্তর নেই.")
    assert is_refusal("The answer is not provided in the context.") and is_refusal("এ বিষয়ে কোনো তথ্য নেই।")
    assert not is_refusal("না, প্রাণী কোষে কোষপ্রাচীর নেই [1]।") and not is_refusal("known as magma [1].")
    assert norm_tokens("উত্তর: ১২ টি [2]।") == ["উত্তর", "12", "টি"] and f1("a b [1]", "a b") == 1.0
    assert wrong_language("ই-কমার্স", "en") and not wrong_language("ICT [1]", "en") and wrong_language("ICT", "bn")
    assert citations("x [1], y [2, 3]") == [1, 2, 3]


if __name__ == "__main__":
    _selfcheck()
    main()
