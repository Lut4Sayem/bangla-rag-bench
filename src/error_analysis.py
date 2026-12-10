"""Error analysis on test_gold and the derived numbers REPORT.md needs. CPU only; reads committed results.

python -m src.error_analysis   # writes results/error_analysis.md and results/report_numbers.md
"""
import json
import random
from collections import Counter

import numpy as np

from src.data import md_table, normalize
from src.repro_nctbench import first_hit, mark_gold, read
from src.stage2 import ci, f3, fmt_p, metrics, paired
from src.stage3_eval import f1, is_refusal, norm_tokens
from src.utils import DATA, RESULTS, SEED, SPLITS

BEST = "rerank_bge_full"  # tuned hybrid + bge-reranker-v2-m3, Stage 2
GEN = ("qwen3-8b", "ours", "grounded")
BUCKETS = {
    "a": "retrieval miss by the best system (no gold and no evidence chunk in its top 5)",
    "b": "gold chunk retrieved, answer wrong (Qwen3-8B, grounded, F1 < 0.3)",
    "c": "evidence in 2+ chunks: the best system's top 5 has a copy of the evidence but not the gold chunk",
    "d": "fixed by fine-tuning: ft-B has gold in its top 5, base e5-small does not",
    "e": "broken by fine-tuning: base e5-small has gold in its top 5, ft-B does not",
}
PER_CELL = 2  # per (bucket, language): 5 buckets x 2 languages x 2 = 20


def rankings(name):
    out = {}
    for r in read(RESULTS / name):
        out.setdefault(r["config"], {})[r["qid"]] = r["chunk_ids"]
    return out


def short(text, n=90):
    t = " ".join(text.split()).replace("|", "/")
    return t if len(t) <= n else t[:n] + "…"


def main():
    corpus = read(DATA / "corpus.jsonl")
    texts, ids, langs = ([c[k] for c in corpus] for k in ("text", "chunk_id", "language"))
    src = [c["source"] for c in corpus]
    row = {c: i for i, c in enumerate(ids)}
    test = read(SPLITS / "test_gold.jsonl")
    mark_gold(test, texts, ids)
    is_bn = np.array([q["language"] == "bn" for q in test])
    R = {**{f"repro:{k}": v for k, v in rankings("repro_rankings.jsonl").items()},
         **{f"s2:{k}": v for k, v in rankings("stage2_rankings.jsonl").items()},
         **{f"s4:{k}": v for k, v in rankings("stage4_rankings.jsonl").items()}}
    runs = {n: [[(row[c], 0.0) for c in r[q["qid"]]] for q in test] for n, r in R.items()}
    M = {n: metrics(r, test, langs) for n, r in runs.items()}

    def rank(n, k):  # 1-based rank of the gold (or identical text) in config n for question k, 0 if not in top 10
        return first_hit([i for i, _ in runs[n][k]], test[k]["same"])

    gens = {r["id"]: r for r in read(RESULTS / "stage3_generations.jsonl") if r["model"] == GEN[0]}

    # --- buckets ---
    cand = {b: [] for b in BUCKETS}
    info = {}
    for k, q in enumerate(test):
        top = [i for i, _ in runs[f"s2:{BEST}"][k][:5]]
        strict, relaxed = rank(f"s2:{BEST}", k), first_hit(top, q["same"] | q["contains"])
        if not 0 < strict <= 5 and not relaxed:
            cand["a"].append(k)
        if not 0 < strict <= 5 and relaxed and len(q["contains"]) >= 2:
            cand["c"].append(k)
        g = gens.get(f"{q['qid']}|{GEN[1]}|{GEN[2]}")
        if g and 0 < strict <= 5 and f1(g["output"], q["answer"]) < 0.3:
            cand["b"].append(k)
            info[k] = g
        rb, rf = rank("s4:dense_e5-small_base", k), rank("s4:ft_B", k)
        if 0 < rf <= 5 and not 0 < rb <= 5:
            cand["d"].append(k)
        if 0 < rb <= 5 and not 0 < rf <= 5:
            cand["e"].append(k)

    rng, picked, used = random.Random(SEED), [], set()
    for b in BUCKETS:
        for lang in ("bn", "en"):
            pool = [k for k in cand[b] if test[k]["language"] == lang and k not in used]
            rng.shuffle(pool)
            for k in pool[:PER_CELL]:
                picked.append((b, k))
                used.add(k)
    for lang in ("bn", "en"):  # small cells leave slots: top each language up to 10 from what is left
        pool = [(b, k) for b in BUCKETS for k in cand[b] if test[k]["language"] == lang and k not in used]
        rng.shuffle(pool)
        for b, k in pool:
            if sum(test[x]["language"] == lang for _, x in picked) >= 5 * PER_CELL:
                break
            if k not in used:
                picked.append((b, k))
                used.add(k)

    def tag(b, k):
        q = test[k]
        if b in "ac":
            n = f"s2:{BEST}"
            r, top1 = rank(n, k), runs[n][k][0][0]
            if b == "c":
                return "evidence duplicated; the copy was retrieved"
            if not q["contains"]:
                return "evidence in no chunk"
            if r:
                return "gold ranked 6–10"
            if langs[top1] != q["language"]:
                return "other-language chunk at rank 1"
            gold_src = src[row[q["chunk_id"]]]
            return "same-book passage outranks gold" if src[top1] == gold_src else "other-book passage outranks gold"
        if b == "b":
            out, n_p, n_g = info[k]["output"], len(norm_tokens(info[k]["output"])), len(norm_tokens(q["answer"]))
            if is_refusal(out):
                return "refused"
            if int(info[k]["output_tokens"]) >= 128:
                return "hit the 128-token cap"
            if n_p >= 3 * max(n_g, 1):
                return "verbose answer (≥3× gold length)"
            if normalize(q["answer"]) not in normalize(texts[row[q["chunk_id"]]]):
                return "gold answer not verbatim in chunk"
            return "wrong span or fact"
        base, ft = "s4:dense_e5-small_base", "s4:ft_B"
        if b == "d":
            if langs[runs[base][k][0][0]] != q["language"]:
                return "base: other-language chunk at rank 1"
            return "base: gold ranked 6–10" if rank(base, k) else "base: gold outside top 10"
        return "ft-B: gold drops to 6–10" if rank(ft, k) else "ft-B: gold drops out of top 10"

    def returned(b, k):
        if b == "b":
            return short(info[k]["output"], 110)
        n = f"s2:{BEST}" if b in "ac" else ("s4:dense_e5-small_base" if b == "d" else "s4:ft_B")
        i = runs[n][k][0][0]
        who = {"a": "best", "c": "best", "d": "base", "e": "ft-B"}[b]
        return f"{who} rank 1 [{langs[i]}, {src[i]}]: {short(texts[i], 70)}"

    rows, tags = [], Counter()
    for b, k in sorted(picked, key=lambda x: (x[0], test[x[1]]["language"], test[x[1]]["qid"])):
        q, t = test[k], tag(b, k)
        tags[t] += 1
        rows.append([b, q["qid"], q["language"], short(q["question"], 80), short(q["answer"], 60), returned(b, k), t])

    md = ["# Error analysis (test_gold)\n",
          "Script: `src/error_analysis.py`. Sources: `stage2_rankings.jsonl` (best system = `rerank_bge_full`, the tuned "
          "hybrid + bge-reranker-v2-m3), `stage4_rankings.jsonl` (base e5-small, ft-B), `stage3_generations.jsonl` "
          f"(`{GEN[0]}`, context `{GEN[1]}`, prompt `{GEN[2]}`, 128-token outputs; F1 as in Stage 3).\n",
          "Buckets:\n", *(f"- **({b})** {d}: {len(cand[b])} questions "
                          f"({sum(test[k]['language'] == 'bn' for k in cand[b])} bn, "
                          f"{sum(test[k]['language'] == 'en' for k in cand[b])} en)" for b, d in BUCKETS.items()), "",
          f"Selection rule: for each bucket in order (a–e) and each language, the candidates not already picked are "
          f"shuffled with `random.Random({SEED})` (one generator for the whole run) and the first {PER_CELL} are taken; "
          "a question already picked is skipped. Languages left below 10 are then topped up from all their remaining "
          "candidates, shuffled with the same generator. "
          "Cause tags are assigned by fixed rules in the script, checked in this order — (a): evidence in no chunk → "
          "gold ranked 6–10 → other-language chunk at rank 1 → same-book / other-book passage at rank 1; (b): refusal → "
          "128-token cap → output ≥3× the gold length → gold answer not verbatim (normalized) in the gold chunk → "
          "wrong span or fact; (d)/(e): where the gold sat for the model that missed it.\n",
          "## Examples\n",
          md_table(["bucket", "qid", "lang", "question", "gold answer", "returned", "cause"], rows),
          "## Cause tags\n",
          md_table(["cause", "count"], [[t, n] for t, n in tags.most_common()])]
    (RESULTS / "error_analysis.md").write_text("\n".join(md), encoding="utf-8", newline="\n")
    print(f"examples {len(rows)} ({sum(r[2] == 'bn' for r in rows)} bn); tags {dict(tags)}")

    # --- derived numbers for REPORT.md ---
    def r5ci(n, mask=None):
        x = M[n]["R@5"] if mask is None else M[n]["R@5"][mask]
        lo, hi = ci(x)
        return f"{x.mean():.3f} [{lo:.3f}, {hi:.3f}]"

    def pr(a, b, k="R@5", mask=slice(None)):
        d, lo, hi, p = paired(M[a][k][mask], M[b][k][mask])
        return f"{d:+.3f} [{lo:+.3f}, {hi:+.3f}], p {fmt_p(p)}"

    head = [("NCTBench hybrid as reproduced (ID bug)", "repro:hybrid_buggy"),
            ("Fixed hybrid (same models, IDs unified)", "repro:hybrid_fixed"),
            ("Tuned hybrid (BM25 norm+nctb + bge-m3, w=0.5)", "s2:hybrid_tuned"),
            ("Tuned hybrid + bge-reranker-v2-m3", f"s2:{BEST}"),
            ("ft-B alone (fine-tuned e5-small)", "s4:ft_B")]
    r3 = np.array([0 < rank("repro:hybrid_buggy", k) <= 3 for k in range(len(test))], dtype=float)
    lo3, hi3 = ci(r3)
    en = ~is_bn

    def overlap(a, b, k=10):
        return np.mean([len({i for i, _ in runs[a][j][:k]} & {i for i, _ in runs[b][j][:k]}) / k for j in range(len(test))])

    E5S, BGEM3_BYTES = 117654272, 2271145830  # HF API: e5-small safetensors total; bge-m3 pytorch_model.bin size (fp32)
    out = ["# Derived numbers for REPORT.md\n",
           "Script: `src/error_analysis.py`, recomputed from the committed rankings with Stage 2's metric and bootstrap "
           "code (1000 resamples, seed 42). Prefix = source file: `repro:` repro_rankings.jsonl, `s2:` "
           "stage2_rankings.jsonl, `s4:` stage4_rankings.jsonl.\n",
           "## Headline R@5 (test_gold, 95% CI)\n",
           md_table(["system", "source", "R@5", "bn R@5", "en R@5"],
                    [[s, n, r5ci(n), r5ci(n, is_bn), r5ci(n, en)] for s, n in head]),
           "## Paired and other checks\n",
           md_table(["quantity", "value"], [
               ["fixed − buggy hybrid, R@5 (repro)", pr("repro:hybrid_fixed", "repro:hybrid_buggy")],
               ["buggy hybrid R@3 (repro; NCTBench reports 0.545)", f"{r3.mean():.3f} [{lo3:.3f}, {hi3:.3f}]"],
               ["rerank_dense − dense_e5large, R@5, bn (repro)", pr("repro:rerank_dense", "repro:dense_e5large", mask=is_bn)],
               ["rerank_dense − dense_e5large, R@5, en (repro)", pr("repro:rerank_dense", "repro:dense_e5large", mask=en)],
               ["ft_B − ft_A, R@5 (s4)", pr("s4:ft_B", "s4:ft_A")],
               ["ft_B − base e5-small, R@5, bn (s4)", pr("s4:ft_B", "s4:dense_e5-small_base", mask=is_bn)],
               ["ft_B − base e5-small, R@5, en (s4)", pr("s4:ft_B", "s4:dense_e5-small_base", mask=en)],
               ["ft_B − bge-m3, R@5 (s4)", pr("s4:ft_B", "s4:dense_bge-m3")],
               ["hybrid_ft_B − stage2 hybrid_tuned, R@5 (s4)", pr("s4:hybrid_ft_B", "s4:stage2_hybrid_tuned")],
               ["ft_A − base, R@1, en (s4)", pr("s4:ft_A", "s4:dense_e5-small_base", "R@1", en)],
               ["ft_A − base, R@5, en (s4)", pr("s4:ft_A", "s4:dense_e5-small_base", "R@5", en)],
               ["xlang@5 en questions: base → ft_B (s4)",
                f"{M['s4:dense_e5-small_base']['xlang@5'][en].mean():.3f} → {M['s4:ft_B']['xlang@5'][en].mean():.3f}"],
               ["top-10 overlap with BM25 norm+nctb: base e5-small / ft_B / bge-m3",
                " / ".join(f3(overlap(n, "s2:bm25_norm+nctb")) for n in
                           ("s4:dense_e5-small_base", "s4:ft_B", "s4:dense_bge-m3"))],
               ["e5-small parameters (HF API safetensors total)", f"{E5S:,}"],
               ["bge-m3 parameters (pytorch_model.bin bytes / 4, fp32)", f"{BGEM3_BYTES // 4:,}"],
               ["e5-small / bge-m3 parameter ratio", f"{E5S / (BGEM3_BYTES / 4):.2f}"],
           ])]
    (RESULTS / "report_numbers.md").write_text("\n".join(out), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
