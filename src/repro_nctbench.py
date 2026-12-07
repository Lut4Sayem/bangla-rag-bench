"""Reproduce NCTBench's retrieval results on test_gold and check their fusion and reranker.

Configs that need dense embeddings run only when cache/emb/<org>__<model>.npy exists.
"""
import json
from collections import Counter, defaultdict

import numpy as np

from src.data import md_table, normalize
from src.retrieval import BM25, EMB_DIR, Dense, Reranker, rrf
from src.utils import DATA, RESULTS, SPLITS

E5 = "intfloat/multilingual-e5-large"
KS = (1, 3, 5, 10)
THEIRS = {"bm25_nctb": (.452, .678), "dense_e5large": (.447, .699), "hybrid_buggy": (.455, .545),
          "rerank_dense": (.435, .575), "rerank_hybrid": (.435, .575), "rerank_bm25": (.390, .510)}


def their_recall_at_k(retrieved_ids, gold_chunk_id, k):
    """Verbatim logic of NCTBench evaluation/metrics.py recall_at_k (MIT)."""
    if not retrieved_ids or gold_chunk_id is None:
        return 0.0
    str_ids = [str(i) for i in retrieved_ids[:k]]
    str_gold = str(gold_chunk_id)
    padded_gold = f"chunk_{int(gold_chunk_id):06d}" if str(gold_chunk_id).isdigit() else str_gold
    return 1.0 if (str_gold in str_ids or padded_gold in str_ids) else 0.0


def read(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def first_hit(rank, good):
    return next((r for r, i in enumerate(rank, 1) if i in good), 0)


def mark_gold(qs, texts, ids, relaxed=True):
    """Set q["same"] (gold plus chunks with identical text) and, if relaxed,
    q["contains"] (chunks containing the normalized evidence)."""
    row = {cid: i for i, cid in enumerate(ids)}
    by_text = defaultdict(set)
    for i, t in enumerate(texts):
        by_text[t].add(i)
    norm = [normalize(t) for t in texts] if relaxed else None
    for q in qs:
        q["same"] = by_text[texts[row[q["chunk_id"]]]]
        if relaxed:
            ev = normalize(q["evidence"] or "")
            q["contains"] = {i for i, t in enumerate(norm) if ev in t} if ev else set()


def agg(scores):
    first = np.array([s["first"] for s in scores])
    relaxed = np.array([s["relaxed"] for s in scores])
    out = {f"R@{k}": float(np.mean((first > 0) & (first <= k))) for k in KS}
    out["MRR@10"] = float(np.mean(np.where(first > 0, 1 / np.maximum(first, 1), 0)))
    out["xlang@5"] = float(np.mean([s["xlang"] for s in scores]))
    out["relaxed R@5"] = float(np.mean((relaxed > 0) & (relaxed <= 5)))
    out["their"] = np.mean([s["theirs"] for s in scores], axis=0)
    return out


def f3(x):
    return f"{x:.3f}"


def main(model=E5, limit=None, out=RESULTS):
    corpus = read(DATA / "corpus.jsonl")
    qs = read(SPLITS / "test_gold.jsonl")[:limit]
    texts = [c["text"] for c in corpus]
    ids = [c["chunk_id"] for c in corpus]
    langs = [c["language"] for c in corpus]
    mark_gold(qs, texts, ids)

    bm25 = BM25(texts)
    first_stage = {"bm25_nctb": lambda q, n=10: [i for i, _ in bm25.search(q, n)]}
    rerank, n_both = {}, defaultdict(list)
    if (EMB_DIR / f"{model.replace('/', '__')}.npy").exists():
        dense = Dense(model, ids, texts)
        reranker = Reranker(texts, bm25, dense)
        print(f"devices: dense {dense.model.device}, cross-encoder {reranker.model.device}")

        def hybrid(buggy):
            def run(q, n=10):
                fused = rrf(bm25.search(q, 50), dense.search(q, 50), buggy)
                if n == 10:  # count once per question, not again for the reranker's pool
                    n_both[buggy].append(sum(x[2] == 2 for x in fused))
                return [i for i, *_ in fused[:n]]
            return run

        first_stage |= {"dense_e5large": lambda q, n=10: [i for i, _ in dense.search(q, n)],
                        "hybrid_buggy": hybrid(True), "hybrid_fixed": hybrid(False)}
        # NCTBench reranks the first stage's top 50
        rerank = {f"rerank_{name}": (base, 512) for name, base in
                  (("dense", "dense_e5large"), ("hybrid", "hybrid_buggy"), ("bm25", "bm25_nctb"))}
        rerank["rerank_dense_nocut"] = ("dense_e5large", None)
    else:
        print(f"no cached embeddings for {model}: running BM25 only")

    rankings = {}
    for name, fn in first_stage.items():
        rankings[name] = [fn(q["question"]) for q in qs]
    for name, (base, cut) in rerank.items():
        print(name)
        rankings[name] = [reranker.search(q["question"], first_stage[base](q["question"], 50), 10, cut)
                          for q in qs]

    scores = {}
    for name, ranks in rankings.items():
        scores[name] = [{
            "first": first_hit(rank, q["same"]),
            "relaxed": first_hit(rank, q["same"] | q["contains"]),
            "theirs": [their_recall_at_k([ids[i] for i in rank], q["chunk_id"], k) for k in KS],
            "xlang": np.mean([langs[i] != q["language"] for i in rank[:5]]),
        } for rank, q in zip(ranks, qs)]
    res = {name: {"all": agg(s), **{lang: agg([x for x, q in zip(s, qs) if q["language"] == lang])
                                    for lang in ("bn", "en")}} for name, s in scores.items()}

    out.mkdir(parents=True, exist_ok=True)
    write_report(res, qs, rankings, n_both, out)
    with open(out / "repro_rankings.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for name, ranks in rankings.items():
            for rank, q in zip(ranks, qs):
                f.write(json.dumps({"qid": q["qid"], "config": name, "chunk_ids": [ids[i] for i in rank]}) + "\n")
    for name, r in res.items():
        print(f"{name:20s} R@1 {f3(r['all']['R@1'])} R@3 {f3(r['all']['R@3'])} R@5 {f3(r['all']['R@5'])}")


def write_report(res, qs, rankings, n_both, out):
    their_differs = [n for n, r in res.items()
                     if not np.allclose(r["all"]["their"], [r["all"][f"R@{k}"] for k in KS])]
    md = ["# Reproducing NCTBench retrieval on test_gold\n",
          f"{len(qs)} questions searched against the whole corpus (bn and en mixed). A hit is the gold "
          "chunk_id or a chunk with identical text. 'theirs' = values reported by NCTBench.\n",
          "Their recall@k ID comparison gives the same numbers as ours for every config.\n" if not their_differs
          else f"Their recall@k ID comparison differs from ours for: {', '.join(their_differs)} (see 'their-way' rows).\n",
          "## Main table\n"]
    cols = ["R@1", "R@3", "R@5", "R@10", "MRR@10", "xlang@5", "relaxed R@5"]
    rows = []
    for n, r in res.items():
        a, th = r["all"], THEIRS.get(n, ("–", "–"))
        rows.append([n, f3(a["R@1"]), th[0], f3(a["R@3"]), th[1], *map(f3, (a[c] for c in cols[2:]))])
        if n in their_differs:
            rows.append([f"{n} (their-way)", f3(a["their"][0]), "", f3(a["their"][1]), "",
                         f3(a["their"][2]), f3(a["their"][3]), "", "", ""])
    md += [md_table(["config", "R@1", "R@1 theirs", "R@3", "R@3 theirs", *cols[2:]], rows),
           "xlang@5 = share of top-5 results in the other language than the question. "
           "relaxed = any chunk containing the question's normalized evidence counts.\n",
           "## Per language\n",
           md_table(["config", "lang", *cols],
                    [[n, lang, *(f3(r[lang][c]) for c in cols)] for n, r in res.items() for lang in ("bn", "en")])]

    md += ["## Bug verdicts\n"]
    if "hybrid_buggy" in res:
        R = lambda n, k="R@5", lang="all": res[n][lang][k]
        same = np.mean([a == b for a, b in zip(rankings["hybrid_buggy"], rankings["dense_e5large"])])
        md += [f"**(a) Hybrid fusion.** Chunks per question with both a BM25 and a dense score: buggy "
               f"{np.mean(n_both[True]):.2f} (max {max(n_both[True])}), fixed {np.mean(n_both[False]):.2f}. "
               f"hybrid_buggy top-10 equals dense top-10 for {same:.1%} of questions. "
               f"R@1/R@5: buggy {f3(R('hybrid_buggy', 'R@1'))}/{f3(R('hybrid_buggy'))}, "
               f"fixed {f3(R('hybrid_fixed', 'R@1'))}/{f3(R('hybrid_fixed'))}, "
               f"dense {f3(R('dense_e5large', 'R@1'))}/{f3(R('dense_e5large'))}.\n"]
        lines = []
        for rr, base in (("rerank_dense", "dense_e5large"), ("rerank_hybrid", "hybrid_buggy"), ("rerank_bm25", "bm25_nctb")):
            d = {lang: R(rr, k, lang) - R(base, k, lang) for lang in ("all", "bn", "en") for k in ("R@5",)}
            d1 = R(rr, "R@1") - R(base, "R@1")
            lines.append(f"- {rr} vs {base}: ΔR@1 {d1:+.3f}; ΔR@5 all {d['all']:+.3f}, bn {d['bn']:+.3f}, en {d['en']:+.3f}")
        md += ["**(b) Reranker vs its first stage.**\n", *lines, ""]
        md += [f"**(c) 512-char cut.** rerank_dense R@1/R@5 with cut {f3(R('rerank_dense', 'R@1'))}/"
               f"{f3(R('rerank_dense'))}, without {f3(R('rerank_dense_nocut', 'R@1'))}/{f3(R('rerank_dense_nocut'))}.\n"]
    else:
        md += ["Pending: needs cached dense embeddings.\n"]

    counts = Counter(min(len(q["contains"]), 6) for q in qs)
    gold_has = np.mean([bool(q["contains"] & q["same"]) for q in qs])
    md += ["## Chunk overlap\n",
           "Corpus chunks containing the question's normalized evidence (NFC, case-folded, whitespace collapsed).\n",
           md_table(["chunks", "questions"], [["6+" if c == 6 else c, counts[c]] for c in sorted(counts)]),
           f"Gold chunk contains the evidence for {gold_has:.1%} of questions; "
           f"{np.mean([len(q['contains']) > 1 for q in qs]):.1%} have more than one containing chunk.\n"]
    (out / "repro_nctbench.md").write_text("\n".join(md), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    assert their_recall_at_k([5, "chunk_000007"], 7, 2) == 1.0 and their_recall_at_k(["7"], 70, 1) == 0.0
    assert first_hit([4, 2, 9], {9, 2}) == 2 and first_hit([4], {1}) == 0
    main()
