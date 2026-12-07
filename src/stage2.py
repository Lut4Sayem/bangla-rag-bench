"""Stage 2: compare BM25 variants, dense models, hybrid RRF and cross-encoder reranking.

python -m src.stage2           # full run; needs a GPU (Kaggle T4)
python -m src.stage2 --smoke   # 20 questions, BM25 + e5-small only, no rerankers; writes results/smoke/
"""
import argparse
import json
import os
import platform
import sys
from time import perf_counter

import numpy as np
import torch
from sentence_transformers import CrossEncoder

from src.data import md_table
from src.repro_nctbench import first_hit, mark_gold, read
from src.retrieval import BM25, BM25_VARIANTS, DENSE_MODELS, MAX_SEQ_LENGTH, RERANK_MODEL, Dense, rrf, top_k
from src.utils import DATA, RESULTS, SPLITS

POOL = 50
SMALL = "intfloat/multilingual-e5-small"
RERANKERS = {"msmarco": RERANK_MODEL, "bge": "BAAI/bge-reranker-v2-m3"}
WEIGHTS = [round(w, 1) for w in np.arange(0.3, 0.91, 0.1)]
CI_METRICS = ["R@1", "R@5", "R@10", "MRR@10"]
METRICS = [*CI_METRICS, "relaxed R@5", "xlang@5"]
B, SEED = 1000, 42


def metrics(runs, qs, langs):
    """Per-question metric arrays from runs = per question [(index, score)] best first."""
    rows = []
    for hits, q in zip(runs, qs):
        rank = [i for i, _ in hits[:10]]
        f = first_hit(rank, q["same"])
        r = first_hit(rank, q["same"] | q.get("contains", set()))
        rows.append([0 < f <= 1, 0 < f <= 5, f > 0, 1 / f if f else 0.0, 0 < r <= 5,
                     np.mean([langs[i] != q["language"] for i in rank[:5]])])
    return dict(zip(METRICS, np.array(rows, dtype=float).reshape(-1, len(METRICS)).T))


def boot(x, seed=SEED):
    """Bootstrap means of x over questions."""
    if len(x) == 0:
        return np.full(B, np.nan)
    return x[np.random.default_rng(seed).integers(0, len(x), (B, len(x)))].mean(1)


def ci(x):
    return np.percentile(boot(x), [2.5, 97.5])


def paired(a, b):
    """Mean of a - b, 95% CI and two-sided p (paired bootstrap, null-centred)."""
    d = a - b
    bs = boot(d)
    p = np.mean(np.abs(bs - d.mean()) >= abs(d.mean())) if len(d) else np.nan
    return d.mean(), *np.percentile(bs, [2.5, 97.5]), p


def gap(x, is_bn):
    """bn mean - en mean with an unpaired bootstrap 95% CI."""
    bs = boot(x[is_bn], SEED) - boot(x[~is_bn], SEED + 1)
    return x[is_bn].mean() - x[~is_bn].mean(), *np.percentile(bs, [2.5, 97.5])


def gap_notes(M, is_bn, best):
    """What the best config alone does not show: how wide its CI is, and which configs do have a gap."""
    _, lo, hi = gap(M[best]["R@5"], is_bn)
    out = (f" The interval still allows Bangla to be up to {-lo:.3f} lower, so a small gap is not ruled out."
           if lo < 0 < hi else "")
    worse = [(n, g[0]) for n, m in M.items() if (g := gap(m["R@5"], is_bn))[2] < 0]
    if worse:
        out += (" Configs where Bangla R@5 is reliably lower: "
                + ", ".join(f"`{n}` ({g:+.3f})" for n, g in worse) + ".")
    return out


def f3(x):
    return f"{x:.3f}"


def with_ci(x):
    lo, hi = ci(x)
    return f"{x.mean():.3f} [{lo:.3f}, {hi:.3f}]"


def fmt_p(p):
    return "<0.001" if p < 1e-3 else f"{p:.3f}"


def cold(d):
    """Dense search that encodes the query (no cache): for latency."""
    return lambda q: top_k(d.emb @ d._encode(d.query_prefix + q), POOL)


def fuse(bm25_hits, dense_hits, w):
    return [(i, s) for i, s, _ in rrf(bm25_hits, dense_hits, buggy_ids=False, w_dense=w, w_bm25=1 - w)][:POOL]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--smoke", action="store_true", help="20 questions, BM25 + e5-small only, no rerankers")
    smoke = ap.parse_args().smoke
    limit, out = (20, RESULTS / "smoke") if smoke else (None, RESULTS)
    dense_models = [SMALL] if smoke else list(DENSE_MODELS)
    rerankers = {} if smoke else RERANKERS

    device = "cuda" if torch.cuda.is_available() else "cpu"
    hardware = (f"GPU {torch.cuda.get_device_name(0)}" if device == "cuda"
                else f"CPU {platform.processor() or platform.machine()}, {os.cpu_count()} threads")
    print(f"hardware: {hardware}")
    for m in [*dense_models, *rerankers.values()]:
        print(f"device {device}: {m}")
    heavy = [m for m in [*dense_models, *rerankers.values()] if m != SMALL]
    if device == "cpu" and heavy and os.environ.get("ALLOW_CPU") != "1":
        sys.exit(f"No GPU, and these models must not load on CPU: {', '.join(heavy)}.\n"
                 "Run on a GPU (Kaggle T4), or use --smoke locally. ALLOW_CPU=1 forces it.")

    corpus = read(DATA / "corpus.jsonl")
    texts, ids, langs = ([c[k] for c in corpus] for k in ("text", "chunk_id", "language"))
    qs = {"dev": read(SPLITS / "dev.jsonl")[:limit], "test": read(SPLITS / "test_gold.jsonl")[:limit]}
    mark_gold(qs["dev"], texts, ids, relaxed=False)  # dev is only used for R@5 and MRR@10
    mark_gold(qs["test"], texts, ids)
    test = qs["test"]
    test_q = [q["question"] for q in test]
    assert {q["language"] for q in test} <= {"bn", "en"}

    def timed(fn):
        fn(test_q[0])  # warm-up
        t0 = perf_counter()
        for q in test_q:
            fn(q)
        return (perf_counter() - t0) / len(test_q) * 1000

    runs = {"dev": {}, "test": {}}  # split -> config -> per question [(index, score)] best first
    lat = {}  # config -> (search ms/query, rerank ms/query or None)
    bm25 = {}
    for v in BM25_VARIANTS:
        name = f"bm25_{v}"
        bm25[name] = b = BM25(texts, v)
        for s in runs:
            runs[s][name] = [b.search(q["question"], POOL) for q in qs[s]]
        lat[name] = (timed(lambda q: b.search(q, POOL)), None)
        print(name, "done")

    dense, dims = {}, []
    for m in dense_models:
        name = "dense_" + m.split("/")[1]
        dense[name] = d = Dense(m, ids, texts, batch_size=64 if device == "cuda" else 16, device=device)
        dims.append([m, d.dim, d.model.max_seq_length])
        for s in runs:
            d.cache_queries(f"smoke_{s}" if smoke else s, [q["question"] for q in qs[s]])
            runs[s][name] = [d.search(q["question"], POOL) for q in qs[s]]
        lat[name] = (timed(cold(d)), None)
        print(name, "done")

    # hybrid: components by dev R@5, dense weight by dev MRR@10
    dev_m = {n: metrics(r, qs["dev"], langs) for n, r in runs["dev"].items()}
    best_bm = max(bm25, key=lambda n: dev_m[n]["R@5"].mean())
    best_dense = max(dense, key=lambda n: dev_m[n]["R@5"].mean())

    def hybrid(split, w):
        return [fuse(b, d, w) for b, d in zip(runs[split][best_bm], runs[split][best_dense])]

    curve = {w: metrics(hybrid("dev", w), qs["dev"], langs) for w in WEIGHTS}
    w_best = max(WEIGHTS, key=lambda w: curve[w]["MRR@10"].mean())
    b, d = bm25[best_bm], dense[best_dense]
    for name, w in (("hybrid_tuned", w_best), ("hybrid_0.7", 0.7)):
        runs["test"][name] = hybrid("test", w)
        lat[name] = (timed(lambda q: fuse(b.search(q, POOL), cold(d)(q), w)), None)

    # rerank: pure cross-encoder reorder of the tuned hybrid's top 50
    base = runs["test"]["hybrid_tuned"]
    for short, m in rerankers.items():
        ce = CrossEncoder(m, max_length=MAX_SEQ_LENGTH, device=device)
        module = ce if isinstance(ce, torch.nn.Module) else ce.model
        if device == "cuda":
            module.half()
        print(f"{m}: device {next(module.parameters()).device}, dtype {next(module.parameters()).dtype}")
        ce.predict([("warm", "up")], show_progress_bar=False)
        for cut in (512, None):
            name = f"rerank_{short}_{'cut512' if cut else 'full'}"
            ranked, t = [], 0.0
            for q, hits in zip(test, base):
                cands = [i for i, _ in hits]
                t0 = perf_counter()
                s = np.asarray(ce.predict([(q["question"], texts[i][:cut]) for i in cands],
                                          batch_size=POOL, show_progress_bar=False), dtype=float)
                t += perf_counter() - t0
                ranked.append([(cands[j], s[j]) for j in np.argsort(-s, kind="stable")])
            runs["test"][name] = ranked
            lat[name] = (lat["hybrid_tuned"][0], t / len(test) * 1000)
            print(name, "done")
        del ce, module
        if device == "cuda":
            torch.cuda.empty_cache()

    is_bn = np.array([q["language"] == "bn" for q in test])
    M = {n: metrics(r, test, langs) for n, r in runs["test"].items()}
    out.mkdir(parents=True, exist_ok=True)
    plot(M, is_bn, out / "stage2_recall_by_lang.png")
    with open(out / "stage2_rankings.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for name, r in runs["test"].items():
            for hits, q in zip(r, test):
                f.write(json.dumps({"qid": q["qid"], "config": name, "chunk_ids": [ids[i] for i, _ in hits[:10]]}) + "\n")

    R5 = lambda n: (M[n]["R@5"].mean(), M[n]["MRR@10"].mean())
    rerank_names = [n for n in M if n.startswith("rerank")]
    best_rr = max(rerank_names, key=R5, default=None)
    best = max(M, key=R5)
    comps = []
    for a, c in [("hybrid_tuned", best_dense), ("hybrid_tuned", best_bm), *((n, "hybrid_tuned") for n in rerank_names)]:
        for k in ("R@5", "MRR@10"):
            dm, lo, hi, p = paired(M[a][k], M[c][k])
            comps.append([a, c, k, f"{dm:+.3f}", f"[{lo:+.3f}, {hi:+.3f}]", fmt_p(p)])
    gaps = []
    for n in dict.fromkeys(x for x in (best_bm, best_dense, "hybrid_tuned", best_rr, best) if x):
        g = [gap(M[n][k], is_bn) for k in ("R@5", "relaxed R@5")]
        gaps.append([n, f3(M[n]["R@5"][is_bn].mean()), f3(M[n]["R@5"][~is_bn].mean()),
                     *(f"{x:+.3f} [{lo:+.3f}, {hi:+.3f}]" for x, lo, hi in g)])

    g, lo, hi = gap(M[best]["R@5"], is_bn)
    verdict = ("The CI excludes zero: Bangla questions are retrieved worse, so part of the Bangla gap is already in search."
               if hi < 0 else
               "The CI excludes zero in Bangla's favour: search is not where Bangla loses." if lo > 0 else
               "The CI includes zero: at this sample size search shows no reliable Bangla gap.")
    para = (f"Best config by test R@5 is `{best}` (picked on test, so descriptive only): R@5 bn "
            f"{f3(M[best]['R@5'][is_bn].mean())} vs en {f3(M[best]['R@5'][~is_bn].mean())}, gap {g:+.3f} "
            f"[{lo:+.3f}, {hi:+.3f}]. {verdict}")
    if best_rr:
        eff = {lang: paired(M[best_rr]["R@5"][mask], M["hybrid_tuned"]["R@5"][mask])
               for lang, mask in (("bn", is_bn), ("en", ~is_bn))}
        para += (f" The best reranker (`{best_rr}`) changes R@5 by {eff['bn'][0]:+.3f} [{eff['bn'][1]:+.3f}, "
                 f"{eff['bn'][2]:+.3f}] for bn and {eff['en'][0]:+.3f} [{eff['en'][1]:+.3f}, {eff['en'][2]:+.3f}] "
                 "for en, relative to the tuned hybrid.")

    para += gap_notes(M, is_bn, best)

    md = ["# Stage 2: retrieval comparison\n",
          f"test_gold: {len(test)} questions ({is_bn.sum()} bn, {(~is_bn).sum()} en), searched against the whole "
          f"corpus ({len(texts)} chunks, bn and en mixed). dev ({len(qs['dev'])} questions) is used only to pick "
          "the hybrid's components and weight. A hit is the gold chunk or a chunk with identical text; relaxed R@5 "
          "also counts any chunk containing the question's normalized evidence. xlang@5 = share of the top 5 in "
          "the other language than the question.\n",
          f"95% CIs: bootstrap over questions ({B} resamples, seed {SEED}). Dense search is an exact brute-force "
          "numpy dot product over normalized embeddings, the same as a FAISS flat inner-product index. "
          f"Hardware: {hardware}.\n",
          "## Main table (test_gold)\n",
          md_table(["config", *CI_METRICS, "relaxed R@5", "xlang@5"],
                   [[n, *(with_ci(m[k]) for k in CI_METRICS), f3(m["relaxed R@5"].mean()), f3(m["xlang@5"].mean())]
                    for n, m in M.items()]),
          "## Per language (test_gold)\n",
          md_table(["config", "lang", "n", "R@1", "R@5", "R@10", "MRR@10", "relaxed R@5", "xlang@5"],
                   [[n, lang, int(mask.sum()), f3(m["R@1"][mask].mean()), with_ci(m["R@5"][mask]),
                     *(f3(m[k][mask].mean()) for k in ("R@10", "MRR@10", "relaxed R@5", "xlang@5"))]
                    for n, m in M.items() for lang, mask in (("bn", is_bn), ("en", ~is_bn))]),
          "![R@5 by language](stage2_recall_by_lang.png)\n",
          "## Dev tuning\n",
          f"Components picked by dev R@5: BM25 `{best_bm}`, dense `{best_dense}`.\n",
          md_table(["config", "dev R@5", "dev MRR@10"],
                   [[n, f3(dev_m[n]["R@5"].mean()), f3(dev_m[n]["MRR@10"].mean())] for n in (*bm25, *dense)]),
          f"Hybrid: RRF (k=60, pool {POOL}, unified chunk IDs), dense weight w and BM25 weight 1−w. "
          f"Chosen by dev MRR@10: **w = {w_best}**. `hybrid_0.7` uses NCTBench's 0.7/0.3.\n",
          md_table(["w", "dev R@5", "dev MRR@10"],
                   [[f"{w}{' (chosen)' if w == w_best else ''}", f3(c["R@5"].mean()), f3(c["MRR@10"].mean())]
                    for w, c in curve.items()]),
          "## Latency\n",
          f"Mean ms per test question, one query at a time, on {hardware}. Dense and hybrid include encoding the "
          f"query; rerank is the cross-encoder scoring the hybrid's top {POOL} (fp16 on GPU).\n",
          md_table(["config", "search ms/query", "rerank ms/query"],
                   [[n, f"{s:.1f}", "" if r is None else f"{r:.1f}"] for n, (s, r) in lat.items()]),
          "## Paired comparisons (test_gold)\n",
          "Δ = A − B on the same questions; 95% CI and two-sided p from a paired bootstrap.\n",
          md_table(["A", "B", "metric", "Δ", "95% CI", "p"], comps),
          "## Is the Bangla gap in search?\n",
          "Gap = bn − en, with an unpaired bootstrap 95% CI.\n",
          md_table(["config", "bn R@5", "en R@5", "gap R@5", "gap relaxed R@5"], gaps),
          para + "\n",
          "## Models\n",
          md_table(["model", "dim", "max_seq_length"], dims)]
    (out / "stage2_retrieval.md").write_text("\n".join(md), encoding="utf-8", newline="\n")
    for n, m in M.items():
        print(f"{n:28s} R@1 {f3(m['R@1'].mean())} R@5 {f3(m['R@5'].mean())} MRR@10 {f3(m['MRR@10'].mean())}")


def plot(M, is_bn, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names, x = list(M), np.arange(len(M))
    fig, ax = plt.subplots(figsize=(max(6, 0.7 * len(names)), 4.5))
    for k, (lang, mask, color) in enumerate((("bn", is_bn, "#1f77b4"), ("en", ~is_bn, "#ff7f0e"))):
        vals = np.array([M[n]["R@5"][mask].mean() for n in names])
        cis = np.array([ci(M[n]["R@5"][mask]) for n in names])
        ax.bar(x + (k - 0.5) * 0.4, vals, 0.4, yerr=[vals - cis[:, 0], cis[:, 1] - vals], capsize=2,
               color=color, label=f"{lang} (n={mask.sum()})")
    ax.set_xticks(x, names, rotation=45, ha="right")
    ax.set_ylabel("R@5 on test_gold (95% CI)")
    ax.set_ylim(0, 1)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    a, b = np.array([1.0, 1, 0, 1]), np.array([0.0, 1, 0, 0])
    dm, lo, hi, p = paired(a, b)
    assert dm == 0.5 and lo <= 0.5 <= hi and 0 <= p <= 1 and paired(a, a)[3] == 1
    assert gap(np.array([1.0, 1, 0, 0]), np.array([True, True, False, False]))[0] == 1
    q = {"same": {3}, "contains": {7}, "language": "bn"}
    m = metrics([[(7, 0), (3, 0)]], [q], ["bn"] * 5 + ["en"] * 5)
    assert m["R@1"][0] == 0 and m["MRR@10"][0] == 0.5 and m["relaxed R@5"][0] == 1 and m["xlang@5"][0] == 0.5
    main()
