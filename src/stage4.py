"""Stage 4: fine-tune multilingual-e5-small on the train questions and re-run the Stage 2 comparison.

python -m src.stage4 --prepare            # build data/stage4_train.jsonl (BM25 only, CPU is fine)
python -m src.stage4                      # train runs A and B and evaluate; needs CUDA (Kaggle T4)
ALLOW_CPU=1 python -m src.stage4 --smoke  # 64 pairs, 4 steps, 20 questions, small corpus; writes results/smoke/
"""
import os

# one GPU: with 2 visible the Trainer wraps the model in DataParallel, which the cached loss does not use
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

import argparse
import json
import math
import sys
from collections import Counter
from functools import cache
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from datasets import Dataset
from sentence_transformers import (CrossEncoder, SentenceTransformer, SentenceTransformerTrainer,
                                   SentenceTransformerTrainingArguments)
from sentence_transformers.losses import CachedMultipleNegativesRankingLoss
from sentence_transformers.training_args import BatchSamplers
from transformers import TrainerCallback

from src.data import md_table, normalize
from src.repro_nctbench import mark_gold, read
from src.retrieval import BM25, E5_PREFIXES, EMB_DIR, MAX_SEQ_LENGTH, top_k
from src.stage2 import CI_METRICS, POOL, RERANKERS, SMALL, WEIGHTS, f3, fmt_p, fuse, gap, metrics, paired, with_ci
from src.utils import DATA, RESULTS, ROOT, SEED, SPLITS, set_seed

TRAIN = DATA / "stage4_train.jsonl"
BM25_VARIANT = "norm+nctb"
QP, PP = E5_PREFIXES
BGE = "BAAI/bge-m3"


def prepare():
    """Train rows with gold text and a BM25 hard negative, minus anything that touches dev/test."""
    corpus = read(DATA / "corpus.jsonl")
    texts = [c["text"] for c in corpus]
    row = {c["chunk_id"]: i for i, c in enumerate(corpus)}
    norm = [normalize(t) for t in texts]
    held = read(SPLITS / "dev.jsonl") + read(SPLITS / "test_gold.jsonl")
    held_rows = {row[q["chunk_id"]] for q in held}
    held_texts = {texts[i] for i in held_rows}
    held_ev = {e for q in held if (e := normalize(q["evidence"] or ""))}

    @cache
    def leak(i):
        if i in held_rows:
            return "gold chunk of a dev/test question"
        if texts[i] in held_texts:
            return "text identical to a dev/test gold chunk"
        if any(e in norm[i] for e in held_ev):
            return "contains a dev/test question's evidence"
        return None

    train = read(SPLITS / "train.jsonl")
    bm25 = BM25(texts, BM25_VARIANT)
    rows, dropped, langs = [], Counter(), Counter()
    for q in train:
        g = row[q["chunk_id"]]
        if reason := leak(g):
            dropped[reason] += 1
            continue
        ev = normalize(q["evidence"] or "")
        # false-negative filter: not the gold text, not containing this question's evidence, and no dev/test leak
        neg = next((i for i, _ in bm25.search(q["question"], 30)
                    if texts[i] != texts[g] and not (ev and ev in norm[i]) and not leak(i)), None)
        rows.append({"qid": q["qid"], "question": q["question"], "language": q["language"],
                     "chunk_id": q["chunk_id"], "pos": texts[g],
                     "neg_chunk_id": None if neg is None else corpus[neg]["chunk_id"],
                     "neg": None if neg is None else texts[neg]})
        langs[q["language"], neg is not None] += 1

    # independent leakage asserts over everything that will be trained on
    seen = {r["pos"] for r in rows} | {r["neg"] for r in rows if r["neg"]}
    assert not {row[r["chunk_id"]] for r in rows} & held_rows
    assert not seen & held_texts
    assert not any(e in normalize(t) for t in seen for e in held_ev)

    with open(TRAIN, "w", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    print(f"train questions {len(train)}, kept {len(rows)}, dropped {sum(dropped.values())}:")
    for reason, n in dropped.items():
        print(f"  {reason}: {n}")
    for lang in sorted({l for l, _ in langs}):
        print(f"  {lang}: {langs[lang, True]} with hard negative, {langs[lang, False]} without")


def encode(model, inputs):
    return model.encode(inputs, batch_size=128 if model.device.type == "cuda" else 16,
                        normalize_embeddings=True, convert_to_numpy=True)


def search_all(P, Q, k=POOL):
    return [top_k(P @ v, k) for v in Q]


class DevCurve(TrainerCallback):
    """Dev R@5 at ~25% steps of the epoch; saves the model whenever it is the best so far."""

    def __init__(self, model, dev_r5, save_dir):
        self.model, self.dev_r5, self.save_dir = model, dev_r5, save_dir
        self.curve, self.best, self.eval_s = [], -1.0, 0.0

    def check(self, step):
        t0 = perf_counter()
        r5 = self.dev_r5(self.model)
        self.curve.append((step, r5))
        better = r5 > self.best
        if better:
            self.best = r5
            self.model.save(str(self.save_dir))
        self.eval_s += perf_counter() - t0
        print(f"step {step}: dev R@5 {r5:.3f}{' (best, saved)' if better else ''}")

    def on_step_end(self, args, state, control, **kwargs):
        n = state.max_steps
        if state.global_step in {max(1, round(n * f / 4)) for f in range(1, 5)}:
            self.check(state.global_step)
            self.model.train()


def train_run(rows, hard, smoke, dev_r5, save_dir, device):
    set_seed()
    torch.manual_seed(SEED)
    model = SentenceTransformer(SMALL, device=device)
    model.max_seq_length = MAX_SEQ_LENGTH
    cols = {"anchor": [QP + r["question"] for r in rows], "positive": [PP + r["pos"] for r in rows]}
    if hard:
        cols["negative"] = [PP + r["neg"] for r in rows]
    bs, mini = (16, 8) if smoke else (128, 32)
    steps = 4 if smoke else len(rows) // bs
    args = SentenceTransformerTrainingArguments(
        output_dir=str(save_dir.parent / "trainer"), num_train_epochs=1, max_steps=steps if smoke else -1,
        per_device_train_batch_size=bs, learning_rate=2e-5, warmup_steps=math.ceil(0.1 * steps),
        fp16=device == "cuda", batch_sampler=BatchSamplers.NO_DUPLICATES, seed=SEED, data_seed=SEED,
        save_strategy="no", logging_steps=max(1, steps // 10), report_to="none")
    cb = DevCurve(model, dev_r5, save_dir)
    cb.check(0)
    trainer = SentenceTransformerTrainer(model=model, args=args, train_dataset=Dataset.from_dict(cols),
                                         loss=CachedMultipleNegativesRankingLoss(model, mini_batch_size=mini),
                                         callbacks=[cb])
    t0 = perf_counter()
    trainer.train()
    total = perf_counter() - t0
    if cb.curve[-1][0] != trainer.state.global_step:  # NO_DUPLICATES can end the epoch early
        cb.check(trainer.state.global_step)
    del trainer, model
    if device == "cuda":
        torch.cuda.empty_cache()
    return cb.curve, cb.eval_s, total


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--prepare", action="store_true", help="build data/stage4_train.jsonl and exit")
    ap.add_argument("--smoke", action="store_true", help="64 pairs, 4 steps, 20 questions, no reranker/bge-m3")
    a = ap.parse_args()
    if a.prepare:
        return prepare()
    smoke = a.smoke

    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpu = torch.cuda.get_device_name(0) if device == "cuda" else None
    print(f"GPU: {gpu or 'none'}")
    if device == "cpu" and not (smoke and os.environ.get("ALLOW_CPU") == "1"):
        sys.exit("No CUDA. Run on a GPU (Kaggle T4); on CPU only `--smoke` with ALLOW_CPU=1 is allowed.")
    set_seed()

    limit, out = (20, RESULTS / "smoke") if smoke else (None, RESULTS)
    models_dir = (ROOT / "models" / "smoke" if smoke
                  else Path("/kaggle/working/models") if Path("/kaggle/working").exists() else ROOT / "models")
    corpus = read(DATA / "corpus.jsonl")
    qs = {"dev": read(SPLITS / "dev.jsonl")[:limit], "test": read(SPLITS / "test_gold.jsonl")[:limit]}
    if smoke:  # shortcut: a 300-chunk corpus plus the gold chunks keeps CPU encoding short; plumbing only
        keep = {q["chunk_id"] for s in qs.values() for q in s}
        corpus = [c for i, c in enumerate(corpus) if i < 300 or c["chunk_id"] in keep]
    texts, ids, langs = ([c[k] for c in corpus] for k in ("text", "chunk_id", "language"))
    mark_gold(qs["dev"], texts, ids, relaxed=False)
    mark_gold(qs["test"], texts, ids)
    dev, test = qs["dev"], qs["test"]
    q_text = {s: [q["question"] for q in v] for s, v in qs.items()}

    rows = [r for r in read(TRAIN) if r["neg"]]  # same questions for A and B
    if smoke:
        rows = rows[::len(rows) // 64][:64]
    print(f"training pairs: {len(rows)}")

    def dev_r5(model):
        P = encode(model, [PP + t for t in texts])
        return metrics(search_all(P, encode(model, [QP + q for q in q_text["dev"]]), 10), dev, langs)["R@5"].mean()

    def dense(model):
        P = encode(model, [PP + t for t in texts])
        return {s: search_all(P, encode(model, [QP + q for q in v])) for s, v in q_text.items()}

    runs = {"dev": {}, "test": {}}

    def add(name, r):
        for s in r:
            runs[s][name] = r[s]

    base = "dense_e5-small_base"
    add(base, dense(SentenceTransformer(SMALL, device=device)))
    train_info = {}
    for run, hard in (("A", False), ("B", True)):
        print(f"--- run {run}: {'in-batch + hard negative' if hard else 'in-batch negatives only'}")
        save = models_dir / run
        curve, eval_s, total = train_run(rows, hard, smoke, dev_r5, save, device)
        train_info[run] = (curve, total - eval_s, eval_s)
        m = SentenceTransformer(str(save), device=device)
        m.max_seq_length = MAX_SEQ_LENGTH
        add(f"ft_{run}", dense(m))
        del m
    best_run = max(train_info, key=lambda r: max(v for _, v in train_info[r][0]))
    best = f"ft_{best_run}"

    if not smoke:  # bge-m3 from Stage 2's cached embeddings; no model download
        slug = BGE.replace("/", "__")
        assert json.loads((EMB_DIR / f"{slug}.ids.json").read_text()) == ids
        qkey = json.loads((EMB_DIR / f"{slug}.q_test.ids.json").read_text(encoding="utf-8"))
        assert qkey == q_text["test"], "bge-m3 q_test cache does not match test_gold"
        runs["test"]["dense_bge-m3"] = search_all(np.load(EMB_DIR / f"{slug}.npy"),
                                                  np.load(EMB_DIR / f"{slug}.q_test.npy"))

    row = {c: i for i, c in enumerate(ids)}
    s2 = {}
    for r in read(RESULTS / "stage2_rankings.jsonl"):
        if r["config"] == "hybrid_tuned":
            s2[r["qid"]] = [(row[c], 0.0) for c in r["chunk_ids"] if c in row]
    s2_name = "stage2_hybrid_tuned"
    runs["test"][s2_name] = [s2[q["qid"]] for q in test]

    bm = BM25(texts, BM25_VARIANT)
    bm_runs = {s: [bm.search(q, POOL) for q in v] for s, v in q_text.items()}
    curve_w = {w: metrics([fuse(b, d, w) for b, d in zip(bm_runs["dev"], runs["dev"][best])], dev, langs)
               for w in WEIGHTS}
    w_best = max(WEIGHTS, key=lambda w: curve_w[w]["MRR@10"].mean())
    hyb = f"hybrid_{best}"
    runs["test"][hyb] = [fuse(b, d, w_best) for b, d in zip(bm_runs["test"], runs["test"][best])]

    rr = None
    if not smoke:
        rr = f"rerank_bge_full_{hyb}"
        ce = CrossEncoder(RERANKERS["bge"], max_length=MAX_SEQ_LENGTH, device=device)
        module = ce if isinstance(ce, torch.nn.Module) else ce.model
        module.half()
        ranked = []
        for q, hits in zip(test, runs["test"][hyb]):
            cands = [i for i, _ in hits]
            s = np.asarray(ce.predict([(q["question"], texts[i]) for i in cands], batch_size=POOL,
                                      show_progress_bar=False), dtype=float)
            ranked.append([(cands[j], s[j]) for j in np.argsort(-s, kind="stable")])
        runs["test"][rr] = ranked
        del ce, module

    is_bn = np.array([q["language"] == "bn" for q in test])
    M = {n: metrics(r, test, langs) for n, r in runs["test"].items()}
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "stage4_rankings.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for name, r in runs["test"].items():
            for hits, q in zip(r, test):
                f.write(json.dumps({"qid": q["qid"], "config": name, "chunk_ids": [ids[i] for i, _ in hits[:10]]}) + "\n")

    pairs = [(best, base), (best, "dense_bge-m3"), (hyb, s2_name)] + ([(rr, hyb)] if rr else [])
    comps = []
    for x, y in pairs:
        if y in M:
            for k in ("R@5", "MRR@10"):
                dm, lo, hi, p = paired(M[x][k], M[y][k])
                comps.append([x, y, k, f"{dm:+.3f}", f"[{lo:+.3f}, {hi:+.3f}]", fmt_p(p)])
    gaps = [[n, f3(M[n]["R@5"][is_bn].mean()), f3(M[n]["R@5"][~is_bn].mean()),
             *(f"{x:+.3f} [{lo:+.3f}, {hi:+.3f}]" for x, lo, hi in (gap(M[n][k], is_bn) for k in ("R@5", "relaxed R@5")))]
            for n in (base, best)]

    eff = {lang: paired(M[best]["R@5"][mask], M[base]["R@5"][mask]) for lang, mask in (("bn", is_bn), ("en", ~is_bn))}
    word = lambda lo, hi: "improved" if lo > 0 else "hurt" if hi < 0 else "did not reliably change"
    para = (f"The better fine-tuned run on dev is `{best}` (run {best_run}). Against base e5-small on test_gold it "
            + "; ".join(f"{word(lo, hi)} {lang} R@5 ({d:+.3f} [{lo:+.3f}, {hi:+.3f}], p {fmt_p(p)})"
                        for lang, (d, lo, hi, p) in eff.items()) + ".")
    if "dense_bge-m3" in M:
        d, lo, hi, p = paired(M[best]["R@5"], M["dense_bge-m3"]["R@5"])
        para += (f" Relative to bge-m3 it is {d:+.3f} [{lo:+.3f}, {hi:+.3f}] R@5 "
                 f"({'better' if lo > 0 else 'worse' if hi < 0 else 'no reliable difference'}).")
    d, lo, hi, p = paired(M[hyb]["R@5"], M[s2_name]["R@5"])
    para += (f" Swapping it into the hybrid changes R@5 by {d:+.3f} [{lo:+.3f}, {hi:+.3f}] versus the Stage 2 "
             f"tuned hybrid ({'better' if lo > 0 else 'worse' if hi < 0 else 'no reliable difference'}).")

    hardware = f"GPU {gpu}" if gpu else "CPU (smoke)"
    md = ["# Stage 4: fine-tuning multilingual-e5-small\n",
          f"Base `{SMALL}`, \"query: \"/\"passage: \" prefixes, max_seq_length {MAX_SEQ_LENGTH}. "
          f"{len(rows)} train pairs (train questions whose gold chunk is not a dev/test gold chunk, has no text "
          "identical to one and contains no dev/test evidence; only questions with a mined hard negative, so A and B "
          "see the same questions). 1 epoch, lr 2e-5, warmup 10%, fp16, seed 42, CachedMultipleNegativesRankingLoss "
          f"(batch {16 if smoke else 128}, mini-batch {8 if smoke else 32}), NO_DUPLICATES batch sampler.\n",
          "- **A**: in-batch negatives only.\n- **B**: in-batch negatives plus one BM25 (norm+nctb) hard negative "
          "that is not the gold text and does not contain the question's evidence.\n",
          f"The checkpoint with the best dev R@5 (whole corpus, {len(dev)} questions, both languages) is kept, "
          f"including step 0 (the base model). Test: test_gold, {len(test)} questions ({is_bn.sum()} bn, "
          f"{(~is_bn).sum()} en), whole corpus ({len(texts)} chunks), metrics and bootstrap CIs exactly as Stage 2. "
          f"Hardware: {hardware}.\n",
          "## Main table (test_gold)\n",
          md_table(["config", *CI_METRICS, "relaxed R@5", "xlang@5"],
                   [[n, *(with_ci(m[k]) for k in CI_METRICS), f3(m["relaxed R@5"].mean()), f3(m["xlang@5"].mean())]
                    for n, m in M.items()]),
          f"`{hyb}`: BM25 {BM25_VARIANT} + `{best}`, RRF k=60, pool {POOL}, dense weight w = {w_best} (re-tuned on dev "
          f"MRR@10). `stage2_hybrid_tuned` is Stage 2's BM25 + bge-m3 hybrid (w = 0.5), read from "
          "stage2_rankings.jsonl." + (f" `{rr}`: bge-reranker-v2-m3 (fp16) on the full passages of the hybrid's top "
                                      f"{POOL}." if rr else "") + "\n",
          "## Per language (test_gold)\n",
          md_table(["config", "lang", "n", "R@1", "R@5", "R@10", "MRR@10", "relaxed R@5", "xlang@5"],
                   [[n, lang, int(mask.sum()), f3(m["R@1"][mask].mean()), with_ci(m["R@5"][mask]),
                     *(f3(m[k][mask].mean()) for k in ("R@10", "MRR@10", "relaxed R@5", "xlang@5"))]
                    for n, m in M.items() for lang, mask in (("bn", is_bn), ("en", ~is_bn))]),
          "## Dev curves (R@5)\n",
          md_table(["run", "step", "dev R@5"],
                   [[r, s, f3(v) + (" (kept)" if (s, v) == max(c, key=lambda x: (x[1], -x[0])) else "")]
                    for r, (c, _, _) in train_info.items() for s, v in c]),
          "Hybrid weight (dev):\n",
          md_table(["w", "dev R@5", "dev MRR@10"],
                   [[f"{w}{' (chosen)' if w == w_best else ''}", f3(c["R@5"].mean()), f3(c["MRR@10"].mean())]
                    for w, c in curve_w.items()]),
          "## Training time\n",
          f"{hardware}{', one GPU' if gpu else ''}.\n",
          md_table(["run", "train min (excl. dev evals)", "dev-eval min"],
                   [[r, f"{t / 60:.1f}", f"{e / 60:.1f}"] for r, (_, t, e) in train_info.items()]),
          "## Paired comparisons (test_gold)\n",
          "Δ = A − B on the same questions; 95% CI and two-sided p from a paired bootstrap.\n",
          md_table(["A", "B", "metric", "Δ", "95% CI", "p"], comps),
          "## Bangla gap\n",
          "Gap = bn − en, unpaired bootstrap 95% CI.\n",
          md_table(["config", "bn R@5", "en R@5", "gap R@5", "gap relaxed R@5"], gaps),
          "## Did fine-tuning help, and for which language?\n",
          para + "\n"]
    (out / "stage4_finetune.md").write_text("\n".join(md), encoding="utf-8", newline="\n")
    for n, m in M.items():
        print(f"{n:40s} R@1 {f3(m['R@1'].mean())} R@5 {f3(m['R@5'].mean())} MRR@10 {f3(m['MRR@10'].mean())}")


if __name__ == "__main__":
    main()
