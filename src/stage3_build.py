"""Stage 3 inputs: one row per (question, context setting, prompt) -> data/stage3_inputs.jsonl.

python -m src.stage3_build

No model is loaded: contexts come from the rankings saved in Stages 1 and 2.
"""
import json
from collections import defaultdict

import numpy as np

from src.data import normalize
from src.utils import DATA, RESULTS, SEED, SPLITS

OUT = DATA / "stage3_inputs.jsonl"
K = 5  # NCTBench passes the top 5 of its retriever to the generator
SETTINGS = {"theirs": (RESULTS / "repro_rankings.jsonl", "rerank_hybrid"),  # their best RAG: C14
            "ours": (RESULTS / "stage2_rankings.jsonl", "rerank_bge_full")}
N_UNANS = 100

PROMPT_VERSION = "v1"
LANG = {"bn": "Bangla", "en": "English"}
REFUSAL = {"bn": "জানি না", "en": "I don't know"}
PROMPTS = {
    "plain": ("Answer the question using the context below. Answer in {lang}, briefly.\n\n"
              "Context:\n{context}\n\nQuestion: {question}\nAnswer:"),
    "grounded": ("Answer the question using only the context below. Cite the number of the chunk you used, "
                 "like [2]. If the answer is not in the context, reply exactly \"{refusal}\". "
                 "Answer in {lang}, briefly.\n\nContext:\n{context}\n\nQuestion: {question}\nAnswer:"),
}


def read(path):  # not from src.repro_nctbench: that imports torch
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def prompt_text(name, q, chunks):
    context = "\n\n".join(f"[{n}] {t}" for n, t in enumerate(chunks, 1))
    return PROMPTS[name].format(lang=LANG[q["language"]], refusal=REFUSAL[q["language"]],
                                context=context, question=q["question"])


def rankings(path, config):
    return {r["qid"]: [str(c) for c in r["chunk_ids"]] for r in read(path) if r["config"] == config}


def stratified(qs, n, seed=SEED):
    """n questions, split across languages in proportion to their share, in test order."""
    by = defaultdict(list)
    for q in qs:
        by[q["language"]].append(q)
    rng = np.random.default_rng(seed)
    take = {lang: round(n * len(v) / len(qs)) for lang, v in sorted(by.items())}
    take[max(take, key=take.get)] += n - sum(take.values())
    keep = {by[lang][i]["qid"] for lang, k in take.items() for i in rng.choice(len(by[lang]), k, replace=False)}
    return [q for q in qs if q["qid"] in keep]


def main():
    corpus = read(DATA / "corpus.jsonl")
    text = {str(c["chunk_id"]): c["text"] for c in corpus}
    norm = {cid: normalize(t) for cid, t in text.items()}
    by_text = defaultdict(set)
    for cid, t in text.items():
        by_text[t].add(cid)
    qs = read(SPLITS / "test_gold.jsonl")
    ranks = {s: rankings(*v) for s, v in SETTINGS.items()}

    def evidence_chunks(q):
        """Gold, chunks with identical text, and every chunk containing the normalized evidence."""
        ev = normalize(q["evidence"] or "")
        return by_text[text[str(q["chunk_id"])]] | ({c for c, t in norm.items() if ev in t} if ev else set())

    rows = []

    def add(q, setting, ids):
        for p in PROMPTS:
            chunks = [text[c] for c in ids]
            rows.append({"id": f"{q['qid']}|{setting}|{p}", "qid": q["qid"], "language": q["language"],
                         "setting": setting, "prompt": p, "prompt_version": PROMPT_VERSION,
                         "question": q["question"], "answer": q["answer"], "evidence": q["evidence"],
                         "chunk_ids": ids, "text": prompt_text(p, q, chunks)})

    for q in qs:
        for s in SETTINGS:
            add(q, s, ranks[s][q["qid"]][:K])
        add(q, "oracle", [str(q["chunk_id"])])

    unans = stratified(qs, N_UNANS)
    bad = {}
    for q in unans:
        bad[q["qid"]] = evidence_chunks(q)
        ids = [c for c in ranks["ours"][q["qid"]] if c not in bad[q["qid"]]][:K]
        assert len(ids) == K, q["qid"]  # only the top 10 is saved; 10 minus evidence chunks must leave 5
        add(q, "unanswerable", ids)

    # self-check
    assert len({r["id"] for r in rows}) == len(rows)
    for r in rows:
        if r["setting"] == "oracle":
            q = next(x for x in qs if x["qid"] == r["qid"])
            assert r["chunk_ids"] == [str(q["chunk_id"])] and text[str(q["chunk_id"])] in r["text"]
        if r["setting"] == "unanswerable":
            assert not set(r["chunk_ids"]) & bad[r["qid"]], r["id"]
    langs = {lang: sum(q["language"] == lang for q in unans) for lang in LANG}
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    counts = defaultdict(int)
    for r in rows:
        counts[r["setting"], r["prompt"]] += 1
    for (s, p), n in counts.items():
        print(f"{s:13s} {p:9s} {n}")
    print(f"total {len(rows)} rows; unanswerable questions by language {langs}; "
          f"longest prompt {max(len(r['text']) for r in rows)} chars -> {OUT}")


if __name__ == "__main__":
    qs = [{"qid": str(i), "language": "bn" if i < 93 else "en"} for i in range(200)]
    s = stratified(qs, 100)
    assert len(s) == 100 and sum(q["language"] == "bn" for q in s) in (46, 47) and s == stratified(qs, 100)
    assert prompt_text("grounded", {"language": "bn", "question": "Q"}, ["a", "b"]).count("জানি না") == 1
    main()
