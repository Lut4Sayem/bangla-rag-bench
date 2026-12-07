"""BM25, dense, hybrid RRF and cross-encoder reranking over the corpus.

All rankers work on corpus row indices. The BM25 tokenizer, the hybrid ID
handling and the reranking pipeline are adapted from NCTBench (MIT) so their
results can be reproduced.
"""
import json
import math
import re
import unicodedata

import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

from src.data import normalize
from src.utils import ROOT

EMB_DIR = ROOT / "cache" / "emb"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
# model -> (query_prefix, passage_prefix)
E5_PREFIXES = ("query: ", "passage: ")
DENSE_MODELS = {
    "intfloat/multilingual-e5-large": E5_PREFIXES,
    "intfloat/multilingual-e5-small": E5_PREFIXES,
    "BAAI/bge-m3": ("", ""),
    "kazalbrur/bangla-embed-e5-small": E5_PREFIXES,
}
MAX_SEQ_LENGTH = 512

# --- adapted from NCTBench (MIT): suffix stemmer and query expansion ---
# Bengali digit normalization for query expansion
_BN_DIGITS = str.maketrans('০১২৩৪৫৬৭৮৯', '0123456789')

# Bengali suffix stemming — strip common inflectional suffixes
_BN_SUFFIXES = re.compile(
    r'(টির?|টা|গুলো(র|কে|তে)?|এর|কে|তে|তেই|র|ের|য়ের|কেই|'
    r'ওয়া|আনো|ানো|িয়ে|য়ে|ছে|ছেন|গেছে|হয়েছে|করেছে|'
    r'tion|ing|ness|ment|ity|ies|ed|er|est|ly)$'
)


def _stem(token: str) -> str:
    """Strip Bengali/English inflectional suffixes for better BM25 matching."""
    if len(token) > 5:
        stemmed = _BN_SUFFIXES.sub('', token)
        return stemmed if len(stemmed) >= 3 else token
    return token


def _expand_query(query: str) -> str:
    """
    Bengali query expansion:
    - Normalize Bengali digits to ASCII
    - Strip common Bengali question words that add noise to BM25
    - Append transliterated version for English fallback
    """
    expanded = query.translate(_BN_DIGITS)
    # Remove common Bengali question-word prefixes that don't add lexical signal
    expanded = re.sub(
        r'^(কী|কি|কেন|কীভাবে|কোথায়|কখন|কে|কাকে|কার|কোন|what is|what are|'
        r'why is|how does|how is|where is|who is)\s+',
        '', expanded, flags=re.IGNORECASE
    ).strip()
    # Keep original too — return both joined
    if expanded != query:
        return query + " " + expanded
    return query


def nctb_tokens(text):
    return [_stem(t) for t in text.lower().split()]


def norm_tokens(text):
    """NFC, lowercase, Bangla digits to ASCII, punctuation (incl. danda) to space."""
    text = normalize(text).translate(_BN_DIGITS)
    # by Unicode category: regex \w would also strip Bangla vowel signs
    return "".join(" " if unicodedata.category(c)[0] == "P" else c for c in text).split()


# variant -> (passage tokenizer, query tokenizer)
BM25_VARIANTS = {
    "whitespace": (lambda t: t.lower().split(),) * 2,
    "nctb": (nctb_tokens, lambda q: nctb_tokens(_expand_query(q))),
    "norm": (norm_tokens,) * 2,
    "norm+nctb": (lambda t: [_stem(w) for w in norm_tokens(t)],) * 2,
}


def top_k(scores, k):
    """[(index, score)] best first; ties keep corpus order."""
    return [(int(i), float(scores[i])) for i in np.argsort(-scores, kind="stable")[:k]]


class BM25:
    def __init__(self, texts, variant="nctb"):
        tokens, self.query_tokens = BM25_VARIANTS[variant]
        self.bm25 = BM25Okapi([tokens(t) for t in texts])

    def search(self, query, k):
        return top_k(self.bm25.get_scores(self.query_tokens(query)), k)


class Dense:
    def __init__(self, model_name, chunk_ids, texts, batch_size=16, device=None):
        self.model = SentenceTransformer(model_name, device=device)
        self.model.max_seq_length = MAX_SEQ_LENGTH
        # renamed in sentence-transformers 6; Kaggle may have an older version
        self.dim = getattr(self.model, "get_embedding_dimension", self.model.get_sentence_embedding_dimension)()
        print(f"{model_name}: dim {self.dim}, "
              f"max_seq_length {self.model.max_seq_length}, device {self.model.device}")
        self.query_prefix, passage_prefix = DENSE_MODELS[model_name]
        self.batch_size = batch_size
        self.slug = model_name.replace("/", "__")
        emb_path, ids_path = EMB_DIR / f"{self.slug}.npy", EMB_DIR / f"{self.slug}.ids.json"
        if emb_path.exists():  # may come from Kaggle: must follow corpus.jsonl order exactly
            assert json.loads(ids_path.read_text()) == chunk_ids, f"{ids_path.name}: order differs from corpus.jsonl"
            self.emb = np.load(emb_path)
            assert self.emb.shape[0] == len(chunk_ids), f"{emb_path.name}: {self.emb.shape[0]} rows"
        else:
            self.emb = self._encode([passage_prefix + t for t in texts], progress=True)
            EMB_DIR.mkdir(parents=True, exist_ok=True)
            np.save(emb_path, self.emb)
            ids_path.write_text(json.dumps(chunk_ids))
        self._queries = {}

    def _encode(self, inputs, progress=False):
        return self.model.encode(inputs, batch_size=self.batch_size, normalize_embeddings=True,
                                 show_progress_bar=progress)

    def cache_queries(self, split, queries):
        """Load or encode a split's query embeddings; re-encode if the questions changed."""
        path = EMB_DIR / f"{self.slug}.q_{split}.npy"
        key_path = path.with_suffix(".ids.json")
        if path.exists() and key_path.exists() and json.loads(key_path.read_text(encoding="utf-8")) == queries:
            emb = np.load(path)
        else:
            emb = self._encode([self.query_prefix + q for q in queries])
            EMB_DIR.mkdir(parents=True, exist_ok=True)
            np.save(path, emb)
            key_path.write_text(json.dumps(queries), encoding="utf-8")
        self._queries.update(zip(queries, emb))

    def search(self, query, k):
        if query not in self._queries:
            self._queries[query] = self.model.encode(self.query_prefix + query, normalize_embeddings=True)
        return top_k(self.emb @ self._queries[query], k)


def rrf(bm25_hits, dense_hits, buggy_ids, k=60, w_dense=0.7, w_bm25=0.3):
    """Weighted RRF. Return [(index, score, n_lists)] best first.

    buggy_ids reproduces NCTBench: BM25 keys are str(int) and dense keys are
    "chunk_XXXXXX", so one chunk gets two entries and nothing is ever summed.
    """
    dense_key = (lambda i: f"chunk_{i:06d}") if buggy_ids else str
    fused = {}
    for hits, key, w in ((bm25_hits, str, w_bm25), (dense_hits, dense_key, w_dense)):
        for rank, (i, _) in enumerate(hits, 1):
            _, score, n = fused.get(key(i), (i, 0.0, 0))
            fused[key(i)] = (i, score + w / (k + rank), n + 1)
    return sorted(fused.values(), key=lambda x: x[1], reverse=True)


def mmr(scored, vectors, k=10, lam=0.6):
    """NCTBench's MMR over [(index, relevance)]; vectors[index] is unit length."""
    candidates, selected = list(scored), []
    while candidates and len(selected) < k:
        if selected:
            best = max(candidates, key=lambda c: lam * c[1]
                       - (1 - lam) * max(float(vectors[c[0]] @ vectors[s]) for s in selected))
        else:
            best = max(candidates, key=lambda c: c[1])
        selected.append(best[0])
        candidates.remove(best)
    return selected


class Reranker:
    """NCTBench's second stage: cross-encoder to 15, score fusion, MMR to k."""

    def __init__(self, texts, bm25, dense):
        self.texts, self.bm25, self.dense = texts, bm25, dense
        self.model = CrossEncoder(RERANK_MODEL)
        self._vectors = {}

    def search(self, query, candidates, k=10, cut=512):
        """candidates: the first stage's indices (50). cut=None keeps whole passages."""
        scores = self.model.predict([(query, self.texts[i][:cut]) for i in candidates],
                                    show_progress_bar=False)
        reranked = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)[:15]

        sparse = self.bm25.search(query, 50)
        top = max(sparse[0][1], 1e-9)
        sparse = {i: s / top for i, s in sparse}
        dense = {i: min(max(s, 0.0), 1.0) for i, s in self.dense.search(query, 50)}
        fused = [(i, 0.5 / (1 + math.exp(-float(s) / 5)) + 0.3 * dense.get(i, 0) + 0.2 * sparse.get(i, 0))
                 for i, s in reranked]
        fused.sort(key=lambda x: x[1], reverse=True)
        if len(fused) <= k:
            return [i for i, _ in fused]

        # as in NCTBench: first 256 chars, no "passage: " prefix
        new = [i for i, _ in fused if i not in self._vectors]
        if new:
            vecs = self.dense.model.encode([self.texts[i][:256] for i in new], normalize_embeddings=True)
            self._vectors.update(zip(new, vecs))
        return mmr(fused, self._vectors, k)


if __name__ == "__main__":
    assert nctb_tokens("Running teaches") == ["runn", "teaches"]
    assert _expand_query("what is energy") == "what is energy energy"
    assert norm_tokens("১৯৭১ সালে, বাংলাদেশ স্বাধীন হয়।  Yes॥") == ["1971", "সালে", "বাংলাদেশ", "স্বাধীন", "হয়", "yes"]
    assert norm_tokens("কো") == norm_tokens("কো")  # NFC joins the split vowel sign
    docs = ["বইগুলো টেবিলে আছে।", "নদী বয়ে যায়।", "আকাশ নীল।"]
    for variant in BM25_VARIANTS:
        assert BM25(docs, variant).search("আকাশ নীল", 1)[0][0] == 2, variant
    assert BM25_VARIANTS["whitespace"][0]("হয়।") == ["হয়।"]
    assert BM25_VARIANTS["norm+nctb"][0]("টেবিলগুলো।") == ["টেবিল"]
    sparse, dense = [(1, 9.0), (2, 5.0)], [(1, 0.9), (3, 0.8)]
    assert [n for *_, n in rrf(sparse, dense, buggy_ids=True)] == [1] * 4
    best = rrf(sparse, dense, buggy_ids=False)[0]
    assert best[0] == 1 and best[2] == 2
    vecs = {0: np.array([1.0, 0]), 1: np.array([1.0, 0]), 2: np.array([0, 1.0])}
    assert mmr([(0, 0.9), (1, 0.8), (2, 0.7)], vecs, k=2) == [0, 2]
    print("ok")
