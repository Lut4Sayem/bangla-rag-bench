import unicodedata

import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download

from src.utils import DATA, RESULTS, SEED, SPLITS, set_seed

REPO = "ShihabReza/nctb-qa"
# Pinned so splits are reproducible; a cached pinned file is not downloaded again.
REVISION = "fbef3ff349e17058e137cedccb79e8833e87cb6d"
COLUMNS = ["question", "answer", "evidence", "source_text", "chunk_id", "source",
           "subject", "language", "class_num", "grade_band", "page_num"]
SPLIT_FIELDS = ["qid", "question", "answer", "evidence", "chunk_id", "language", "subject", "class_num"]
CORPUS_FIELDS = ["chunk_id", "text", "language", "subject", "class_num", "source"]
DEV_SIZE = 1000


def load_raw():
    """Return {"train": df, "test": df}.

    Reads the parquet files directly: load_dataset() fails on this repo's
    malformed dataset card metadata.
    """
    out = {}
    for split in ("train", "test"):
        path = hf_hub_download(REPO, f"data/{split}-00000-of-00001.parquet",
                               repo_type="dataset", revision=REVISION)
        df = pd.read_parquet(path)
        assert set(df.columns) == set(COLUMNS), f"{split}: {list(df.columns)}"
        # qid from the HF split and row position: stable across runs
        out[split] = df.assign(qid=[f"{split}-{i:05d}" for i in range(len(df))])
    return out


def build_corpus(raw):
    a = pd.concat(raw.values(), ignore_index=True)
    assert (a.groupby("chunk_id").source_text.nunique() == 1).all(), "a chunk_id maps to >1 text"
    c = a.drop_duplicates("chunk_id").sort_values("chunk_id")
    return c.rename(columns={"source_text": "text"})[CORPUS_FIELDS].reset_index(drop=True)


def build_splits(raw):
    """Return ({test_gold, dev, train}, n_train_rows_dropped).

    Leakage unit is the chunk text, not chunk_id: a few texts carry several
    chunk_ids, and those must never land in two splits.
    """
    test, hf_train = raw["test"], raw["train"]
    leak = hf_train.source_text.isin(set(test.source_text))
    pool = hf_train[~leak]

    rng = np.random.default_rng(SEED)
    dev_texts = set()
    for lang, share in sorted(pool.language.value_counts(normalize=True).items()):
        sizes = pool[pool.language == lang].groupby("source_text").size().sort_index()
        cum = sizes.iloc[rng.permutation(len(sizes))].cumsum()
        # whole chunks until the language's share of DEV_SIZE is reached
        dev_texts |= set(cum.index[: np.searchsorted(cum.values, share * DEV_SIZE) + 1])
    in_dev = pool.source_text.isin(dev_texts)
    return {"test_gold": test, "dev": pool[in_dev], "train": pool[~in_dev]}, int(leak.sum())


def check_splits(splits, corpus):
    names = list(splits)
    for i, x in enumerate(names):
        for y in names[i + 1:]:
            for key in ("chunk_id", "source_text"):
                assert not set(splits[x][key]) & set(splits[y][key]), f"{x}/{y} share a {key}"
    all_rows = pd.concat(splits.values())
    assert all_rows.chunk_id.isin(set(corpus.chunk_id)).all(), "split chunk_id missing from corpus"
    assert all_rows.qid.is_unique, "duplicate qid"


def write_jsonl(df, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_json(path, orient="records", lines=True, force_ascii=False)


def md_table(header, rows):
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join("| " + " | ".join(map(str, r)) + " |" for r in lines) + "\n"


def length_stats(texts):
    out = []
    for n in (texts.str.len(), texts.str.split().str.len()):
        out.append(f"{n.mean():.0f} / {n.median():.0f} / {n.quantile(0.95):.0f}")
    return out


def normalize(text):
    return " ".join(unicodedata.normalize("NFC", text).casefold().split())


def write_report(splits, corpus, dropped, path):
    names = list(splits)
    a = pd.concat([df.assign(split=n) for n, df in splits.items()])
    md = ["# Data stats\n",
          f"HF train rows dropped for sharing a chunk with test_gold: **{dropped}**\n"]
    for col in ("language", "subject", "class_num"):
        t = pd.crosstab(a[col], a.split)[names]
        md += [f"## Questions by {col}\n",
               md_table([col, *names], [[i, *r] for i, r in zip(t.index, t.values.tolist())])]

    md += ["## Length (mean / median / p95)\n"]
    rows = []
    for n, df in splits.items():
        rows.append([n, "question", *length_stats(df.question)])
        rows.append([n, "chunk", *length_stats(df.drop_duplicates("chunk_id").source_text)])
    rows.append(["corpus", "chunk", *length_stats(corpus.text)])
    md += [md_table(["split", "text", "chars", "whitespace tokens"], rows)]

    md += ["## Corpus size\n",
           md_table(["language", "chunks"],
                    [*corpus.language.value_counts().sort_index().items(), ["total", len(corpus)]])]

    exact = pd.Series([r.answer in r.source_text for r in a.itertuples()], index=a.index)
    loose = pd.Series([normalize(r.answer) in normalize(r.source_text) for r in a.itertuples()], index=a.index)
    hits = a[["split", "language"]].assign(exact=exact, loose=loose)
    rows = [[s, lang, f"{g.exact.mean():.1%}", f"{g.loose.mean():.1%}"]
            for (s, lang), g in hits.groupby(["split", "language"])]
    rows += [["all", lang, f"{g.exact.mean():.1%}", f"{g.loose.mean():.1%}"]
             for lang, g in hits.groupby("language")]
    md += ["## Answer found in its source chunk\n",
           "Normalized = Unicode NFC, case-folded, whitespace collapsed.\n",
           md_table(["split", "language", "verbatim", "normalized"], rows)]

    q = a.question.map(normalize)
    rows = [[n, int(q[a.split == n].duplicated().sum())] for n in names]
    across = a.assign(q=q).groupby("q").split.nunique()
    rows.append(["question texts in more than one split", int((across > 1).sum())])
    md += ["## Duplicate question texts (normalized)\n",
           "Per split: rows repeating an earlier question in that split.\n",
           md_table(["scope", "count"], rows)]
    path.write_text("\n".join(md), encoding="utf-8", newline="\n")


def write_handcheck(test_gold, path):
    if path.exists():  # holds hand-filled verdicts; delete the file to regenerate
        print(f"{path.name} exists, left untouched")
        return
    rows = pd.concat([test_gold[test_gold.language == lang].sample(25, random_state=SEED)
                      for lang in ("bn", "en")])
    rows = rows.assign(chunk_text=rows.source_text.str[:600], verdict="", note="")
    cols = ["qid", "language", "question", "answer", "evidence", "chunk_text", "verdict", "note"]
    # utf-8-sig so Excel shows Bangla correctly
    rows[cols].to_csv(path, index=False, encoding="utf-8-sig")


def main():
    set_seed()
    raw = load_raw()
    corpus = build_corpus(raw)
    splits, dropped = build_splits(raw)
    check_splits(splits, corpus)
    write_jsonl(corpus, DATA / "corpus.jsonl")
    for name, df in splits.items():
        write_jsonl(df[SPLIT_FIELDS], SPLITS / f"{name}.jsonl")
    RESULTS.mkdir(exist_ok=True)
    write_report(splits, corpus, dropped, RESULTS / "data_stats.md")
    write_handcheck(splits["test_gold"], RESULTS / "handcheck.csv")
    print(f"corpus: {len(corpus)} chunks {corpus.language.value_counts().to_dict()}")
    print(f"dropped from HF train (chunk shared with test_gold): {dropped}")
    for name, df in splits.items():
        print(f"{name}: {len(df)} q, {df.chunk_id.nunique()} chunks {df.language.value_counts().to_dict()}")


if __name__ == "__main__":
    main()
