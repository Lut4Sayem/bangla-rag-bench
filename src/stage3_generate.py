"""Stage 3 generation with vLLM on 2x T4 -> results/stage3_generations.jsonl.

python -m src.stage3_generate           # on Kaggle
python -m src.stage3_generate --check   # no GPU, no model: prompt building and resume on 5 rows
python -m src.stage3_generate --rerun-capped   # redo outputs that hit 128 tokens, up to 384 -> stage3_generations_long.jsonl

Every output line is also the cache: it is keyed by (model, prompt version, full prompt text),
so a re-run skips everything already generated.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path
from time import perf_counter

# set before vLLM is imported
os.environ["VLLM_ATTENTION_BACKEND"] = "TRITON_ATTN"
os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"

from src.utils import DATA, RESULTS, SEED

INPUTS = DATA / "stage3_inputs.jsonl"
OUTPUT = RESULTS / "stage3_generations.jsonl"
MODELS = {"qwen3-8b": "Qwen/Qwen3-8B",
          "banglallama-3.1-8b": "BanglaLLM/BanglaLLama-3.1-8b-bangla-alpaca-orca-instruct-v0.0.1"}
LONG_OUTPUT = RESULTS / "stage3_generations_long.jsonl"
MAX_NEW = 128
MAX_LONG = 384  # --rerun-capped
CHUNK = 100  # rows per generate call; results are written after each
# the system line BanglaLLama was trained with (BanglaLLM/bangla-alpaca-orca)
ALPACA_SYSTEM = ("এখানে একটি নির্দেশনা দেওয়া হলো, যা একটি কাজ সম্পন্ন করার উপায় বর্ণনা করে, এবং এর সাথে একটি ইনপুট "
                 "দেওয়া হলো যা আরও প্রেক্ষাপট প্রদান করে। একটি উত্তর লিখুন যা অনুরোধটি সঠিকভাবে পূরণ করে।")


def token_ids(name, tokenizer, text):
    """(templated prompt, token ids) for one input row's text."""
    if name == "qwen3-8b":
        full = tokenizer.apply_chat_template([{"role": "user", "content": text}], tokenize=False,
                                             add_generation_prompt=True, enable_thinking=False)
        return full, tokenizer(full, add_special_tokens=False)["input_ids"]
    instruction, context = text.split("\n\n", 1)
    full = f"{ALPACA_SYSTEM} ### Instruction: {instruction} ### Input: {context} ### Response:"
    return full, tokenizer(full, add_special_tokens=True)["input_ids"]


def key(model, version, prompt):
    return hashlib.sha256(json.dumps([model, version, prompt], ensure_ascii=False).encode()).hexdigest()


def read_done(path):
    """Complete output rows. A line cut off by a crash is dropped from the file."""
    if not path.exists():
        return []
    rows, bad = [], False
    for line in path.read_text(encoding="utf-8").split("\n"):
        if line:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                bad = True
    if bad:
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                        encoding="utf-8", newline="\n")
    return rows


def run(name, rows, prompts, generate, path):
    """Write one line per input row for this model; call generate only for prompts not seen before.

    generate(list of token ids) -> list of (output, output tokens). Returns the number of calls.
    """
    done = read_done(path)
    have = {(r["id"], r["key"]) for r in done}
    cache = {r["key"]: r for r in done}
    todo = []
    for row, (full, ids) in zip(rows, prompts):
        k = key(MODELS[name], row["prompt_version"], full)
        if (row["id"], k) not in have:
            todo.append((row["id"], k, ids))
    calls = 0
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8", newline="\n") as f:
        for start in range(0, len(todo), CHUNK):
            part = todo[start:start + CHUNK]
            new = {k: ids for _, k, ids in part if k not in cache}
            if new:
                t0 = perf_counter()
                out = generate(list(new.values()))
                seconds = (perf_counter() - t0) / len(new)  # batched: the batch time shared equally
                calls += len(new)
                for (k, ids), (text, n) in zip(new.items(), out):
                    cache[k] = {"output": text, "prompt_tokens": len(ids), "output_tokens": n,
                                "seconds": round(seconds, 3)}
            for rid, k, _ in part:
                c = cache[k]
                f.write(json.dumps({"id": rid, "model": name, "key": k, "output": c["output"],
                                    "prompt_tokens": c["prompt_tokens"], "output_tokens": c["output_tokens"],
                                    "seconds": c["seconds"]}, ensure_ascii=False) + "\n")
            f.flush()
            print(f"{name}: {start + len(part)}/{len(todo)} rows", flush=True)
    return calls


def capped_ids(name):
    """Ids of this model's rows whose output hit the 128-token cap."""
    return {r["id"] for r in read_done(OUTPUT) if r["model"] == name and r["output_tokens"] >= MAX_NEW}


def load(name, limit=None, ids=None):
    from transformers import AutoTokenizer
    with open(INPUTS, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if ids is None or json.loads(line)["id"] in ids][:limit]
    tokenizer = AutoTokenizer.from_pretrained(MODELS[name])
    return rows, [token_ids(name, tokenizer, r["text"]) for r in rows]


def run_model(name, rerun=False):
    from vllm import LLM, SamplingParams
    max_new = MAX_LONG if rerun else MAX_NEW
    rows, prompts = load(name, ids=capped_ids(name) if rerun else None)
    if rerun:
        print(f"{name}: rerunning {len(rows)} capped rows", dict(Counter(r["language"] for r in rows)), flush=True)
    longest = max(len(ids) for _, ids in prompts)
    max_len = (longest + max_new + 255) // 256 * 256
    print(f"{name}: longest prompt {longest} tokens, max_model_len {max_len}", flush=True)
    llm = LLM(model=MODELS[name], dtype="float16", tensor_parallel_size=2, max_model_len=max_len,
              gpu_memory_utilization=0.85, max_num_seqs=64, seed=SEED, generation_config="vllm")
    llama = name != "qwen3-8b"
    params = SamplingParams(temperature=0, max_tokens=max_new, seed=SEED,
                            stop=["###"] if llama else None,
                            stop_token_ids=[128009] if llama else None)  # <|eot_id|>

    def generate(batch):
        out = llm.generate([{"prompt_token_ids": ids} for ids in batch], params)
        return [(o.outputs[0].text.strip(), len(o.outputs[0].token_ids)) for o in out]

    print(f"{name}: {run(name, rows, prompts, generate, LONG_OUTPUT if rerun else OUTPUT)} new calls", flush=True)


def check():
    """Prompt building and resume on 5 rows, with a fake generator."""
    calls = []

    def fake(batch):
        calls.extend(batch)
        return [("x", 1)] * len(batch)

    with tempfile.TemporaryDirectory() as tmp:
        for name in MODELS:
            rows, prompts = load(name, limit=5)
            path = Path(tmp) / f"{name}.jsonl"
            assert run(name, rows, prompts, fake, path) == 5 and len(read_done(path)) == 5
            assert run(name, rows, prompts, fake, path) == 0 and len(read_done(path)) == 5
            with open(path, "a", encoding="utf-8") as f:
                f.write('{"id": "cut')  # a crash mid-write
            assert run(name, rows, prompts, fake, path) == 0 and len(read_done(path)) == 5
            lines = read_done(path)[:3]  # a crash between rows: only the 2 missing ones are generated
            path.write_text("".join(json.dumps(r) + "\n" for r in lines), encoding="utf-8")
            assert run(name, rows, prompts, fake, path) == 2 and len(read_done(path)) == 5
            assert "<think>\n\n</think>" in prompts[0][0] if name == "qwen3-8b" else "### Input:" in prompts[0][0]
            print(f"--- {name}: {len(prompts[0][1])} tokens\n{prompts[0][0][:300]!r}\n...{prompts[0][0][-120:]!r}")
            _, every = load(name)
            print(f"{name}: longest of all {len(every)} prompts: {max(len(i) for _, i in every)} tokens")
    if OUTPUT.exists():  # selection only
        langs = {json.loads(line)["id"]: json.loads(line)["language"] for line in open(INPUTS, encoding="utf-8")}
        for name in MODELS:
            ids = capped_ids(name)
            assert ids <= langs.keys()
            print(f"rerun {name}: {len(ids)} rows", dict(Counter(langs[i] for i in ids)))
    print("check passed")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true", help="no model: prompt building and resume on 5 rows")
    ap.add_argument("--model", choices=MODELS, help="run one model in this process")
    ap.add_argument("--rerun-capped", action="store_true", help="redo rows that hit the 128 cap, up to 384 tokens")
    args = ap.parse_args()
    if args.check:
        return check()
    try:  # nvidia-smi, not torch: touching CUDA here would break vLLM's workers
        gpus = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                              capture_output=True, text=True, check=True).stdout.split("\n")
    except (OSError, subprocess.CalledProcessError):
        gpus = []
    gpus = [g for g in gpus if g]
    print(f"GPUs: {gpus}", flush=True)
    if len(gpus) < 2:
        sys.exit("Needs 2 GPUs (Kaggle: T4 x2). Not running on CPU or a single GPU.")
    if args.model:
        return run_model(args.model, args.rerun_capped)
    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    # one process per model, so GPU memory is fully released between them
    failed = [n for n in MODELS if subprocess.run([sys.executable, "-m", __spec__.name, "--model", n] + (["--rerun-capped"] if args.rerun_capped else [])).returncode]
    if failed:
        sys.exit(f"failed: {failed} (finished rows are saved; re-run to resume)")
    print(f"all done -> {LONG_OUTPUT if args.rerun_capped else OUTPUT}")


if __name__ == "__main__":
    main()
