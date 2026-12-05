"""Zero-shot and few-shot prompting of Qwen2.5-3B-Instruct (GPU, inference only).

  zeroshot : no labeled data (flat reference line), run once (greedy decoding)
  fewshot  : one example per class (9 examples) drawn from each seed's n=100
             training set, run for all 3 seeds

The proposal named a 7-8B model served with vLLM. The course GPU (GTX 1080 Ti,
11 GB) cannot hold a 7B model and vLLM does not support it, so the 3B model of
the same family is loaded in 4-bit NF4 with Hugging Face transformers. Outputs
are constrained to the valid category names with the same label trie the QLoRA
arm uses, and predictions are made on the fixed 2,000-complaint LLM test slice.

Usage:  python -m src.prompting [--modes zeroshot fewshot]
"""
import argparse

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from . import config as C
from .common import (Timer, done_runs, get_llm_test, get_train, load_dataset, log_run,
                     native_bf16)
from .prompts import label_token_ids, prompt_text, truncate
from .qlora import evaluate

MODEL = "Qwen/Qwen2.5-3B-Instruct"
MAX_TEXT_TOKENS = 512      # target complaint
MAX_EXAMPLE_TOKENS = 150   # each few-shot example


def load_model(name):
    dtype = torch.bfloat16 if native_bf16() else torch.float32
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype)
    model = AutoModelForCausalLM.from_pretrained(
        name, quantization_config=bnb, torch_dtype=dtype, device_map={"": 0},
        attn_implementation="sdpa")
    model.generation_config.temperature = None      # greedy decoding; silence sampling warnings
    model.generation_config.top_p = None
    model.generation_config.top_k = None
    return model, str(dtype).replace("torch.", "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", nargs="+", default=["zeroshot", "fewshot"])
    ap.add_argument("--seeds", type=int, nargs="+", default=C.SEEDS)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--eval-batch", type=int, default=8)
    args = ap.parse_args()
    assert torch.cuda.is_available(), "This stage needs a GPU"
    print("GPU:", torch.cuda.get_device_name(0), flush=True)

    df, labels = load_dataset()
    test = get_llm_test(df)
    y_true = test["y"].to_numpy()

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    seqs = label_token_ids(tok, labels)
    texts = [truncate(tok, t, MAX_TEXT_TOKENS) for t in test["text"]]

    jobs = []
    if "zeroshot" in args.modes:
        jobs.append(("zeroshot", 0, 0, []))
    if "fewshot" in args.modes:
        for seed in args.seeds:
            pool = get_train(df, min(C.TRAIN_SIZES), seed)
            ex = (pool.sample(frac=1.0, random_state=seed)
                  .groupby("y", sort=True).head(1).sample(frac=1.0, random_state=seed))
            examples = [(truncate(tok, r.text, MAX_EXAMPLE_TOKENS), r.label)
                        for r in ex.itertuples()]
            jobs.append(("fewshot", len(examples), seed, examples))

    model = dtype = None
    for arm, n, seed, examples in jobs:
        rid = f"{arm}__default__n{n}__s{seed}"
        if rid in done_runs(arm):
            print(f"skip {rid}")
            continue
        if model is None:
            model, dtype = load_model(args.model)
        print(f"\n=== {rid} ===", flush=True)
        prompts = [tok(prompt_text(tok, labels, t, examples), add_special_tokens=False)["input_ids"]
                   for t in texts]
        torch.cuda.reset_peak_memory_stats()
        with Timer() as t_inf:
            pred = evaluate(model, tok, prompts, seqs, args.eval_batch)
            torch.cuda.synchronize()
        vram = torch.cuda.max_memory_allocated() / 1e9
        cfg = {"model": args.model, "max_text_tokens": MAX_TEXT_TOKENS,
               "max_example_tokens": MAX_EXAMPLE_TOKENS, "n_examples": n,
               "constrained_decoding": "label trie", "engine": "transformers",
               "quant": "nf4", "compute_dtype": dtype}
        log_run(arm, "default", n, seed, y_true, pred, labels, train_seconds=0.0,
                infer_seconds=t_inf.seconds, peak_vram_gb=vram, config=cfg,
                extra={"unparsed": int((pred == -1).sum()), "test_set": "llm_slice"})


if __name__ == "__main__":
    main()
