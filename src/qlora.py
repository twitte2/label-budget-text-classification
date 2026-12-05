"""QLoRA fine-tuning of Qwen2.5-0.5B-Instruct (GPU).

The proposal named Qwen2.5-3B; the course GPU (GTX 1080 Ti, 11 GB, no native
bf16) cannot train it, so the 0.5B model of the same family is used. On GPUs
without native bf16 the compute dtype is fp32. For speed, training uses
micro-batches of 8 (effective batch still 16) and computes the vocabulary
projection only at label positions (same loss value as the full projection). Test predictions are made on the
fixed 2,000-complaint LLM test slice (config.LLM_TEST_SIZE).

The base model is quantized (4-bit NF4 by default) and frozen; only LoRA
adapters are trained. The model learns to emit the category name, and at test
time generation is constrained to the nine valid label strings (trie over
label tokens), so every prediction is a valid category.

Two modes:
  learning curve (default): default config at every size x seed
  --ablation              : one-factor-at-a-time sweep of LoRA rank (4/8/16/32),
                            target modules, quantization and truncation length,
                            at one training size (default 500) and seed 0

Usage:
  python -m src.qlora --sizes 100 500 2000 10000 --seeds 0 1 2
  python -m src.qlora --ablation
"""
import argparse
import gc
import math
import random

import numpy as np
import torch
from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig,
                          get_linear_schedule_with_warmup)

from . import config as C
from .common import Timer, done_runs, get_llm_test, get_train, load_dataset, log_run, native_bf16
from .prompts import build_trie, decode_label, label_token_ids, prompt_text, truncate

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
DEFAULT = {"rank": 16, "modules": "all", "quant": "nf4", "max_text_tokens": 512}
MODULES = {
    "attn": ["q_proj", "k_proj", "v_proj", "o_proj"],
    "all": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
}
EPOCHS = {100: 10, 500: 4, 2000: 2, 10000: 1, 50000: 1}
MICRO_BATCH, GRAD_ACCUM, LR = 8, 2, 2e-4      # effective batch 16
LONG_MICRO_BATCH, LONG_GRAD_ACCUM = 4, 4      # for >512-token settings (fits 11 GB)


def compute_dtype():
    return torch.bfloat16 if native_bf16() else torch.float32


def batching(cfg):
    if cfg["max_text_tokens"] > 512:
        return LONG_MICRO_BATCH, LONG_GRAD_ACCUM
    return MICRO_BATCH, GRAD_ACCUM


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def tag_for(cfg):
    diffs = [k for k in DEFAULT if cfg[k] != DEFAULT[k]]
    if not diffs:
        return "default"
    names = {"rank": "r{}", "modules": "mod-{}", "quant": "q-{}", "max_text_tokens": "trunc{}"}
    return "_".join(names[k].format(cfg[k]) for k in diffs)


def ablation_grid():
    grid = [dict(DEFAULT)]
    for r in (4, 8, 32):
        grid.append({**DEFAULT, "rank": r})
    grid.append({**DEFAULT, "modules": "attn"})
    for q in ("fp4", "int8"):
        grid.append({**DEFAULT, "quant": q})
    for t in (256, 1024):
        grid.append({**DEFAULT, "max_text_tokens": t})
    return grid


# ------------------------------------------------------------------ model
def load_model(name, cfg):
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    if cfg["quant"] == "int8":
        bnb = BitsAndBytesConfig(load_in_8bit=True)
    else:
        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type=cfg["quant"],
                                 bnb_4bit_use_double_quant=True,
                                 bnb_4bit_compute_dtype=compute_dtype())
    model = AutoModelForCausalLM.from_pretrained(
        name, quantization_config=bnb, torch_dtype=compute_dtype(), device_map={"": 0},
        attn_implementation="sdpa")
    model.generation_config.temperature = None      # greedy decoding; silence sampling warnings
    model.generation_config.top_p = None
    model.generation_config.top_k = None
    model = prepare_model_for_kbit_training(
        model, use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    lora = LoraConfig(r=cfg["rank"], lora_alpha=2 * cfg["rank"], lora_dropout=0.05,
                      target_modules=MODULES[cfg["modules"]], task_type="CAUSAL_LM")
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()
    return model


def build_train(tok, labels, seqs, train, max_text):
    data = []
    for text, y in zip(train["text"], train["y"]):
        p = tok(prompt_text(tok, labels, truncate(tok, text, max_text)),
                add_special_tokens=False)["input_ids"]
        data.append((p + seqs[y], [-100] * len(p) + seqs[y]))
    return data


def pad_right(batch, pad_id):
    L = max(len(x) for x, _ in batch)
    ids = torch.full((len(batch), L), pad_id, dtype=torch.long)
    lab = torch.full((len(batch), L), -100, dtype=torch.long)
    att = torch.zeros((len(batch), L), dtype=torch.long)
    for i, (x, y) in enumerate(batch):
        ids[i, :len(x)] = torch.tensor(x)
        lab[i, :len(y)] = torch.tensor(y)
        att[i, :len(x)] = 1
    return ids, att, lab


def label_loss(model, ids, att, lab):
    """Causal-LM loss on the label tokens only, the same value as the
    model's own loss. The vocabulary projection (151k outputs) is applied only
    at the label positions instead of at every prompt position, which saves
    most of its compute and memory."""
    base = model.get_base_model()
    h = base.model(input_ids=ids, attention_mask=att).last_hidden_state
    tgt = lab[:, 1:]
    keep = tgt != -100
    logits = base.lm_head(h[:, :-1][keep]).float()
    return torch.nn.functional.cross_entropy(logits, tgt[keep])


def train_model(model, data, n, seed, pad_id, micro_batch=MICRO_BATCH, grad_accum=GRAD_ACCUM):
    import bitsandbytes as bnb
    rng = random.Random(seed)
    epochs = EPOCHS.get(n, 1)
    steps = epochs * math.ceil(len(data) / (micro_batch * grad_accum))
    params = [p for p in model.parameters() if p.requires_grad]
    opt = bnb.optim.PagedAdamW32bit(params, lr=LR, weight_decay=0.0)
    sched = get_linear_schedule_with_warmup(opt, max(1, int(0.03 * steps)), steps)
    model.train()
    step = 0
    for ep in range(epochs):
        order = list(range(len(data)))
        rng.shuffle(order)
        micro = [order[i:i + micro_batch] for i in range(0, len(order), micro_batch)]
        run_loss = 0.0
        for j, mb in enumerate(micro):
            ids, att, lab = pad_right([data[k] for k in mb], pad_id)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=native_bf16()):
                loss = label_loss(model, ids.cuda(), att.cuda(), lab.cuda()) / grad_accum
            loss.backward()
            run_loss += loss.item()
            if (j + 1) % grad_accum == 0 or j == len(micro) - 1:
                torch.nn.utils.clip_grad_norm_(params, 0.3)
                opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
                step += 1
                if step % 25 == 0:
                    print(f"  n={n} seed={seed} step {step}/{steps} "
                          f"loss={run_loss / 25:.4f}", flush=True)
                    run_loss = 0.0
    return epochs


@torch.no_grad()
def evaluate(model, tok, test_prompts, seqs, batch_size):
    model.eval()
    model.config.use_cache = True
    try:
        model.gradient_checkpointing_disable()
    except Exception:
        pass
    eos, pad = tok.eos_token_id, tok.pad_token_id
    trie = build_trie(seqs)
    max_new = max(len(s) for s in seqs)
    order = np.argsort([len(p) for p in test_prompts])
    preds = np.full(len(test_prompts), -1, dtype=np.int64)
    for b in range(0, len(order), batch_size):
        idx = order[b:b + batch_size]
        batch = [test_prompts[i] for i in idx]
        L = max(len(x) for x in batch)
        ids = torch.full((len(batch), L), pad, dtype=torch.long)
        att = torch.zeros((len(batch), L), dtype=torch.long)
        for i, x in enumerate(batch):                    # left padding
            ids[i, L - len(x):] = torch.tensor(x)
            att[i, L - len(x):] = 1

        def allowed(_bid, seq, L=L):
            return trie.get(tuple(seq[L:].tolist()), [eos])

        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=native_bf16()):
            out = model.generate(input_ids=ids.cuda(), attention_mask=att.cuda(),
                                 max_new_tokens=max_new, do_sample=False,
                                 prefix_allowed_tokens_fn=allowed,
                                 eos_token_id=eos, pad_token_id=pad)
        for i, row in zip(idx, out[:, L:].cpu().tolist()):
            preds[i] = decode_label(row, seqs, eos)
        if (b // batch_size) % 50 == 0:
            print(f"  eval {b + len(idx):,}/{len(order):,}", flush=True)
    return preds


def run_one(model_name, cfg, df, labels, test, n, seed, eval_batch):
    tag = tag_for(cfg)
    set_seed(seed)
    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    seqs = label_token_ids(tok, labels)
    train = get_train(df, n, seed)
    data = build_train(tok, labels, seqs, train, cfg["max_text_tokens"])
    test_prompts = [tok(prompt_text(tok, labels, truncate(tok, t, cfg["max_text_tokens"])),
                        add_special_tokens=False)["input_ids"] for t in test["text"]]

    torch.cuda.reset_peak_memory_stats()
    model = load_model(model_name, cfg)
    micro_batch, grad_accum = batching(cfg)
    with Timer() as t_train:
        epochs = train_model(model, data, n, seed, tok.pad_token_id, micro_batch, grad_accum)
        torch.cuda.synchronize()
    train_peak = torch.cuda.max_memory_allocated() / 1e9
    torch.cuda.reset_peak_memory_stats()
    with Timer() as t_inf:
        pred = evaluate(model, tok, test_prompts, seqs, eval_batch)
        torch.cuda.synchronize()
    eval_peak = torch.cuda.max_memory_allocated() / 1e9
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    full_cfg = {**cfg, "model": model_name, "epochs": epochs, "micro_batch": micro_batch,
                "grad_accum": grad_accum, "lr": LR, "lora_alpha": 2 * cfg["rank"],
                "optimizer": "paged_adamw_32bit", "trainable_params": trainable,
                "compute_dtype": str(compute_dtype()).replace("torch.", "")}
    log_run("qlora", tag, n, seed, test["y"].to_numpy(), pred, labels,
            train_seconds=t_train.seconds, infer_seconds=t_inf.seconds,
            peak_vram_gb=max(train_peak, eval_peak), config=full_cfg,
            extra={"train_peak_vram_gb": train_peak, "eval_peak_vram_gb": eval_peak,
                   "unparsed": int((pred == -1).sum()), "test_set": "llm_slice"})
    del model
    gc.collect()
    torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--sizes", type=int, nargs="+", default=C.TRAIN_SIZES)
    ap.add_argument("--seeds", type=int, nargs="+", default=C.SEEDS)
    ap.add_argument("--ablation", action="store_true")
    ap.add_argument("--ablation-size", type=int, default=500)
    ap.add_argument("--eval-batch", type=int, default=16)
    args = ap.parse_args()
    assert torch.cuda.is_available(), "This stage needs a GPU"
    print("GPU:", torch.cuda.get_device_name(0), flush=True)

    df, labels = load_dataset()
    test = get_llm_test(df)
    if args.ablation:
        plan = [(cfg, args.ablation_size, 0) for cfg in ablation_grid()]
    else:
        plan = [(dict(DEFAULT), n, s) for n in args.sizes for s in args.seeds]
    for cfg, n, seed in plan:
        rid = f"qlora__{tag_for(cfg)}__n{n}__s{seed}"
        if rid in done_runs("qlora"):
            print(f"skip {rid}")
            continue
        print(f"\n=== {rid} ===", flush=True)
        if not args.ablation:
            run_one(args.model, cfg, df, labels, test, n, seed, args.eval_batch)
            continue
        try:                       # one setting failing (e.g. out of memory) skips only that setting
            run_one(args.model, cfg, df, labels, test, n, seed, args.eval_batch)
        except Exception as e:
            print(f"FAILED {rid}: {type(e).__name__}: {str(e)[:300]}", flush=True)
        gc.collect()                # after the except block, so the failed run's memory is released
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
