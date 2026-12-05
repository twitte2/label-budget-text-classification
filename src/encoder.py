"""Fine-tuned transformer encoder (DeBERTa-v3-base) on GPU.

Full fine-tuning with a class-weighted cross-entropy loss (class imbalance),
fixed schedule per training size (no validation set; the test set is only
used once, after training).

Usage:  python -m src.encoder [--sizes ...] [--seeds ...]
"""
import argparse
import math
import random

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          get_linear_schedule_with_warmup)

from . import config as C
from .common import (Timer, balanced_class_weights, done_runs, get_test, get_train,
                     load_dataset, log_run)

MODEL = "microsoft/deberta-v3-base"
MAX_LEN = 256
BATCH = 16
LR = 3e-5
EPOCHS = {100: 20, 500: 10, 2000: 5, 10000: 3, 50000: 2}


def native_bf16():
    """bf16 autocast only on GPUs with native bf16 (Ampere or newer). Older cards
    such as the GTX 1080 Ti only emulate bf16 (slowly), so they train in fp32."""
    return torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8


def autocast():
    return torch.autocast("cuda", dtype=torch.bfloat16, enabled=native_bf16())


def set_seed(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def encode(tok, texts):
    return tok(list(texts), truncation=True, max_length=MAX_LEN)["input_ids"]


def collate(pad_id):
    def f(batch):
        ids = [b[0] for b in batch]
        L = max(len(x) for x in ids)
        x = torch.full((len(ids), L), pad_id, dtype=torch.long)
        m = torch.zeros((len(ids), L), dtype=torch.long)
        for i, s in enumerate(ids):
            x[i, :len(s)] = torch.tensor(s)
            m[i, :len(s)] = 1
        y = torch.tensor([b[1] for b in batch], dtype=torch.long)
        return x, m, y
    return f


@torch.no_grad()
def predict(model, ids, pad_id, dev, bs=128):
    model.eval()
    order = np.argsort([len(s) for s in ids])           # length-sorted for speed
    preds = np.empty(len(ids), dtype=np.int64)
    fn = collate(pad_id)
    for i in range(0, len(ids), bs):
        idx = order[i:i + bs]
        x, m, _ = fn([(ids[j], 0) for j in idx])
        with autocast():
            logits = model(input_ids=x.to(dev), attention_mask=m.to(dev)).logits
        preds[idx] = logits.argmax(-1).cpu().numpy()
    return preds


def run(train, test_ids, tok, n, seed, k, dev):
    set_seed(seed)
    epochs = EPOCHS.get(n, 3)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=k).to(dev)
    ids = encode(tok, train["text"])
    y = train["y"].to_numpy()
    w = torch.tensor(balanced_class_weights(y, k), dtype=torch.float32, device=dev)
    loader = DataLoader(list(zip(ids, y)), batch_size=BATCH, shuffle=True,
                        collate_fn=collate(tok.pad_token_id),
                        generator=torch.Generator().manual_seed(seed))
    steps = epochs * math.ceil(len(ids) / BATCH)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    loss_fn = torch.nn.CrossEntropyLoss(weight=w)

    torch.cuda.reset_peak_memory_stats()
    with Timer() as t_train:
        model.train()
        for ep in range(epochs):
            tot = 0.0
            for x, m, yb in loader:
                with autocast():
                    logits = model(input_ids=x.to(dev), attention_mask=m.to(dev)).logits
                loss = loss_fn(logits.float(), yb.to(dev))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
                tot += loss.item()
            print(f"  n={n} seed={seed} epoch {ep + 1}/{epochs} loss={tot / len(loader):.4f}",
                  flush=True)
        torch.cuda.synchronize()
    with Timer() as t_inf:
        pred = predict(model, test_ids, tok.pad_token_id, dev)
        torch.cuda.synchronize()
    vram = torch.cuda.max_memory_allocated() / 1e9
    cfg = {"model": MODEL, "max_len": MAX_LEN, "batch": BATCH, "lr": LR, "epochs": epochs,
           "loss": "class-weighted CE", "precision": "bf16 autocast" if native_bf16() else "fp32"}
    del model
    torch.cuda.empty_cache()
    return pred, t_train.seconds, t_inf.seconds, vram, cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", default=C.TRAIN_SIZES)
    ap.add_argument("--seeds", type=int, nargs="+", default=C.SEEDS)
    args = ap.parse_args()
    assert torch.cuda.is_available(), "This stage needs a GPU"
    dev = torch.device("cuda")
    print("GPU:", torch.cuda.get_device_name(0), flush=True)

    df, labels = load_dataset()
    test = get_test(df)
    tok = AutoTokenizer.from_pretrained(MODEL)
    test_ids = encode(tok, test["text"])
    done = done_runs("deberta")
    for n in args.sizes:
        for seed in args.seeds:
            rid = f"deberta__default__n{n}__s{seed}"
            if rid in done:
                print(f"skip {rid}")
                continue
            pred, tt, ti, vram, cfg = run(get_train(df, n, seed), test_ids, tok, n, seed,
                                          len(labels), dev)
            log_run("deberta", "default", n, seed, test["y"].to_numpy(), pred, labels,
                    train_seconds=tt, infer_seconds=ti, peak_vram_gb=vram, config=cfg)


if __name__ == "__main__":
    main()
