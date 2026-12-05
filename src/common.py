"""Shared helpers: loading the frozen splits, scoring, and logging every run."""
import json
import os
import platform
import socket
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support

from . import config as C


# ---------------------------------------------------------------- data I/O
def save_df(df, path):
    path = str(path)
    if path.endswith(".parquet"):
        df.to_parquet(path, index=False)
    else:
        df.to_pickle(path)


def read_df(path):
    path = str(path)
    return pd.read_parquet(path) if path.endswith(".parquet") else pd.read_pickle(path)


def load_dataset():
    """Return (df, labels). df has columns id, text, label (str), y (int), split,
    and boolean membership columns in_s{seed}_n{size} for the training rows."""
    df = read_df(C.DATASET_FILE)
    with open(C.PROC_DIR / "labels.json") as f:
        labels = json.load(f)
    return df, labels


def get_test(df):
    return df[df["split"] == "test"].reset_index(drop=True)


def llm_test_index(test):
    """Positions (into get_test's order) of the fixed, stratified LLM test slice."""
    from sklearn.model_selection import train_test_split
    if len(test) <= C.LLM_TEST_SIZE:
        return np.arange(len(test))
    idx, _ = train_test_split(np.arange(len(test)), train_size=C.LLM_TEST_SIZE,
                              stratify=test["y"], random_state=C.DATA_SEED)
    return np.sort(idx)


def get_llm_test(df):
    test = get_test(df)
    return test.iloc[llm_test_index(test)].reset_index(drop=True)


def native_bf16():
    """True on GPUs with native bf16 (Ampere or newer). Older cards such as the
    GTX 1080 Ti only emulate bf16, slowly, so the GPU arms compute in fp32 there."""
    import torch
    return torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8


def get_train(df, n, seed):
    col = f"in_s{seed}_n{n}"
    out = df[(df["split"] == "train") & df[col]].reset_index(drop=True)
    assert len(out) == n, f"{col}: expected {n} rows, got {len(out)}"
    return out


# ---------------------------------------------------------------- metrics
def score(y_true, y_pred, labels):
    k = len(labels)
    p, r, f, s = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(k)), zero_division=0)
    return {
        "macro_f1": float(f1_score(y_true, y_pred, labels=list(range(k)),
                                   average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "per_class": {labels[i]: {"precision": float(p[i]), "recall": float(r[i]),
                                  "f1": float(f[i]), "support": int(s[i])}
                      for i in range(k)},
    }


# ---------------------------------------------------------------- run log
def run_id(arm, tag, n, seed):
    return f"{arm}__{tag}__n{n}__s{seed}"


def _log_path(arm):
    return C.RESULTS_DIR / f"runs_{arm}.jsonl"


def done_runs(arm):
    p = _log_path(arm)
    if not p.exists():
        return set()
    with open(p) as f:
        return {json.loads(line)["run_id"] for line in f if line.strip()}


def env_info():
    info = {
        "host": socket.gethostname(),
        "node": os.environ.get("NODE_NAME", ""),       # set by the k8s downward API
        "pod": os.environ.get("POD_NAME", ""),
        "python": platform.python_version(),
        "gpu": "",
    }
    try:
        import torch
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
    except ImportError:
        pass
    return info


def log_run(arm, tag, n, seed, y_true, y_pred, labels, *, train_seconds,
            infer_seconds, peak_vram_gb, config=None, extra=None):
    """Score a run, save its test predictions, and append one JSON line."""
    C.ensure_dirs()
    rid = run_id(arm, tag, n, seed)
    np.save(C.PRED_DIR / f"{rid}.npy", np.asarray(y_pred, dtype=np.int16))
    rec = {
        "run_id": rid, "arm": arm, "tag": tag, "n_train": int(n), "seed": int(seed),
        **score(y_true, y_pred, labels),
        "train_seconds": float(train_seconds),
        "infer_seconds": float(infer_seconds),
        "throughput_per_s": float(len(y_true) / infer_seconds) if infer_seconds > 0 else None,
        "peak_vram_gb": float(peak_vram_gb),
        "n_test": int(len(y_true)),
        "config": config or {},
        "timestamp": datetime.now(timezone.utc).isoformat(),
        **env_info(),
        **(extra or {}),
    }
    with open(_log_path(arm), "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(f"[{rid}] macro-F1={rec['macro_f1']:.4f} acc={rec['accuracy']:.4f} "
          f"train={train_seconds:.1f}s infer={infer_seconds:.1f}s "
          f"vram={peak_vram_gb:.2f}GB", flush=True)
    return rec


class Timer:
    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *a):
        self.seconds = time.perf_counter() - self.t0


def balanced_class_weights(y, k):
    """sklearn-style 'balanced' weights: n / (k * count_c). Classes absent from y get 1."""
    counts = np.bincount(y, minlength=k).astype(float)
    w = np.ones(k)
    nz = counts > 0
    w[nz] = len(y) / (k * counts[nz])
    return w
