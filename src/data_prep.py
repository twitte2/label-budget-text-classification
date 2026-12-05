"""Build the frozen dataset.

1. Read the CFPB complaint data. CFPB removed the narratives from the live
   download in September 2026, so the narratives archive files (FOIA reading
   room) are passed with --csv.
2. Keep 2023-2024 complaints that have a consumer narrative.
3. Clean up Product names that were renamed over time, keep the 9 largest.
4. Remove exact duplicates (after normalising XXXX redactions), then
   near-duplicates (MinHash LSH) so templated filings cannot leak train<->test.
5. Stratified sample of 70k -> frozen 20k test set + 50k training pool.
6. Nested, stratified training sets of 100/500/2k/10k/50k for each of 3 seeds.

Usage:  python -m src.data_prep
"""
import argparse
import hashlib
import json
import re
import urllib.request
import zlib
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from . import config as C
from .common import save_df

COLS = {"Date received": "date", "Product": "product_raw", "Issue": "issue",
        "Consumer complaint narrative": "text", "Complaint ID": "id"}


# ------------------------------------------------------------------ download
def download(url, dest):
    done = dest.with_suffix(dest.suffix + ".done")
    if dest.exists() and done.exists():
        print(f"Using cached {dest}")
        return
    print(f"Downloading {url} -> {dest}")
    with urllib.request.urlopen(url) as r, open(dest, "wb") as f:
        total, got = int(r.headers.get("Content-Length", 0)), 0
        while chunk := r.read(1 << 22):
            f.write(chunk)
            got += len(chunk)
            if total:
                print(f"  {got / 1e9:.2f} / {total / 1e9:.2f} GB", end="\r", flush=True)
    done.touch()
    print("\nDownload complete")


def norm_hash(text):
    return hashlib.md5(normalize(text).encode()).digest()


def load_filtered(paths):
    """Stream the CSV(s) in chunks, keep only 2023-2024 rows with a narrative, and
    drop exact duplicates (after normalize) on the fly, keeping the first occurrence.
    Same result as concatenating everything and then de-duplicating, with far less
    memory. Returns (df, rows before de-duplication, raw Product counts before it)."""
    keep, seen, pool, raw_counts = [], set(), 0, Counter()
    for path in paths:
        print(f"  reading {path}", flush=True)
        for i, chunk in enumerate(pd.read_csv(path, usecols=list(COLS), dtype=str,
                                              chunksize=250_000)):
            chunk = chunk.rename(columns=COLS)
            chunk = chunk[chunk["text"].notna() & (chunk["text"].str.strip() != "")]
            d = pd.to_datetime(chunk["date"], errors="coerce", format="mixed")
            chunk = chunk[(d >= C.DATE_START) & (d <= C.DATE_END)]
            pool += len(chunk)
            raw_counts.update(chunk["product_raw"].dropna())
            h = chunk["text"].map(norm_hash)
            new = ~h.duplicated() & ~h.isin(seen)
            seen.update(h[new])
            chunk = chunk[new]
            keep.append(chunk)
            print(f"  chunk {i}: kept {len(chunk):,}", flush=True)
    return pd.concat(keep, ignore_index=True), pool, raw_counts


# ------------------------------------------------------------------ labels
def canonical_product(p):
    """Merge Product names that CFPB renamed/split over time into one label."""
    s = str(p).lower()
    if s.startswith("credit reporting"):
        return "Credit reporting"
    if s.startswith("debt collection"):
        return "Debt collection"
    if s.startswith("checking or savings") or s.startswith("bank account"):
        return "Checking or savings account"
    if s.startswith("credit card"):            # incl. "Credit card or prepaid card"
        return "Credit card"
    if s.startswith("prepaid card"):
        return "Prepaid card"
    if s.startswith("money transfer"):
        return "Money transfer or virtual currency"
    if s.startswith("mortgage"):
        return "Mortgage"
    if s.startswith("student loan"):
        return "Student loan"
    if s.startswith("vehicle loan"):
        return "Vehicle loan or lease"
    if s.startswith("payday loan") or s.startswith("consumer loan"):
        return "Payday or personal loan"
    if s.startswith("debt or credit management"):
        return "Debt or credit management"
    return str(p)


# ------------------------------------------------------------------ dedup
_X = re.compile(r"x{2,}")
_NONWORD = re.compile(r"[^a-z0-9 ]+")
_WS = re.compile(r"\s+")


def normalize(text):
    s = text.lower()
    s = _X.sub(" ", s)                 # XXXX / XX/XX/XXXX redactions
    s = _NONWORD.sub(" ", s)
    s = re.sub(r"\d+", " ", s)
    return _WS.sub(" ", s).strip()


def minhash_signatures(norm_texts, num_perm=128, k=5, seed=1):
    rng = np.random.default_rng(seed)
    p = np.uint64(4294967311)                    # prime > 2^32
    a = rng.integers(1, 2**31, num_perm, dtype=np.uint64)
    b = rng.integers(0, 2**32, num_perm, dtype=np.uint64)
    sigs = np.empty((len(norm_texts), num_perm), dtype=np.uint64)
    for i, t in enumerate(norm_texts):
        toks = t.split()
        grams = {" ".join(toks[j:j + k]) for j in range(max(1, len(toks) - k + 1))}
        h = np.fromiter((zlib.crc32(g.encode()) for g in grams), dtype=np.uint64)
        sigs[i] = ((h[:, None] * a[None, :] + b) % p).min(axis=0)
        if i % 20000 == 0:
            print(f"  minhash {i:,}/{len(norm_texts):,}", flush=True)
    return sigs


def near_dup_mask(norm_texts, threshold, bands=16):
    """Return boolean mask of rows to KEEP (one representative per near-dup group)."""
    sigs = minhash_signatures(norm_texts)
    n, perm = sigs.shape
    rows = perm // bands
    parent = np.arange(n)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for bnd in range(bands):
        buckets = {}
        block = sigs[:, bnd * rows:(bnd + 1) * rows]
        for i in range(n):
            buckets.setdefault(block[i].tobytes(), []).append(i)
        for members in buckets.values():
            if len(members) < 2:
                continue
            rep = members[0]
            for m in members[1:]:
                if (sigs[rep] == sigs[m]).mean() >= threshold:
                    ra, rb = find(rep), find(m)
                    if ra != rb:
                        parent[max(ra, rb)] = min(ra, rb)
    roots = np.array([find(i) for i in range(n)])
    return roots == np.arange(n)


# ------------------------------------------------------------------ nested sets
def nested_membership(train_y, sizes, seed, floor):
    """Nested stratified subsets: set(n_small) is a subset of set(n_large).
    Proportional per-class quotas, with a small per-class floor so that the
    smallest sets still contain every class (class-imbalance handling)."""
    rng = np.random.default_rng(seed)
    classes = np.unique(train_y)
    order = {c: rng.permutation(np.flatnonzero(train_y == c)) for c in classes}
    counts = {c: len(order[c]) for c in classes}
    total = len(train_y)
    prev = {c: 0 for c in classes}
    out = {}
    for n in sorted(sizes):
        if n >= total:
            q = dict(counts)
        else:
            q = {c: max(min(floor, counts[c]), int(round(n * counts[c] / total)), prev[c])
                 for c in classes}
            diff = n - sum(q.values())
            big = sorted(classes, key=lambda c: -counts[c])
            i = 0
            while diff != 0:
                c = big[i % len(big)]
                if diff > 0 and q[c] < counts[c]:
                    q[c] += 1
                    diff -= 1
                elif diff < 0 and q[c] > max(prev[c], floor):
                    q[c] -= 1
                    diff += 1
                i += 1
        mask = np.zeros(total, dtype=bool)
        for c in classes:
            mask[order[c][:q[c]]] = True
        out[n] = mask
        prev = q
    return out


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", nargs="+",
                    help="local CSV/zip file(s) to read, in order, instead of downloading")
    ap.add_argument("--total", type=int, default=C.TOTAL_SAMPLE)
    ap.add_argument("--test-size", type=int, default=C.TEST_SIZE)
    ap.add_argument("--candidates", type=int, default=C.CANDIDATE_SIZE)
    ap.add_argument("--sizes", type=int, nargs="+", default=C.TRAIN_SIZES)
    args = ap.parse_args()
    C.ensure_dirs()
    stats = {}

    srcs = args.csv
    if not srcs:
        srcs = [C.RAW_DIR / "complaints.csv.zip"]
        download(C.CFPB_URL, srcs[0])

    print("Filtering to 2023-2024 complaints with narratives, removing exact duplicates...")
    df, pool, raw_counts = load_filtered(srcs)
    stats["pool_2023_2024_with_narrative"] = pool

    raw_map = pd.DataFrame(sorted((p, canonical_product(p), n) for p, n in raw_counts.items()),
                           columns=["product_raw", "label", "n"])
    print("\nRaw Product -> canonical label:\n", raw_map.to_string(index=False))
    stats["product_mapping"] = raw_map.to_dict(orient="records")

    df["label"] = df["product_raw"].map(canonical_product)
    stats["exact_duplicates_removed"] = pool - len(df)
    print(f"  removed {pool - len(df):,} exact duplicates; {len(df):,} remain")

    counts = df["label"].value_counts()
    top = list(counts.index[:C.N_CLASSES])
    stats["label_counts_after_exact_dedup"] = counts.to_dict()
    stats["dropped_labels"] = {k: int(v) for k, v in counts.items() if k not in top}
    df = df[df["label"].isin(top)].reset_index(drop=True)
    print(f"  kept top {C.N_CLASSES} labels: {top}")

    if len(df) > args.candidates:
        df, _ = train_test_split(df, train_size=args.candidates, stratify=df["label"],
                                 random_state=C.DATA_SEED)
        df = df.reset_index(drop=True)
    stats["candidates"] = len(df)

    print(f"\nNear-duplicate removal on {len(df):,} candidates (MinHash LSH)...")
    keep = near_dup_mask(df["text"].map(normalize).tolist(), C.NEAR_DUP_THRESHOLD)
    stats["near_duplicates_removed"] = int((~keep).sum())
    df = df[keep].reset_index(drop=True)
    print(f"  removed {stats['near_duplicates_removed']:,}; {len(df):,} remain")

    if len(df) < args.total:
        raise SystemExit(f"Only {len(df)} rows after dedup; need {args.total}")
    if len(df) > args.total:
        df, _ = train_test_split(df, train_size=args.total, stratify=df["label"],
                                 random_state=C.DATA_SEED)
    df = df.reset_index(drop=True)

    labels = sorted(df["label"].unique(), key=lambda l: -int((df["label"] == l).sum()))
    df["y"] = df["label"].map({l: i for i, l in enumerate(labels)}).astype(int)

    train_idx, test_idx = train_test_split(np.arange(len(df)), test_size=args.test_size,
                                           stratify=df["y"], random_state=C.DATA_SEED)
    df["split"] = "train"
    df.loc[test_idx, "split"] = "test"
    df = pd.concat([df.loc[np.sort(test_idx)], df.loc[np.sort(train_idx)]],
                   ignore_index=True)

    tr = df["split"] == "train"
    train_y = df.loc[tr, "y"].to_numpy()
    sizes = sorted(args.sizes)
    if sizes[-1] != tr.sum():
        print(f"  note: training pool has {tr.sum()} rows; largest size is {sizes[-1]}")
    stats["nested_class_counts"] = {}
    for seed in C.SEEDS:
        members = nested_membership(train_y, sizes, seed, C.MIN_PER_CLASS)
        for n in sizes:
            col = f"in_s{seed}_n{n}"
            df[col] = False
            df.loc[tr, col] = members[n]
            if seed == 0:
                cc = Counter(df.loc[df[col], "label"])
                stats["nested_class_counts"][n] = dict(cc)
        # check nesting
        for a, b in zip(sizes, sizes[1:]):
            assert not (df[f"in_s{seed}_n{a}"] & ~df[f"in_s{seed}_n{b}"]).any()

    df = df[["id", "date", "text", "label", "y", "issue", "split"]
            + [c for c in df.columns if c.startswith("in_s")]]
    save_df(df, C.DATASET_FILE)
    with open(C.PROC_DIR / "labels.json", "w") as f:
        json.dump(labels, f, indent=2)
    stats["final_total"] = len(df)
    stats["test_counts"] = df.loc[df.split == "test", "label"].value_counts().to_dict()
    stats["train_pool_counts"] = df.loc[df.split == "train", "label"].value_counts().to_dict()
    with open(C.PROC_DIR / "stats.json", "w") as f:
        json.dump(stats, f, indent=2, default=str)

    print("\nLabels:", labels)
    print("Test counts:\n", df.loc[df.split == "test", "label"].value_counts().to_string())
    print("Smallest set (seed 0, n=%d):" % sizes[0], stats["nested_class_counts"][sizes[0]])
    print(f"\nSaved {C.DATASET_FILE} and stats.json")


if __name__ == "__main__":
    main()
