"""Turn the run logs into the report's figures and tables.

Outputs (results/analysis/):
  learning_curve.png       macro-F1 vs. labeled examples, one line per method,
                           flat lines for zero-shot / few-shot
  curve_table.md/.csv      mean +- std macro-F1 per method and size
  cost_table.md/.csv       training time, peak VRAM, inference throughput
  qlora_ablation.md/.csv   QLoRA settings comparison
  per_class.md             per-class precision / recall / F1 at the largest size
  confusion_matrices.png   row-normalized confusion matrices at the largest size
  mcnemar.csv / mcnemar_summary.md   pairwise significance tests (Dietterich 1998)
  errors.md                most-confused class pairs with example complaints
  curve_table_full_test.md macro-F1 on the full 20k test set (classical + DeBERTa only)

The LLM arms are scored on a fixed, stratified 2,000-complaint slice of the test
set (config.LLM_TEST_SIZE). So that every comparison uses identical complaints,
all runs are re-scored on that slice here; the full-test numbers for the arms
that have them are kept in curve_table_full_test.md.

Usage:  python -m src.analyze
"""
import glob
import itertools
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import confusion_matrix

from . import config as C
from .common import get_test, llm_test_index, load_dataset, score

NAMES = {"tfidf_lr": "TF-IDF + LR", "svd_lgbm": "SVD + LightGBM",
         "deberta": "DeBERTa-v3-base", "qlora": "QLoRA Qwen2.5-0.5B",
         "zeroshot": "Zero-shot Qwen2.5-3B", "fewshot": "Few-shot Qwen2.5-3B"}
CURVE_ARMS = ["tfidf_lr", "svd_lgbm", "deberta", "qlora"]
COLORS = {"tfidf_lr": "#4C72B0", "svd_lgbm": "#55A868", "deberta": "#C44E52",
          "qlora": "#8172B2", "zeroshot": "#555555", "fewshot": "#CCB974"}


def load_runs():
    rows = []
    for p in glob.glob(str(C.RESULTS_DIR / "runs_*.jsonl")):
        with open(p) as f:
            rows += [json.loads(l) for l in f if l.strip()]
    if not rows:
        raise SystemExit("No runs found in " + str(C.RESULTS_DIR))
    runs = pd.DataFrame(rows).drop_duplicates("run_id", keep="last")
    runs["method"] = runs["arm"].map(NAMES).fillna(runs["arm"])
    return runs


SLICE, N_FULL = None, None       # set in main(): slice positions, full test size


def preds(run_id):
    """Test predictions of a run, aligned to the shared LLM test slice."""
    p = np.load(C.PRED_DIR / f"{run_id}.npy").astype(int)
    if SLICE is not None and len(p) == N_FULL:
        p = p[SLICE]
    return p


def rescore(runs, y_slice, labels):
    """Re-score every run on the shared slice; keep full-test macro-F1 where it exists."""
    runs = runs.copy()
    runs["macro_f1_full_test"] = np.where(runs["n_test"] == N_FULL, runs["macro_f1"], np.nan)
    scores = [score(y_slice, preds(r), labels) for r in runs["run_id"]]
    runs["macro_f1"] = [x["macro_f1"] for x in scores]
    runs["accuracy"] = [x["accuracy"] for x in scores]
    runs["per_class"] = [x["per_class"] for x in scores]
    return runs


def full_test_table(runs, out):
    full = runs[runs["macro_f1_full_test"].notna() & runs["arm"].isin(CURVE_ARMS)
                & (runs["tag"] == "default")]
    if full.empty:
        return
    t = (full.groupby(["method", "n_train"])["macro_f1_full_test"].apply(mean_std)
         .unstack("n_train").reset_index())
    with open(out / "curve_table_full_test.md", "w") as f:
        f.write(f"## Macro-F1 on the full {N_FULL:,}-complaint test set "
                "(mean ± std over seeds)\n\n" + md(t) + "\n")


def md(df):
    try:
        return df.to_markdown(index=False)
    except ImportError:            # tabulate not installed
        return "```\n" + df.to_string(index=False) + "\n```"


def curve_runs(runs):
    return runs[runs["arm"].isin(CURVE_ARMS) & (runs["tag"] == "default")]


# ------------------------------------------------------------------ figures
def learning_curve(runs, out):
    cr = curve_runs(runs)
    g = cr.groupby(["arm", "n_train"])["macro_f1"].agg(["mean", "std", "count"]).reset_index()
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for arm in CURVE_ARMS:
        d = g[g.arm == arm].sort_values("n_train")
        if d.empty:
            continue
        ax.errorbar(d.n_train, d["mean"], yerr=d["std"].fillna(0), marker="o", capsize=3,
                    label=NAMES[arm], color=COLORS[arm])
    for arm, style in (("zeroshot", "--"), ("fewshot", ":")):
        d = runs[runs.arm == arm]
        if d.empty:
            continue
        m = d.macro_f1.mean()
        ax.axhline(m, ls=style, color=COLORS[arm], label=f"{NAMES[arm]} ({m:.3f})")
        if len(d) > 1:
            ax.axhspan(m - d.macro_f1.std(), m + d.macro_f1.std(), color=COLORS[arm], alpha=0.12)
    ax.set_xscale("log")
    ax.set_xticks(C.TRAIN_SIZES)
    ax.set_xticklabels([f"{n:,}" for n in C.TRAIN_SIZES])
    ax.set_xlabel("Labeled training examples (log scale)")
    ax.set_ylabel("Macro-F1 on shared test slice")
    ax.set_title(f"Macro-F1 vs. label budget ({C.LLM_TEST_SIZE:,}-complaint test slice, "
                 "mean ± std over seeds)", fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "learning_curve.png", dpi=200)
    plt.close(fig)
    return g


def largest_runs(runs):
    """Seed-0 default run of each curve arm at that arm's own largest training
    size (QLoRA's curve stops at 10,000 on the course GPU)."""
    r = runs[runs.arm.isin(CURVE_ARMS) & (runs.tag == "default") & (runs.seed == 0)]
    r = r[r.n_train == r.groupby("arm").n_train.transform("max")]
    return r.set_index("arm").reindex([a for a in CURVE_ARMS if a in set(r.arm)]).reset_index()


def confusion_grid(runs, labels, y_true, out):
    picks = []
    for r in largest_runs(runs).itertuples():
        picks.append((NAMES[r.arm] + f" (n={int(r.n_train):,})", r.run_id))
    for arm in ("zeroshot", "fewshot"):
        r = runs[(runs.arm == arm) & (runs.seed == 0)]
        if len(r):
            picks.append((NAMES[arm], r.iloc[0].run_id))
    if not picks:
        return
    k = len(labels)
    cols = min(3, len(picks))
    rows = int(np.ceil(len(picks) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(5.2 * cols, 4.8 * rows), squeeze=False)
    short = [l[:18] for l in labels]
    for ax, (title, rid) in zip(axes.flat, picks):
        p = preds(rid)
        cm = confusion_matrix(y_true, p, labels=list(range(k))).astype(float)
        cm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
        for i, j in itertools.product(range(k), range(k)):
            if cm[i, j] >= 0.05:
                ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=6,
                        color="white" if cm[i, j] > 0.5 else "black")
        ax.set_xticks(range(k)); ax.set_xticklabels(short, rotation=90, fontsize=6)
        ax.set_yticks(range(k)); ax.set_yticklabels(short, fontsize=6)
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("Predicted", fontsize=7); ax.set_ylabel("True", fontsize=7)
    for ax in list(axes.flat)[len(picks):]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out / "confusion_matrices.png", dpi=200)
    plt.close(fig)


# ------------------------------------------------------------------ tables
def mean_std(s):
    return f"{s.mean():.3f} ± {s.std():.3f}" if len(s) > 1 else f"{s.mean():.3f}"


def tables(runs, out):
    cr = curve_runs(runs)
    ref = runs[runs.arm.isin(["zeroshot", "fewshot"])]
    both = pd.concat([cr, ref])

    curve = (cr.groupby(["method", "n_train"])["macro_f1"].apply(mean_std)
             .unstack("n_train").reset_index())
    curve.to_csv(out / "curve_table.csv", index=False)
    ref_t = ref.groupby("method")["macro_f1"].apply(mean_std).reset_index()

    cost = (both.groupby(["method", "n_train"])
            .agg(train_min=("train_seconds", lambda s: s.mean() / 60),
                 peak_vram_gb=("peak_vram_gb", "mean"),
                 throughput_per_s=("throughput_per_s", "mean"),
                 macro_f1=("macro_f1", "mean"),
                 gpu=("gpu", lambda s: ", ".join(sorted(set(x for x in s if x))) or "CPU"),
                 runs=("run_id", "count"))
            .reset_index().round(3))
    cost.to_csv(out / "cost_table.csv", index=False)

    with open(out / "curve_table.md", "w") as f:
        f.write("## Macro-F1 by method and training size (mean ± std over seeds)\n\n")
        f.write(md(curve) + "\n\n## Reference lines (no fine-tuning)\n\n" + md(ref_t) + "\n")
    with open(out / "cost_table.md", "w") as f:
        f.write("## Cost per method and training size\n\n" + md(cost) + "\n")
        gpus = both.groupby("arm")["gpu"].apply(lambda s: sorted(set(s))).to_dict()
        f.write("\nGPU types per arm (timings are only comparable on the same GPU): "
                + json.dumps(gpus) + "\n")

    abl = runs[(runs.arm == "qlora") & (runs.seed == 0)]
    if len(abl):
        n_abl = abl[abl.tag != "default"].n_train
        if len(n_abl):
            n_a = int(n_abl.mode().iloc[0])
            a = abl[abl.n_train == n_a].copy()
            cfg = pd.json_normalize(a["config"].tolist())
            a = a.reset_index(drop=True)
            t = pd.DataFrame({
                "setting": a.tag, "rank": cfg["rank"], "modules": cfg["modules"],
                "quant": cfg["quant"], "max_text_tokens": cfg["max_text_tokens"],
                "trainable_params_M": (cfg["trainable_params"] / 1e6).round(1),
                "macro_f1": a.macro_f1.round(4),
                "train_peak_vram_gb": a.get("train_peak_vram_gb", a.peak_vram_gb)
                                       .fillna(a.peak_vram_gb).round(2),
                "train_min": (a.train_seconds / 60).round(1),
                "throughput_per_s": a.throughput_per_s.round(1)})
            t.to_csv(out / "qlora_ablation.csv", index=False)
            with open(out / "qlora_ablation.md", "w") as f:
                f.write(f"## QLoRA settings comparison (n={n_a:,}, seed 0)\n\n" + md(t) + "\n")


def size_note(r):
    return f" (n={int(r.n_train):,})" if r.arm in CURVE_ARMS else ""


def per_class(runs, labels, out):
    lines = ["## Per-class precision / recall / F1 (largest training size per method, seed 0)\n"]
    sel = pd.concat([largest_runs(runs),
                     runs[runs.arm.isin(["zeroshot", "fewshot"]) & (runs.seed == 0)]])
    for _, r in sel.iterrows():
        t = pd.DataFrame(r.per_class).T.reset_index().rename(columns={"index": "class"})
        lines += [f"\n### {r.method}{size_note(r)}\n", md(t.round(3))]
    (out / "per_class.md").write_text("\n".join(lines) + "\n")


def mcnemar(runs, y_true, out):
    """Exact McNemar test on the shared test set for every pair of methods,
    at every training size and seed (Dietterich, 1998)."""
    cr = curve_runs(runs)
    ref = runs[runs.arm.isin(["zeroshot", "fewshot"])]
    rows = []
    for n in sorted(cr.n_train.unique()):
        for seed in sorted(cr.seed.unique()):
            here = cr[(cr.n_train == n) & (cr.seed == seed)]
            cands = [(r.arm, r.run_id, r.macro_f1) for r in here.itertuples()]
            for r in ref[ref.seed.isin([0, seed])].drop_duplicates("arm", keep="last").itertuples():
                cands.append((r.arm, r.run_id, r.macro_f1))
            for (a, ra, fa), (b, rb, fb) in itertools.combinations(cands, 2):
                ca, cb = preds(ra) == y_true, preds(rb) == y_true
                n01, n10 = int((ca & ~cb).sum()), int((~ca & cb).sum())
                p = binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
                rows.append({"n_train": n, "seed": seed, "A": NAMES[a], "B": NAMES[b],
                             "f1_A": round(fa, 4), "f1_B": round(fb, 4),
                             "A_right_B_wrong": n01, "A_wrong_B_right": n10, "p_value": p})
    if not rows:
        return
    t = pd.DataFrame(rows)
    t.to_csv(out / "mcnemar.csv", index=False)
    s = (t.assign(diff=t.f1_A - t.f1_B, sig=t.p_value < 0.05)
         .groupby(["n_train", "A", "B"])
         .agg(mean_f1_diff=("diff", "mean"), seeds_significant=("sig", "sum"),
              seeds=("sig", "count"), max_p=("p_value", "max"))
         .reset_index().round(4))
    with open(out / "mcnemar_summary.md", "w") as f:
        f.write("## Pairwise McNemar tests (exact, alpha = 0.05)\n\n"
                "mean_f1_diff = macro-F1(A) - macro-F1(B); seeds_significant = number of "
                "seeds where p < 0.05.\n\n" + md(s) + "\n")


def errors(runs, test, labels, out):
    y = test["y"].to_numpy()
    lines = ["# Error analysis (largest training size per method, seed 0)\n"]
    sel = pd.concat([largest_runs(runs), runs[(runs.arm == "zeroshot") & (runs.seed == 0)]])
    for _, r in sel.iterrows():
        p = preds(r.run_id)
        wrong = p != y
        pairs = pd.Series(list(zip(y[wrong], p[wrong]))).value_counts().head(3)
        lines.append(f"\n## {r.method}{size_note(r)}  (errors: {wrong.sum():,} / {len(y):,})\n")
        for (t, q), c in pairs.items():
            pl = labels[q] if q >= 0 else "(unparsed)"
            lines.append(f"- true **{labels[t]}** -> predicted **{pl}**: {c:,}")
        if len(pairs):
            t, q = pairs.index[0]
            ex = test[(y == t) & (p == q)].head(3)
            lines.append("\nExamples of the most common confusion:\n")
            for txt in ex["text"]:
                lines.append("> " + " ".join(str(txt).split())[:400] + " ...\n")
    (out / "errors.md").write_text("\n".join(lines) + "\n")


def main():
    C.ensure_dirs()
    out = C.ANALYSIS_DIR
    df, labels = load_dataset()
    full_test = get_test(df)
    global SLICE, N_FULL
    SLICE, N_FULL = llm_test_index(full_test), len(full_test)
    test = full_test.iloc[SLICE].reset_index(drop=True)
    y_true = test["y"].to_numpy()
    runs = rescore(load_runs(), y_true, labels)
    full_test_table(runs, out)
    learning_curve(runs, out)
    tables(runs, out)
    per_class(runs, labels, out)
    confusion_grid(runs, labels, y_true, out)
    mcnemar(runs, y_true, out)
    errors(runs, test, labels, out)
    runs.drop(columns=["per_class"]).to_csv(out / "all_runs.csv", index=False)
    print(f"Wrote analysis for {len(runs)} runs to {out}")
    print((out / "curve_table.md").read_text())


if __name__ == "__main__":
    main()
