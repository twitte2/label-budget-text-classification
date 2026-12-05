"""The two cheap arms (CPU).

  tfidf_lr  : TF-IDF (word 1-2 grams) + logistic regression
  svd_lgbm  : TF-IDF -> truncated SVD (300 dims) -> LightGBM gradient-boosted trees

Both use class_weight='balanced' for the skewed labels. Hyperparameters are
fixed in advance (there is no validation set, and the test set is never used
for tuning).

Usage:  python -m src.classical [--arms tfidf_lr svd_lgbm] [--sizes ...] [--seeds ...]
"""
import argparse
import os

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from . import config as C
from .common import Timer, done_runs, get_test, get_train, load_dataset, log_run

N_JOBS = int(os.environ.get("N_JOBS", os.cpu_count() or 4))


def tfidf(n):
    return TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, lowercase=True,
                           min_df=2 if n >= 2000 else 1, max_features=200_000,
                           dtype=np.float32)


def run_tfidf_lr(train, test, n, seed):
    cfg = {"ngram": [1, 2], "C": 4.0, "class_weight": "balanced", "max_features": 200_000}
    with Timer() as t_train:
        vec = tfidf(n)
        X = vec.fit_transform(train["text"])
        clf = LogisticRegression(C=cfg["C"], max_iter=3000, class_weight="balanced",
                                 random_state=seed)
        clf.fit(X, train["y"])
    with Timer() as t_inf:
        pred = clf.predict(vec.transform(test["text"]))
    return pred, t_train.seconds, t_inf.seconds, cfg


def run_svd_lgbm(train, test, n, seed):
    import lightgbm as lgb
    cfg = {"svd_dims": 300, "n_estimators": 400, "learning_rate": 0.05,
           "num_leaves": 31, "class_weight": "balanced"}
    with Timer() as t_train:
        vec = tfidf(n)
        X = vec.fit_transform(train["text"])
        dims = int(min(cfg["svd_dims"], X.shape[0] - 1, X.shape[1] - 1))
        cfg["svd_dims_used"] = dims
        svd = TruncatedSVD(n_components=dims, random_state=seed)
        Z = svd.fit_transform(X)
        clf = lgb.LGBMClassifier(
            n_estimators=cfg["n_estimators"], learning_rate=cfg["learning_rate"],
            num_leaves=cfg["num_leaves"], class_weight="balanced",
            min_child_samples=5 if n < 1000 else 20, subsample=0.8, subsample_freq=1,
            colsample_bytree=0.8, random_state=seed, n_jobs=N_JOBS, verbose=-1)
        clf.fit(Z, train["y"])
    with Timer() as t_inf:
        pred = clf.predict(svd.transform(vec.transform(test["text"])))
    return pred, t_train.seconds, t_inf.seconds, cfg


ARMS = {"tfidf_lr": run_tfidf_lr, "svd_lgbm": run_svd_lgbm}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", default=list(ARMS))
    ap.add_argument("--sizes", type=int, nargs="+", default=C.TRAIN_SIZES)
    ap.add_argument("--seeds", type=int, nargs="+", default=C.SEEDS)
    args = ap.parse_args()

    df, labels = load_dataset()
    test = get_test(df)
    for arm in args.arms:
        done = done_runs(arm)
        for n in args.sizes:
            for seed in args.seeds:
                rid = f"{arm}__default__n{n}__s{seed}"
                if rid in done:
                    print(f"skip {rid} (already done)")
                    continue
                train = get_train(df, n, seed)
                pred, tt, ti, cfg = ARMS[arm](train, test, n, seed)
                log_run(arm, "default", n, seed, test["y"].to_numpy(), pred, labels,
                        train_seconds=tt, infer_seconds=ti, peak_vram_gb=0.0, config=cfg)


if __name__ == "__main__":
    main()
