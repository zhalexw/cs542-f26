"""Evaluate Task 5 configurations on the same five stratified folds."""

import argparse
from itertools import product

import numpy as np
from joblib import Parallel, delayed, parallel_config
from scipy.stats import rankdata
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from src.nb.clf import NBC
from train_nb import discretize_continuous_features, load_data, make_cont_density


def make_folds(X, y):
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=12345)
    return list(splitter.split(X, y))


def evaluate_fold(header, X, y, train_idx, test_idx, density, num_bins, m):
    X_train, X_test = X[train_idx], X[test_idx]
    if num_bins is None:
        model = NBC(header, densities=[make_cont_density(density) for _ in header])
    else:
        header, X_train, X_test = discretize_continuous_features(header, X_train, num_bins, X_test)
        model = NBC(header)

    model.fit(X_train, y[train_idx], m=m)
    with np.errstate(divide="ignore", invalid="ignore"):
        log_probs = model.predict_logproba(X_test)
        log_odds = log_probs[:, 1] - log_probs[:, 0]
    undefined = int(np.isnan(log_odds).sum())
    if undefined:
        return np.nan, np.nan, undefined
    accuracy = accuracy_score(y[test_idx], log_probs.argmax(axis=1))
    # AUC depends on ordering. Ranks also handle legitimate +/-infinite log odds.
    auc = roc_auc_score(y[test_idx], rankdata(log_odds))
    return accuracy, auc, 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["volcanoes", "voting", "spam"])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--bins", type=int, nargs="+", help="uniform bin counts to compare")
    mode.add_argument("--density", choices=["gaussian", "laplace", "poisson"], nargs="+")
    parser.add_argument("-m", type=float, nargs="+", default=[1], help="smoothing values")
    parser.add_argument("--jobs", type=int, choices=range(1, 6), default=5)
    args = parser.parse_args()
    if args.bins and min(args.bins) < 2:
        parser.error("bin counts must be at least 2")
    if any(m < 0 or not np.isfinite(m) for m in args.m):
        parser.error("smoothing must be finite and nonnegative")

    header, X, y = load_data(args.dataset)
    folds = make_folds(X, y)
    with parallel_config(backend="loky", inner_max_num_threads=1):
        with Parallel(n_jobs=args.jobs) as parallel:
            for setting, m in product(args.bins or args.density, args.m):
                density = None if args.bins else setting
                num_bins = setting if args.bins else None
                scores = parallel(
                    delayed(evaluate_fold)(header, X, y, train, test, density, num_bins, m)
                    for train, test in folds
                )
                label = f"bins={num_bins}" if args.bins else f"density={density}"
                print(f"{args.dataset} {label} m={m:g}")
                for i, (accuracy, auc, undefined) in enumerate(scores, start=1):
                    print(f"  fold {i}: accuracy={accuracy:.4f} AROC={auc:.4f}"
                          f" undefined predictions={undefined}")
                metrics = np.array(scores)[:, :2]
                mean, sd = metrics.mean(axis=0), metrics.std(axis=0, ddof=1)
                print(f"  mean (fold SD): accuracy={mean[0]:.4f} ({sd[0]:.4f})"
                      f" AROC={mean[1]:.4f} ({sd[1]:.4f})", flush=True)


if __name__ == "__main__":
    main()
