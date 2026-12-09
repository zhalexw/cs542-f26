# SYSTEM IMPORTS
from __future__ import annotations
import argparse as ap
import numpy as np
import os
import sys
import unittest

from scipy.special import softmax
from scipy.stats import rankdata
from sklearn.preprocessing import KBinsDiscretizer
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.datasets import load_digits, load_iris
from joblib import Parallel, delayed, parallel_config


# can't do relative file importing since this is an executable
# so need to ensure required base paths are on sys.path
_cd_ = os.path.abspath(os.path.dirname(__file__))
for _dir_ in [_cd_, os.path.join(_cd_, "..")]:
    if _dir_ not in sys.path:
        sys.path.append(_dir_)
del _cd_


# PYTHON PROJECT IMPORTS
from src.nb.clf import NBC
from src.nb.data.c45 import *
from src.nb.data.header import DiscreteFeature, FeatureType, Header
from src.nb.densities.density import Density
from src.nb.densities.gaussian import Gaussian
from src.nb.densities.laplace import Laplace
from src.nb.densities.poisson import Poisson
from src.nb.model import Model


def load_data(dataset_name: str) -> tuple[Header, np.ndarray, np.ndarray]:
    if dataset_name == "play_outside":
        return load_play_outside()
    elif dataset_name == "spam":
        return load_spam()
    elif dataset_name == "volcanoes":
        return load_volcanoes()
    elif dataset_name == "voting":
        return load_voting()
    else:
        # TODO: add more datasets if you want
        return None, None, None


def make_cont_density(density: str) -> Density:
    if density == "gaussian":
        return Gaussian()
    elif density == "laplace":
        return Laplace()
    elif density == "poisson":
        return Poisson()
    else:
        return None

def make_folds(X, y):
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=12345)
    return list(splitter.split(X, y))

def make_discrete(X, bins):
    """Fit a uniform one-hot discretizer on continuous training columns."""
    return KBinsDiscretizer(n_bins=bins, strategy="uniform", encode="onehot-dense",
                            subsample=None).fit(X)


def discretize_continuous_features(header, X_train, num_bins, *other_sets):
    matrices = (X_train, *other_sets)
    n_cont = sum(f.type == FeatureType.CONTINUOUS for f in header)
    width = len(header) + n_cont * (num_bins - 1)
    outputs = [np.zeros((len(X), width), dtype=bool if n_cont == len(header) else X.dtype)
               for X in matrices]
    expanded = Header()
    expanded.add_ground_truth(header.ground_truth)
    for j, feature in enumerate(header):
        start = len(expanded)
        if feature.type == FeatureType.DISCRETE:
            expanded.add_feature(DiscreteFeature(feature.name, start, feature.domain()))
            for X, out in zip(matrices, outputs):
                out[:, start] = X[:, j]
            continue

        column = X_train[:, j:j + 1]
        if num_bins == 1 or column.min() == column.max():
            # Keep the full block even when training yields only one occupied bin.
            for out in outputs:
                out[:, start] = 1
        else:
            discretizer = make_discrete(column, num_bins)
            for X, out in zip(matrices, outputs):
                if len(X):
                    out[:, start:start + num_bins] = discretizer.transform(X[:, j:j + 1])
        for b in range(num_bins):
            expanded.add_feature(DiscreteFeature(f"{feature.name}_bin_{b}", start + b, ("0", "1")))
    return (expanded, *outputs)


def evaluate_fold(header, X, y, train_idx, test_idx, fold_number, args):
    np.random.seed(12345 + fold_number)
    X_train = X[train_idx]
    X_test = X[test_idx]
    y_train = y[train_idx]

    if getattr(args, "bins", None) is None:
        densities = [make_cont_density(args.density) for f in header.features]
        model = NBC(header, densities=densities)
    else:
        header, X_train, X_test = discretize_continuous_features(header, X_train, args.bins, X_test)
        model = NBC(header)

    model.fit(X_train, y_train, m=args.smoothingM)

    y_test = y[test_idx]
    with np.errstate(divide="ignore"):  # Unobserved values can have log probability -inf.
        scores = model.predict_logproba(X_test)
    if scores.shape[1] > 2:
        # An all-zero likelihood gives an undefined posterior. Fall back to
        # this fold's training prior for those rows, for both labels and AROC.
        impossible = np.isneginf(scores).all(axis=1)
        if impossible.any():
            scores[impossible] = model.prior.logprobs()
            print(f"Fold {fold_number + 1}: used training priors for "
                  f"{impossible.sum()} of {len(y_test)} predictions")
    predictions = scores.argmax(axis=1)

    if scores.shape[1] == 2:
        with np.errstate(invalid="ignore"):
            ranks = rankdata(scores[:, 1] - scores[:, 0])
        aroc = np.nan if np.isnan(ranks).any() else roc_auc_score(y_test, ranks)
        average = "binary"
    else:
        aroc = roc_auc_score(y_test, softmax(scores, axis=1), multi_class="ovr", average="weighted")
        average = "weighted"
    return {
        "AROC": aroc,
        "Precision": precision_score(y_test, predictions, average=average, zero_division=0),
        "Recall": recall_score(y_test, predictions, average=average, zero_division=0),
        "Accuracy": accuracy_score(y_test, predictions),
    }

def cross_validate(header, X, y, folds, args, jobs):
    with parallel_config(backend="loky", inner_max_num_threads=1):
        return Parallel(n_jobs=jobs)(
            delayed(evaluate_fold)(header, X, y, train_idx, test_idx, fold_number, args)
            for fold_number, (train_idx, test_idx) in enumerate(folds)
        )
    
def make_header(dataset):
    header = Header()
    for col, name in enumerate(dataset.feature_names):
        header.add_feature(ContinuousFeature(name, col))
    header.add_ground_truth(GroundTruth([str(name) for name in dataset.target_names]))
    return header

def main() -> None:
    parser = ap.ArgumentParser()
    parser.add_argument("dataset", choices=["play_outside", "spam", "volcanoes", "voting", "digits", "iris"],
                        help="dataset name to load")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("density", nargs="?", choices=["gaussian", "laplace", "poisson"],
                      help="continuous feature density")
    mode.add_argument("--bins", type=int, help="number of uniform one-hot bins per continuous feature")
    parser.add_argument("-m", "--smoothingM", type=float, default=1.0, help="value of m to smooth pmfs with")
    parser.add_argument("--jobs", type=int, default=5)
    args = parser.parse_args()

    if args.dataset in ("digits", "iris"):
        dataset = load_digits() if args.dataset == "digits" else load_iris()
        header = make_header(dataset)
        X, y_gt = dataset.data, dataset.target
    else:
        header, X, y_gt = load_data(args.dataset)

    folds = make_folds(X, y_gt)
    results = cross_validate(header, X, y_gt, folds, args, args.jobs)
    
    print(f"{'Metric':<12} {'Fold 1':>9} {'Fold 2':>9} {'Fold 3':>9} "
          f"{'Fold 4':>9} {'Fold 5':>9} {'Mean':>9} {'Variance':>12}")
    for metric in results[0]:
        values = np.array([fold[metric] for fold in results])
        fold_scores = " ".join(f"{value:9.4f}" for value in values)
        print(f"{metric:<12} {fold_scores} {values.mean():9.4f} {values.var():12.6f}")



    """densities: list[Density] = [make_cont_density(args.density) for f in header.features]
    model = NBC(header, densities=densities)

    model.fit(X, y_gt, m=args.smoothingM)
    print(model)

    # print(model.prior.probs)
    # for idx, feature in enumerate(header.features):
    #     print(model.likelihoods[idx].table)

    # get the accuracy of the model
    y_hat: np.ndarray = model.predict(X).reshape(-1)
    # print(y_hat, y_gt)
    print("NB accuracy", "=>", np.sum(y_gt == y_hat) / y_gt.shape[0])"""


if __name__ == "__main__":
    main()

