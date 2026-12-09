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
from src.nb.data.header import Header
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


def main() -> None:
    parser = ap.ArgumentParser()
    parser.add_argument("dataset", choices=["play_outside", "spam", "volcanoes", "voting"],
                        help="dataset name to load")
    parser.add_argument("density", choices=["gaussian", "laplace", "poisson"],
                        help="continuous feature density (same for all features in this executable)")
    parser.add_argument("-m", "--smoothingM", type=float, default=1.0, help="value of m to smooth pmfs with")
    args = parser.parse_args()

    np.random.seed(12345)
    header, X, y_gt = load_data(args.dataset)
    densities: list[Density] = [make_cont_density(args.density) for f in header.features]
    model = NBC(header, densities=densities)

    folds = make_folds(X, y_gt)

    accs = []
    aroc = []

    for _, (train_idx, test_idx) in enumerate(folds):
        model.fit(X[train_idx], y_gt[train_idx], m=args.smoothingM)

        y_hat: np.ndarray = model.predict(X[test_idx]).reshape(-1)

        acc = np.sum(y_gt[test_idx] == y_hat) / y_gt[test_idx].shape[0]
        accs.append(acc)

        roc = roc_auc_score(y_hat, y_gt[test_idx])
        aroc.append(roc)

        #print("NB accuracy", "=>", acc)
        #print("NB AROC =>", roc)

    print("Avg acc: ", np.average(accs))
    print("Avg aroc: ", np.average(aroc))


if __name__ == "__main__":
    main()

