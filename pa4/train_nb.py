# SYSTEM IMPORTS
from __future__ import annotations
import argparse as ap
import numpy as np
import os
import sys
import unittest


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


def main() -> None:
    parser = ap.ArgumentParser()
    parser.add_argument("dataset", choices=["play_outside", "spam", "volcanoes", "voting"],
                        help="dataset name to load")
    parser.add_argument("density", choices=["gaussian", "laplace", "poisson"],
                        help="continuous feature density (same for all features in this executable)")
    parser.add_argument("-m", "--smoothingM", type=float, default=1.0, help="value of m to smooth pmfs with")
    args = parser.parse_args()

    header, X, y_gt = load_data(args.dataset)
    densities: list[Density] = [make_cont_density(args.density) for f in header.features]
    model = NBC(header, densities=densities)

    model.fit(X, y_gt, m=args.smoothingM)
    print(model)

    # print(model.prior.probs)
    # for idx, feature in enumerate(header.features):
    #     print(model.likelihoods[idx].table)

    # get the accuracy of the model
    y_hat: np.ndarray = model.predict(X).reshape(-1)
    # print(y_hat, y_gt)
    print("NB accuracy", "=>", np.sum(y_gt == y_hat) / y_gt.shape[0])


if __name__ == "__main__":
    main()

