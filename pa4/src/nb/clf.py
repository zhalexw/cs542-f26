# SYSTEM IMPORTS
from __future__ import annotations
from abc import ABC, abstractmethod
from collections.abc import Callable, Collection, Mapping, Sequence, Set
from typing import Tuple, Union
from tqdm import tqdm
import copy as cp
import numpy as np
import sys


# PYTHON PROJECT IMPORTS
from .densities.density import Density
from .data.header import Feature, FeatureType, ContinuousFeature, DiscreteFeature, Header, GroundTruth
from .model import Model



"""
    In this assignment you will be doing additive smoothing to smooth your probability mass functions (e.g. histograms).
    Additive smoothing is a type of smoothing that requires hyperparameter 'm'.

    Let's say that you have already formed a histogram of counts:

        [count(A), count(B), count(C), ...]

    In order to turn these counts into a probability mass function, you would sum up all of the counts

        cTotal = count(A) + count(B) + count(C) + ...

    and then divide each entry by this sum:

        [count(A) / cTotal, count(B) / cTotal, count(C) / cTotal, ...]

    The way additive smoothing works is that we are going to add "pseudo"-counts 'm' to each entry *before* normalizing. So
    the histogram of counts would look like:

        [count(A) + m, count(B) + m, count(C) + m, ...]

    and you would l1-normalize like normal. As m -> infinity the histogram -> uniform.

"""


class LabelNode(object):
    def __init__(self: LabelNode,
                 gt: GroundTruth) -> None:
        self.gt = gt
        self.probs = np.zeros(len(self.gt.domain()))

    def fit(self: LabelNode,
            y_gt: np.ndarray,
            m: int) -> None:

        counts = np.bincount(y_gt, minlength=len(self.gt.domain()))
        smoothed = counts + m
        self.probs = smoothed / smoothed.sum()


    def logprobs(self: LabelNode) -> np.ndarray:
        return np.log(self.probs)


class FeatureNode(object):
    def __init__(self: FeatureNode,
                 feature: Feature,
                 gt: GroundTruth,
                 density: Density = None) -> None:
        
        self.feature = feature
        self.gt = gt
        self.density = density

        if self.feature.type == FeatureType.CONTINUOUS and density is None:
            raise RuntimeError(f"ERROR: feature {self.feature} is continuous and needs a density to be provided!")
        
        # this is where you will store the conditional table
        self.table = None

    def fit(self: FeatureNode,
            X_col: np.ndarray,
            y_gt: np.ndarray,
            m: int) -> None:
        
        if self.feature.type == FeatureType.CONTINUOUS:
            # delegate to the density object...don't forget to get a fresh deepcopy of 'self.density' each time!
            self.table = []
            for c in range(len(self.gt.domain())):
                density = cp.deepcopy(self.density)
                self.table.append(density.fit(X_col[y_gt == c]))
        else:
            # store your pmf per class value yourself as the columns of a table
            # don't forget to smooth!
            num_vals = len(self.feature.domain())
            num_classes = len(self.gt.domain())
            self.table = np.zeros((num_vals, num_classes))

            for c in range(num_classes):
                values = X_col[y_gt == c].astype(int)
                counts = np.bincount(values, minlength=num_vals)
                smoothed_counts = counts + m
                self.table[:, c] = smoothed_counts / smoothed_counts.sum()


    def logprobs(self: FeatureNode,
                x_feature: float) -> np.ndarray:
        if self.feature.type == FeatureType.CONTINUOUS:
            return np.array([den.logprob(x_feature) for den in self.table])
        else:
            # print(self.table.shape)
            return np.log(self.table[int(x_feature), :])
        

class NBC(Model):
    def __init__(self: NBC,
                 header: Header,
                 densities: list[Density] = None) -> None:
        self.header: Header = header
        self.densities: list[Density] = densities

        self.prior: LabelNode = LabelNode(self.header.ground_truth)
        self.likelihoods: List[FeatureNode] = [FeatureNode(feature, self.header.ground_truth, None if self.densities is None
                                                                                                   else self.densities[idx])
                                               for idx, feature in enumerate(self.header.features)]

    def fit(self: NBC,
            X: np.ndarray,
            y_gt: np.ndarray,
            m: int = 1) -> None:

        # delete to the nodes
        self.prior.fit(y_gt, m)
        for idx, node in enumerate(self.likelihoods):
            node.fit(X[:, idx], y_gt, m)

    def _predict_logproba_sample(self: NBC,
                                 x_sample: np.ndarray) -> np.ndarray:
        # calculate log(Pr[y|x_sample]) for each y
        # this needs to be returned as a row-vector where the columns are each ground truth value in order

        scores = self.prior.logprobs()
        for node, value in zip(self.likelihoods, x_sample):
            scores += node.logprobs(value)

        evidence = np.logaddexp.reduce(scores)
        return scores - evidence

    def predict_logproba(self: NBC,
                         X: np.ndarray) -> np.ndarray:
        y_logprobs: np.ndarray = np.zeros((X.shape[0], len(self.header.ground_truth.domain()),), dtype=float)
        for sample_idx in range(X.shape[0]):
            y_logprobs[sample_idx, :] = self._predict_logproba_sample(X[sample_idx, :])
        return y_logprobs

    def predict(self: NBC,
                X: np.ndarray) -> np.ndarray:
        y_logprobs: np.ndarray = self.predict_logproba(X)
        return y_logprobs.argmax(axis=1)

    def __str__(self: NBC) -> str:
        return f"NBC(header={self.header})"

    def __repr__(self: NBC) -> str:
        return str(self)
