# SYSTEM IMPORTS
from __future__ import annotations
import numpy as np


# PYTHON PROJECT IMPORTS
from .density import Density


class Gaussian(Density):

    def __init__(self: Gaussian) -> None:
        self.mu: float = None
        self.var: float = None

    def logprob(self: Gaussian,
                x: float) -> float:
        # TODO: calculate the logprob of the gaussian distribution (1/sqrt{2 \pi var}) e^{-((x - \mu)^2/(2var))}
        # A constant training column needs a positive variance for scoring.
        variance = 1e-9 if self.var == 0 else self.var
        return -0.5 * (np.log(2 * np.pi * variance) + (x - self.mu) ** 2 / variance)

    def fit(self: Gaussian,
            X: np.ndarray) -> Density:
        # TODO: set 'self.mu' and 'self.var' using their MLE estimates
        self.mu = np.average(X)

        stuffs = [(x-self.mu)**2 for x in X]
        self.var = np.sum(stuffs) / (len(stuffs)-1) if len(stuffs) > 1 else 0.0
        return self

    def parameters(self: Gaussian) -> list[float]:
        return [self.mu, self.var]

