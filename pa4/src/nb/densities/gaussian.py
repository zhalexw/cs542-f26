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
        stdev = np.sqrt(self.var)
        return (-np.log(2*np.pi)/2) - np.log(stdev) - (((x-self.mu)**2)/(2*self.var))

    def fit(self: Gaussian,
            X: np.ndarray) -> Density:
        # TODO: set 'self.mu' and 'self.var' using their MLE estimates
        self.mu = np.average(X)

        stuffs = [(x-self.mu)**2 for x in X]
        self.var = np.sum(stuffs) / (len(stuffs)-1)
        return self

    def parameters(self: Gaussian) -> list[float]:
        return [self.mu, self.var]

