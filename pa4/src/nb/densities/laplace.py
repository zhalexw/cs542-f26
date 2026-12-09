# SYSTEM IMPORTS
from __future__ import annotations
import numpy as np


# PYTHON PROJECT IMPORTS
from .density import Density


class Laplace(Density):

    def __init__(self: Laplace) -> None:
        self.mu: float = None
        self.b: float = None

    def logprob(self: Laplace,
                x: float) -> np.ndarray:
        # TODO: calculate the logprob of the laplace distribution (1/(2b)) e^{-(| x - \mu | / b)}
        # A constant training column needs a positive scale for scoring.
        scale = 1e-9 if self.b == 0 else self.b
        return -np.log(2 * scale) - np.abs(x - self.mu) / scale

    def fit(self: Laplace,
            X: np.ndarray) -> Density:
        self.mu = np.median(X)

        stuffs = [np.abs(x-self.mu) for x in X]
        self.b = np.average(stuffs)
        return self

    def parameters(self: Laplace) -> list[float]:
        return [self.mu, self.b]

