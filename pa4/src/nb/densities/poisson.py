# SYSTEM IMPORTS
from __future__ import annotations
import numpy as np
from scipy.special import gammaln, xlogy


# PYTHON PROJECT IMPORTS
from .density import Density


class Poisson(Density):

    def __init__(self: Poisson) -> None:
        self.lam: float = None

    def logprob(self: Poisson,
                x: int) -> float:
        return xlogy(x, self.lam) - self.lam - gammaln(x + 1)

    def fit(self: Poisson,
            X: np.ndarray) -> Density:
        # TODO: set 'self.lam' using its MLE estimate
        self.lam = np.average(X)
        return self

    def parameters(self: Poisson) -> list[float]:
        return [self.lam]

