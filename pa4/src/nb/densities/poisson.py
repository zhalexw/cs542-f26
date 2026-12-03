# SYSTEM IMPORTS
from __future__ import annotations
import numpy as np
from scipy.special import factorial


# PYTHON PROJECT IMPORTS
from .density import Density


class Poisson(Density):

    def __init__(self: Poisson) -> None:
        self.lam: float = None

    def logprob(self: Poisson,
                x: int) -> float:
        # TODO: calculate the logprob of the poisson distribution lambda^x e^{-lambda} / x!
        return x*np.log(self.lam) - self.lam - np.log(factorial(x))

    def fit(self: Poisson,
            X: np.ndarray) -> Density:
        # TODO: set 'self.lam' using its MLE estimate
        self.lam = np.average(X)
        return self

    def parameters(self: Poisson) -> list[float]:
        return [self.lam]

