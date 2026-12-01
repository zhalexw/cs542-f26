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
        return None

    def fit(self: Poisson,
            X: np.ndarray) -> Density:
        # TODO: set 'self.lam' using its MLE estimate
        return self

    def parameters(self: Poisson) -> list[float]:
        return [self.lam]

