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
        return None

    def fit(self: Gaussian,
            X: np.ndarray) -> Density:
        # TODO: set 'self.mu' and 'self.var' using their MLE estimates
        return self

    def parameters(self: Gaussian) -> list[float]:
        return [self.mu, self.var]

