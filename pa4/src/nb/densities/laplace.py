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
        return None

    def fit(self: Laplace,
            X: np.ndarray) -> Density:
        # TODO: set 'self.mu' and 'self.b' using their MLE estimates
        return self

    def parameters(self: Laplace) -> list[float]:
        return [self.mu, self.b]

