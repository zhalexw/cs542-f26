# SYSTEM IMPORTS
from __future__ import annotations
from abc import abstractmethod, ABC
from collections.abc import Sequence
import numpy as np


# PYTHON PROJECT IMPORTS


class Density(ABC):

    @abstractmethod
    def logprob(self: Density,
                x: float) -> float:
        ...

    @abstractmethod
    def fit(self: Density,
            X: np.ndarray) -> Density:
        ...

    @abstractmethod
    def parameters(self: Density) -> list[float]:
        ...
