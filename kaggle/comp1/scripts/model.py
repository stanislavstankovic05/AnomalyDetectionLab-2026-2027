from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np
import pandas as pd

SUBMISSIONS = Path(__file__).parent.parent / "output" / "submissions"


class Model(ABC):

    def __init__(self, data, whiten=False):
        self.data = data
        self.whiten = whiten

    @property
    @abstractmethod
    def name(self):
        pass

    @abstractmethod
    def predict(self):
        pass

    def inputs(self):
        return self.data.prepare(whiten=self.whiten)

    @property
    def suffix(self):
        if self.whiten:
            return "_whitened"
        return ""

    @staticmethod
    def mahalanobis(points, mean, covariance):
        difference = points - mean
        inverse = np.linalg.inv(covariance)
        squared = np.sum((difference @ inverse) * difference, axis=1)
        return np.sqrt(squared)

    @staticmethod
    def min_max(raw):
        return (raw - raw.min()) / (raw.max() - raw.min())

    def scale(self, raw):
        return raw

    def scores(self):
        return self.scale(self.predict())

    def save(self, filename=None, folder=SUBMISSIONS):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / (filename or f"submission_{self.name}.csv")
        pd.DataFrame({"id": self.data.ids, "score": self.scores()}).to_csv(path, index=False)
        return path
