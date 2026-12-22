import numpy as np

from model import Model

from .isolation_forest_depth_extended import ExtendedIsolationForest
from .isolation_forest_depth import IsolationForestModel


class PCAIsolationForest(Model):

    def __init__(self, data, k=25, extended=False, n_vectors=200, n_estimators=300, n_seeds=5):
        super().__init__(data)
        self.k = k
        self.extended = extended
        self.n_vectors = n_vectors
        self.n_estimators = n_estimators
        self.n_seeds = n_seeds

    @property
    def name(self):
        if self.extended:
            return f"pca{self.k}_eif"
        return f"pca{self.k}_iforest"

    def predict(self):
        data_projected, _ = self.data.pca(self.k)
        scores = []
        for seed in range(self.n_seeds):
            X = data_projected
            if self.extended:
                directions = ExtendedIsolationForest.random_directions(self.k, self.n_vectors, seed)
                X = (data_projected / data_projected.std(axis=0)) @ directions
            scores.append(IsolationForestModel.forest_scores(X, self.n_estimators, seed))
        return np.mean(scores, axis=0)
