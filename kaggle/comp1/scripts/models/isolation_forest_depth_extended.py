import numpy as np

from model import Model

from .isolation_forest_depth import IsolationForestModel


class ExtendedIsolationForest(Model):

    def __init__(self, data, n_vectors=50, whiten=False, n_estimators=300, seed=0):
        super().__init__(data, whiten)
        self.n_vectors = n_vectors
        self.n_estimators = n_estimators
        self.seed = seed

    @property
    def name(self):
        return f"eif{self.n_vectors}{self.suffix}"

    @staticmethod
    def random_directions(n_features, n_vectors, seed):
        vectors = np.random.default_rng(seed).normal(size=(n_features, n_vectors))
        return vectors / np.linalg.norm(vectors, axis=0)

    def predict(self):
        X = self.inputs()
        P = X @ self.random_directions(X.shape[1], self.n_vectors, self.seed)
        return IsolationForestModel.forest_scores(P, self.n_estimators, self.seed)
