import numpy as np

from model import Model

from .isolation_forest_depth_extended import ExtendedIsolationForest


class EIFEnsemble(Model):

    def __init__(self, data, n_models=50, min_vectors=10, max_vectors=200, n_estimators=100, seed=0):
        super().__init__(data)
        self.n_models = n_models
        self.min_vectors = min_vectors
        self.max_vectors = max_vectors
        self.n_estimators = n_estimators
        self.seed = seed
        self.model_scores = []
        self.vector_counts = []

    @property
    def name(self):
        return f"eif{self.n_models}_ensemble"

    def predict(self):
        rng = np.random.default_rng(self.seed)
        self.model_scores = []
        self.vector_counts = []
        for i in range(self.n_models):
            n_vectors = int(rng.integers(self.min_vectors, self.max_vectors + 1))
            forest = ExtendedIsolationForest(self.data, n_vectors, n_estimators=self.n_estimators,
                                             seed=self.seed * 1000 + i)
            self.model_scores.append(forest.predict())
            self.vector_counts.append(n_vectors)
        return np.mean(self.model_scores, axis=0)
