import numpy as np

from model import Model

from .isolation_forest_depth import IsolationForestModel


class IterativeIsolationForest(Model):

    def __init__(self, data, whiten=False, rounds=5, remove=0.01, n_estimators=300, seed=0):
        super().__init__(data, whiten)
        self.rounds = rounds
        self.remove = remove
        self.n_estimators = n_estimators
        self.seed = seed
        self.history = []

    @property
    def name(self):
        return f"iforest_iterative{self.suffix}"

    def predict(self):
        X = self.inputs()
        train = np.ones(len(X), bool)
        self.history = []
        for _ in range(self.rounds + 1):
            score = IsolationForestModel.forest_scores(X, self.n_estimators, self.seed, train)
            self.history.append(score)
            train = score < np.quantile(score, 1 - self.remove)
        return score
